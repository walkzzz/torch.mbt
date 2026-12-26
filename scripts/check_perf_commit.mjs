#!/usr/bin/env node
// check_perf_commit.mjs — 把 docs/perf-commitment.md 的承诺变成可执行门禁。
//
// 用法：
//   node scripts/check_perf_commit.mjs --wasm=a.txt,b.txt,c.txt --native=d.txt,e.txt,f.txt \
//        [--mem=memcheck.txt] [--baseline=docs/perf-baseline.json] [--profile=reference|ci]
//   node scripts/check_perf_commit.mjs --self-test
//
// 采样口径：每个目标可给多份运行输出（逗号分隔），逐指标取最小值后再判定。
// 单次运行在亚毫秒项上能差 2×，拿单次快照做回归判断只会制造假红。
// 重建基线（--record）要求每个目标 ≥3 份输出。
//
// 检查项（对应 docs/perf-commitment.md 的 PC-1..PC-5）：
//   PC-1 复杂度缩放：add 4x / matmul 8x / softmax 4x 的 big/small 比落在承诺带内（与机器无关）
//   PC-2 跨后端：同一指标 wasm/native 比不超过上限（默认 5.0）
//   PC-3 回归预算：reference 档下每项耗时不超过基线 ×1.35；单项阈值随该行实测
//        重复性（本次 N 份输出的 max/min）抬高，抬不过 noise_compensation_max_ratio
//   PC-4 内存峰值：memcheck 的 OS peak working set 不超过承诺上限
//   PC-5 结构完备：关键指标齐全、无 failed 条目
//
// 退出码：0 全部通过；1 有承诺违约；2 用法/基线/输入错误。
// 输出：一行 JSON（schema=perf-commit@2）。

import { readFile } from 'node:fs/promises';
import os from 'node:os';
import { spawnSync } from 'node:child_process';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

const DEFAULT_BASELINE = 'docs/perf-baseline.json';
// 跨后端判定域的门限只在这里定义一次：既用于录制时筛清单，也写进基线供判定引用。
// 之前写成两处 0.5（.filter 里一个、基线字段一个），改一处就分裂成两套口径。
const CROSS_BACKEND_MIN_NATIVE_MS = 0.5;
const SCALING_NAMES = {
  add: 'scaling add, 4x elements',
  matmul: 'scaling matmul, 8x flops',
  softmax: 'scaling softmax, 4x elements',
};
const REQUIRED = ['matmul', 'MLP 784-128-10 train step', 'conv2d', 'softmax', 'IR execute'];
// S134：关键指标必须按「精确名」认，不能按子串。子串匹配下 `log_softmax [256, 1024] dim=1`
// 会让 `softmax` 判为「有」——两个不同内核互相冒充，而这条正是 PC-1 的缩放带和 PC-3 的
// 62 项里都单独承诺过的。锚在行首 + 空格，`log_` 前缀自然落选。
// S142：本门能判的后端，只有这里列出的这些。基线是提交进 git 的 JSON，手改、合并冲突、
// 或将来 `--record` 扩成三后端，都可能让 `reference` / `noise` /
// `reference_drift_max_ratio` 里多出一个键——而下面每一处判定都按这份名单循环。
// 名单外的键不会被任何一条判据读到，报告却照样 `ok: true`：读者会以为「三个后端都核过」，
// 实际只核了两个。所以名单必须有名字（不是散在四处字面量里），并且由 PC-0 守住。
const KNOWN_TARGETS = ['wasm', 'native'];
const REQUIRED_EXACT = [
  { key: 'matmul', re: /^matmul \d/ },
  { key: 'MLP 784-128-10 train step', re: /^MLP 784-128-10 train step/ },
  { key: 'conv2d', re: /^conv2d / },
  { key: 'softmax', re: /^softmax / },
  { key: 'IR execute', re: /^IR execute / },
];

// 基准打印 `name: 1.89 ms/iter`；wasm 运行时偶发把相邻两行并成一行，所以按
// `ms/iter` 切块再从块尾取 `label: value`，与 check_bench.mjs 保持同一口径。
export const parseMetrics = (text) => {
  const chunks = text.split('ms/iter');
  const metrics = new Map();
  for (const chunk of chunks.slice(0, -1)) {
    const m = chunk.match(/([^\n]*?):\s*([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)\s*$/);
    if (!m) continue;
    metrics.set(m[1].trim(), Number(m[2]));
  }
  const failed = [...text.matchAll(/^([^\n]*?):\s*failed\s*$/gm)].map((m) => m[1].trim());
  return { metrics, failed };
};

// `scaling add, 4x elements: ratio=4.12x`
export const parseRatios = (text) => {
  const ratios = new Map();
  for (const m of text.matchAll(/^([^\n]*?):\s*ratio=([0-9]+(?:\.[0-9]+)?)x\s*$/gm)) {
    ratios.set(m[1].trim(), Number(m[2]));
  }
  return ratios;
};

// 判定域清单（S93 固化进基线）。S94：产生它的那一步也必须发声——重录基线时清单若
// 有增减，"承诺覆盖哪些项"就变了，必须在 stderr 明说，而不是静默覆盖。
export const itemsFromNative = (nativeMap, minNativeMs) => [...nativeMap.entries()]
  .filter(([, v]) => v >= minNativeMs)
  .map(([k]) => k)
  .sort();

// S94 只把这句差异写到 stderr，于是「承诺覆盖哪些项」变了这件事活在终端里：
// 基线文件被覆盖后只剩一个新数组，谁都说不出 `conv2d` 是什么时候、因为什么离开
// 判定域的。所以差异先做成结构（`itemsDiff`），再渲染成一句话给终端。
export const itemsDiff = (prevItems, nextItems, extra = {}) => {
  const first = !Array.isArray(prevItems) || prevItems.length === 0;
  const next = [...(nextItems ?? [])];
  const added = first ? [...next] : next.filter((x) => !prevItems.includes(x));
  const removed = first ? [] : prevItems.filter((x) => !next.includes(x));
  return {
    first,
    prev_count: first ? 0 : prevItems.length,
    count: next.length,
    added,
    removed,
    ...extra,
  };
};

// prevItems 为 null/空 → 首次固化；相同 → 无变化；否则逐项列出进出。
export const describeItemsDiff = (prevItems, nextItems) => {
  const d = itemsDiff(prevItems, nextItems);
  const head = (list) => (list.length > 4 ? `${list.slice(0, 4).join('、')}…` : list.join('、'));
  if (d.first) {
    return `基线清单首次固化 ${d.count} 项：${head(d.added)}`;
  }
  if (d.added.length === 0 && d.removed.length === 0) {
    return `基线清单 ${d.count} 项（较上次无变化），跨后端判定域未改动`;
  }
  const parts = [];
  if (d.added.length > 0) parts.push(`+ ${d.added.join('、')}`);
  if (d.removed.length > 0) parts.push(`- ${d.removed.join('、')}`);
  return `基线清单 ${d.count} 项（较上次 +${d.added.length} 新增 / -${d.removed.length} 移除）：${parts.join('；')}`
    + '。判定域已变，承诺覆盖的项数随之变化，请同步 docs/perf-commitment.md';
};

// 重录时清单怎么办。默认沿用旧清单（承诺是承诺，不由重录重新投票），把"本次测得够慢
// 但不在清单里""清单内但本次低于门限""清单内但本次没测到"三类逐项报出来，由人决定
// 是否 `--items=auto` 重算或手工增删。mode=auto 时才按本次测量重算。
export const resolveItems = ({ prevItems, nativeMap, mode }) => {
  const measured = itemsFromNative(nativeMap, CROSS_BACKEND_MIN_NATIVE_MS);
  if (!Array.isArray(prevItems) || prevItems.length === 0) {
    return {
      items: measured,
      note: describeItemsDiff(null, measured),
      diff: itemsDiff(null, measured, { mode: 'first' }),
    };
  }
  if (mode === 'auto') {
    return {
      items: measured,
      note: describeItemsDiff(prevItems, measured),
      diff: itemsDiff(prevItems, measured, { mode: 'auto' }),
    };
  }
  const unlisted = measured.filter((x) => !prevItems.includes(x));
  const below = prevItems.filter((x) => nativeMap.has(x) && nativeMap.get(x) < CROSS_BACKEND_MIN_NATIVE_MS);
  const missing = prevItems.filter((x) => !nativeMap.has(x));
  const parts = [`基线清单沿用 ${prevItems.length} 项（承诺覆盖的项不因重录改变）`];
  if (unlisted.length > 0) {
    parts.push(`${unlisted.length} 项本次测得 ≥ ${CROSS_BACKEND_MIN_NATIVE_MS} ms 但不在清单内：${unlisted.join('、')}（纳入需 --items=auto 或手工加入）`);
  }
  if (below.length > 0) {
    parts.push(`${below.length} 项本次低于门限：${below.join('、')}（仍留在域内，判定时记分辨率不足）`);
  }
  if (missing.length > 0) {
    parts.push(`${missing.length} 项本次未测到：${missing.join('、')}（仍留在域内，判定时会判红）`);
  }
  // 沿用旧清单时域的名义没变，但三类偏差（够慢却不在内 / 在内却够快 / 在内却没测到）
  // 正是「下一次该不该动清单」的唯一证据，一起落进 diff。
  return {
    items: [...prevItems],
    note: parts.join('；'),
    diff: itemsDiff(prevItems, prevItems, {
      mode: 'carry',
      unlisted,
      below,
      missing,
    }),
  };
};

// 同一构建的两次运行可差 1.5×（亚毫秒项 2×以上，实测见 docs/perf-commitment.md），
// 所以逐个指标取 N 次运行的最小值——这是微基准的通行口径，也是 docs/benchmarks.md
// 一直用的口径。单次运行做回归判断会产生大量假红。
const minOf = (maps) => {
  const out = new Map();
  for (const m of maps) {
    for (const [k, v] of m) out.set(k, out.has(k) ? Math.min(out.get(k), v) : v);
  }
  return out;
};

// 比值（PC-1 的 big/small、PC-2 的 wasm/native）不能取最小值：某个比值天然
// 有下界，取最小等于把噪声单向翻译成"跌破承诺带"。三项指标连跑三次实测 2.98x /
// 3.88x / 3.35x（承诺带 [3.0, 7.5]），真值 ~3.6x，取最小就是拿最坏的一次判违约。
// 比值是标量估计，用中位数：既不带偏，也不丢"三次都低"的真违约。
const medianOf = (maps) => {
  const names = new Set();
  for (const m of maps) {
    for (const k of m.keys()) names.add(k);
  }
  const out = new Map();
  for (const name of names) {
    const vals = maps.map((m) => m.get(name)).filter((v) => v !== undefined).sort((a, b) => a - b);
    if (vals.length === 0) continue;
    const mid = Math.floor(vals.length / 2);
    out.set(name, vals.length % 2 === 1 ? vals[mid] : (vals[mid - 1] + vals[mid]) / 2);
  }
  return out;
};

/**
 * S131：漂移门槛的取值规则。
 *
 * 返回 `{ cap }` 或 `{ cap: null, problem }`。**「没给」与「给错」必须分开**：
 * 没给 → 用默认 1.15（老基线照旧）；给了但类型/形状不认识 → 返回 problem，
 * 由调用方显式报错，而不是当成一个比较结果（`d >= {}` 恒 false 会把
 * 「整机慢」静默翻成「几十项回归」）。
 *
 * S138：对象内部再分三档——键在且是数字就用它；键在但值不是数字报「值错」；
 * 键不在才退到 default。旧实现把前两档并成一档，于是 `{"wasm": "1.20"}`
 * 被说成「对象里既没有 wasm」，而配上 default 时更是静默用了 default。
 */
const describeCapValue = (v) => {
  if (v === undefined) return 'undefined';
  if (typeof v === 'string') return `字符串 ${JSON.stringify(v)}`;
  try {
    return JSON.stringify(v) ?? String(v);
  } catch {
    return String(v);
  }
};

export const driftCapOf = (value, target) => {
  if (value === undefined || value === null) return { cap: 1.15 };
  if (Number.isFinite(value)) return { cap: value };
  if (typeof value === 'object' && !Array.isArray(value)) {
    const has = (k) => Object.prototype.hasOwnProperty.call(value, k);
    // 键在就必须能用。写成 `{"wasm": "1.20"}`（带引号）时值是个字符串，
    // 如果退到 default，用户设的门槛从未生效，而报告里连一个字都没有。
    if (has(target)) {
      const own = value[target];
      if (Number.isFinite(own)) return { cap: own };
      return {
        cap: null,
        problem: `${target} 的值 ${describeCapValue(own)} 不是有限数字（只接受数字，带引号的 "1.20" 是字符串，不退回 default）`,
      };
    }
    if (has('default')) {
      if (Number.isFinite(value.default)) return { cap: value.default };
      return {
        cap: null,
        problem: `default 的值 ${describeCapValue(value.default)} 不是有限数字（只接受数字）`,
      };
    }
    return {
      cap: null,
      problem: `对象里没有 ${target}，也没有 default（现有键：${Object.keys(value).join(', ') || '无'}）`,
    };
  }
  return {
    cap: null,
    problem: `类型 ${Array.isArray(value) ? 'array' : typeof value} 不认识，只接受数字或 {wasm, native, default} 对象`,
  };
};

// 一列数字的中位数。S128 用它算"整机漂移"：所有项一起变慢，中位数就跟着走。
// 奇数取中间，偶数取中间两个的均值；空数组返回 null（不是 0——0 会被读成"普遍很快"）。
const medianValue = (values) => {
  const v = (values ?? []).filter((x) => Number.isFinite(x)).slice().sort((a, b) => a - b);
  if (v.length === 0) return null;
  const mid = Math.floor(v.length / 2);
  return v.length % 2 === 1 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
};

// 一项指标在本次 N 份输出里的 max/min。这是这台机器此刻对该项的**重复性**，
// 也是 PC-3 唯一诚实的判定分辨率：噪声 1.8× 的行上，"1.35× 回归"无法与抖动分开。
// S128：算「整机漂移」至少要有这么多项。中位数在 2~3 项上没有意义——「1 项慢 50%、
// 1 项没变」的中位数是 1.25，会被读成「整机慢 25%」，于是把那一项真回归判成不可判定。
// 现实基线是 62 项，这里兜住的是自检与小基线，不让判据在样本不足时假装知道自己不知道什么。
const DRIFT_MIN_ITEMS = 8;

const spreadOf = (runs, name) => {
  let lo = Infinity;
  let hi = -Infinity;
  for (const run of runs) {
    const v = run.metrics.get(name);
    if (v === undefined || !(v > 0)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return lo > 0 && hi > 0 ? hi / lo : 1;
};


// memcheck 打印 `  OS peak working set      : 13.33 MiB`
export const parsePeakMib = (text) => {
  const hits = [...text.matchAll(/OS peak working set\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*MiB/g)];
  if (hits.length === 0) return null;
  return Math.max(...hits.map((h) => Number(h[1])));
};

const near = (name, keys) => keys.find((k) => name.includes(k));

// 本机指纹。PC-3 的基线是"某台机器上的绝对耗时"，换台机器比绝对值等于拿环境
// 差异冒充代码回归。基线里记了 env（cpu / cores），但判定时从不读——门禁知道
// 自己需要参考机，却从不检查自己在不在参考机上。
//
// 0.1.268：`override` 只在**真的给了值**时才算数。空白串与 0 都被当成"没给"，
// 否则 `--cpu=" "` / `--cores=0` 会把探测值顶掉，指纹又变回"不知道"。
// `cpus` 可注入，好让自检造出"这台机器报不出型号"的情形。
export const hostFingerprint = (override = {}, cpus = os.cpus()) => ({
  cpu: String(override.cpu ?? '').trim() || String(cpus[0]?.model ?? '').trim() || 'unknown',
  cores: Number(override.cores) > 0 ? Number(override.cores) : cpus.length || 0,
  os: os.platform(),
});

/** `--record` 的准入：基线必须能说出"这是哪台机器"，否则 PC-3 的整个前提是空的。 */
export const recordNeedsCpu = (host) => String(host?.cpu ?? '').trim().toLowerCase() === 'unknown';


// 返回 null 表示"可以判"；返回字符串表示"不是参考机"及原因。
// 比对口径刻意宽松：基线记的是人写的短型号（`i5-12600KF`），本机取的是 `os.cpus()`
// 的完整型号（`12th Gen Intel(R) Core(TM) i5-12600KF`），所以用包含匹配；核数必须相等
// （关核 / 关超线程会改变绝对性能）。基线没记 cpu 时不拦——老基线无从比对，仍判。
export const describeHostMismatch = (baselineEnv, host) => {
  if (!baselineEnv || !host) return null;
  const recCpu = String(baselineEnv.cpu ?? '').trim();
  if (recCpu === '' || recCpu.toLowerCase() === 'unknown') return null;
  const nowCpu = String(host.cpu ?? '').toLowerCase();
  const recCores = Number(baselineEnv.cores ?? 0);
  const cpuOk = nowCpu.includes(recCpu.toLowerCase());
  const coresOk = !recCores || recCores === Number(host.cores);
  if (cpuOk && coresOk) return null;
  const why = [];
  if (!cpuOk) why.push(`cpu 基线 ${recCpu} / 本机 ${host.cpu}`);
  if (!coresOk) why.push(`核数 基线 ${recCores} / 本机 ${host.cores}`);
  return `非参考机：${why.join('，')}`;
};

export function evaluate({ wasmText, nativeText, memText, baseline, profile = 'reference', host = null }) {
  const checks = [];
  // 跳过（skipped）的项必须自带机器可读的 reason：报告顶层 notJudged 只留 id 的话，
  // 「ci 档本来不判绝对值」和「这台机器不是参考机」在归档产物里长得一模一样。
  const add = (id, name, ok, detail, reason) => {
    const c = { id, name, ok, detail };
    if (reason) c.reason = reason;
    checks.push(c);
    return c;
  };

  if (!baseline || !baseline.reference) {
    return { ok: false, error: 'baseline-missing', checks };
  }
  const wasmTexts = [].concat(wasmText ?? []);
  const nativeTexts = [].concat(nativeText ?? []);
  if (wasmTexts.length === 0 || nativeTexts.length === 0) {
    return { ok: false, error: 'bench-input-missing', checks };
  }

  const wasmRuns = wasmTexts.map(parseMetrics);
  const nativeRuns = nativeTexts.map(parseMetrics);
  const wasm = {
    metrics: minOf(wasmRuns.map((r) => r.metrics)),
    failed: [...new Set(wasmRuns.flatMap((r) => r.failed))],
  };
  const native = {
    metrics: minOf(nativeRuns.map((r) => r.metrics)),
    failed: [...new Set(nativeRuns.flatMap((r) => r.failed))],
  };
  const ratioWasm = medianOf(wasmTexts.map(parseRatios));
  const ratioNative = medianOf(nativeTexts.map(parseRatios));
  const samples = `${wasmTexts.length}/${nativeTexts.length}`;

  // PC-0 基线后端键审计（S142）。
  //
  // 下面每一条判据都按 `KNOWN_TARGETS` 循环：PC-1 绑的是两份已解析的 ratio，PC-3 逐项
  // 对照 `reference[target]`，漂移按后端分别量。名单之外的键因此**一个数都不会被判**，
  // 而 `ok` 是 `checks.every(...)`——没人读到的键不会让任何一条 check 变红。
  //
  // 这条只管「多」，不管「少」：缺键是另一回事（PC-2 的 missing 点名「清单内哪一项没测到」，
  // PC-3 的 missing 点名「哪一项本轮没有数据」）。多出来的键最坏的情形是**基线其实录了第三个
  // 后端**，于是那个后端的回归被整体静默——所以它是红，不是提示。
  const backendKeys = (obj) =>
    obj && typeof obj === 'object' && !Array.isArray(obj) ? Object.keys(obj) : [];
  const unknownBackends = [];
  for (const where of ['reference', 'noise', 'reference_drift_max_ratio']) {
    for (const k of backendKeys(baseline[where])) {
      // `default` 是门槛对象里的兜底档，不是后端名（S138 的三档：键在值对用它、
      // 键在值错判红、键不在才退 default）。
      if (KNOWN_TARGETS.includes(k) || k === 'default') continue;
      unknownBackends.push(`${where}.${k}`);
    }
  }
  add('PC-0', `基线后端键只含本门能判的（${KNOWN_TARGETS.join(' / ')}）`,
    unknownBackends.length === 0,
    unknownBackends.length === 0
      ? `基线里出现的后端键都在 ${KNOWN_TARGETS.join(' / ')} 之内`
      : `基线里有本门不判的后端键：${unknownBackends.join('、')}。本门只判 `
        + `${KNOWN_TARGETS.join(' / ')}，这些键里的数一条判据都读不到——`
        + '要么删掉它们，要么先让本门支持该后端再重新录制（否则那个后端的回归会被静默放过）');

  // PC-5 结构完备
  const structural = [];
  for (const [label, parsed] of [['wasm', wasm], ['native', native]]) {
    if (parsed.failed.length > 0) structural.push(`${label} failed: ${parsed.failed.join(', ')}`);
    const names = [...parsed.metrics.keys()];
    for (const req of REQUIRED_EXACT) {
      if (names.some((k) => req.re.test(k))) continue;
      // 精确名不在时，若存在「长得像」的项要点名——不然读者会以为指标真缺了，
      // 而实际是被同名前缀的另一个内核顶替。
      const lookalike = names.filter((k) => k.includes(req.key));
      structural.push(lookalike.length > 0
        ? `${label} 缺指标: ${req.key}（只有近似项 ${lookalike.slice(0, 2).join('、')}，不是同一项）`
        : `${label} 缺指标: ${req.key}`);
    }
    if (parsed.metrics.size < 12) structural.push(`${label} 只有 ${parsed.metrics.size} 条度量`);
  }
  // 「结构完备」包含两侧是同一批项。条数不等说明一侧少了度量，这条与 PC-2 的 missing
  // 互为印证而不重复：PC-2 说的是「清单内哪一项没测到」，这里说的是「两侧不对称」。
  if (wasm.metrics.size !== native.metrics.size) {
    structural.push(`两侧条数不等：${wasm.metrics.size} wasm / ${native.metrics.size} native`);
  }
  add('PC-5', '结构完备（关键指标齐全、无 failed）', structural.length === 0,
    structural.length === 0
      ? `${wasm.metrics.size} wasm / ${native.metrics.size} native 条度量（wasm/native 各取 ${samples} 份输出的最小值）`
      : structural.join('; '));

  // PC-1 复杂度缩放
  const band = baseline.scaling ?? {};
  for (const [key, label] of Object.entries(SCALING_NAMES)) {
    const [lo, hi] = band[key] ?? [0, Infinity];
    // 这两项不是后端名单，而是「本次已解析出的两份 ratio 各自叫什么」——ratioWasm /
    // ratioNative 在解析时就固定了，这里绑的是变量。名单本身见 KNOWN_TARGETS。
    for (const [target, ratios] of [['wasm', ratioWasm], ['native', ratioNative]]) {
      const got = ratios.get(label);
      if (got === undefined) {
        add(`PC-1.${key}.${target}`, `${label} (${target})`, false, '未测到 ratio 行');
        continue;
      }
      const ok = got >= lo && got <= hi;
      add(`PC-1.${key}.${target}`, `${label} (${target})`, ok,
        `ratio=${got}x，承诺带 [${lo}, ${hi}]${ok ? '' : ' ← 违约'}`);
    }
  }

  // PC-2 跨后端比率。判定域由 `baseline.cross_backend_items` 固定：清单内的项永远
  // 参与，清单外的项永远不参与。
  //
  // 改之前用的是"本次 native 中位数 ≥ minNativeMs"，等于让被测的量决定测什么：
  // 同机复跑，某项从 0.49 ms 抖到 0.51 ms，参与项数就从 14 变 15，承诺表里写死的
  // 项数与实测必然对不上——评审复跑一次就能看到两个数（S93）。
  // 老基线没有清单时，退回按**基线参考值**判定（不是按本次测量值），并提示重录。
  //
  // 两侧都取中位数（比值不该带 min 那样的下偏），且都用"这台机器此刻的典型值"。
  const cap = baseline.cross_backend_max_ratio ?? 5.0;
  const minNativeMs = baseline.cross_backend_min_native_ms ?? 0.5;
  const wasmMed = medianOf(wasmRuns.map((r) => r.metrics));
  const nativeMed = medianOf(nativeRuns.map((r) => r.metrics));
  const listed = Array.isArray(baseline.cross_backend_items) && baseline.cross_backend_items.length > 0
    ? baseline.cross_backend_items
    : null;
  const worst = [];
  const missing = [];
  const lowRes = [];
  // S133：域外也分两类。`unlistedWide` 是本轮够长却没被清单覆盖（真域缺口，
  // 承诺说覆盖而实际不管它）；`unlistedFast` 是本轮太短、本来就不该进域。
  // 混成一个数字时，读者无法分辨「我数过 16 个都不用管」与「有 16 个我根本没管」。
  const unlistedWide = [];
  const unlistedFast = [];
  if (listed) {
    for (const name of listed) {
      const w = wasmMed.get(name);
      const n = nativeMed.get(name);
      // 清单内的项本轮没测到，是证据缺口，不是"不在域内"。
      if (w === undefined || n === undefined) { missing.push(name); continue; }
      // 域固定，判定可变：这一项本轮快到接近计时器分辨率时，比值本身是噪声，
      // 记为"分辨率不足"不判违约，但逐项列出——不进判定域和退出判定是两件事。
      if (n < minNativeMs) { lowRes.push(name); continue; }
      worst.push({ name, ratio: w / n });
    }
    for (const name of wasmMed.keys()) {
      if (listed.includes(name) || !nativeMed.has(name)) continue;
      (nativeMed.get(name) < minNativeMs ? unlistedFast : unlistedWide).push(name);
    }
  } else {
    const refNative = baseline.reference?.native ?? {};
    for (const [name, w] of wasmMed) {
      const n = nativeMed.get(name);
      if (n === undefined) continue;
      const ref = refNative[name];
      if (ref !== undefined && ref < minNativeMs) continue;
      worst.push({ name, ratio: w / n });
    }
  }
  const worstSorted = worst.slice().sort((a, b) => b.ratio - a.ratio);
  const over = worstSorted.filter((x) => x.ratio > cap);
  const domainNote = listed
    ? `清单固定 ${listed.length} 项`
    : `清单未固化，按基线参考值判定，请 --record 重建`;
  const clip3 = (arr) => `${arr.slice(0, 3).join('; ')}${arr.length > 3 ? ' 等' : ''}`;
  // 两类分开写，截断口径与 missing/lowRes 一致。够长却没覆盖的那类是域缺口，
  // 必须点明——它和「太短所以不用管」在报告里绝不能长得一样。
  const unlistedNote = [
    unlistedWide.length > 0
      ? `；${unlistedWide.length} 项本轮 ≥ ${minNativeMs} ms 但不在清单内：${clip3(unlistedWide)}（够长却没覆盖，属域缺口，请 --record 重建或手工加入）`
      : '',
    unlistedFast.length > 0
      ? `；${unlistedFast.length} 项本轮 < ${minNativeMs} ms，不进判定域`
      : '',
  ].join('');
  // 域内多数项都快到测不准，说明这份基线已不适用于这台机器：不允许靠"分辨率
  // 不足"把判定面积悄悄缩掉。
  const lowResCap = 3;
  const tooManyLowRes = lowRes.length > lowResCap;
  // S132：「不判违约」不等于「不必说清是谁」。missing 与 over 都逐项报名字，
  // 只有 lowRes 一直只报个数——读者因此无从判断掉出判定域的那一项值不值得管。
  // 注释里写着「逐项列出」，这里把它兑现，截断口径与 missing 一致。
  const lowResNote = lowRes.length === 0
    ? ''
    : `，${lowRes.length} 项分辨率不足（${lowRes.slice(0, 3).join('; ')}${lowRes.length > 3 ? ' 等' : ''}）`;
  add('PC-2', `跨后端 wasm/native ≤ ${cap}x（${domainNote}）`,
    over.length === 0 && missing.length === 0 && !tooManyLowRes,
    missing.length > 0
      ? `清单内 ${missing.length} 项本轮没测到：${missing.slice(0, 3).join('; ')}${missing.length > 3 ? ' 等' : ''}`
      : tooManyLowRes
        ? `清单 ${listed.length} 项里 ${lowRes.length} 项分辨率不足（上限 ${lowResCap}）：${lowRes.slice(0, 3).join('; ')}${lowRes.length > 3 ? ' 等' : ''}——这份基线不适用本机，请 --record 重建`
        : over.length === 0
          ? `清单 ${listed ? listed.length : worst.length} 项，判定 ${worst.length} 项${lowResNote}；最差 ${worstSorted[0]?.name ?? '-'} ${worstSorted[0]?.ratio.toFixed(2) ?? '-'}x${unlistedNote}`
          : over.map((x) => `${x.name} ${x.ratio.toFixed(2)}x`).join('; '));

  // PC-3 回归预算。只在 reference 档生效：CI 跑在公共 runner 上，换机后
  // 绝对值与参考机基线不可比，硬比会把环境差异误判成代码回归。
  //
  // 判定用三个量，缺一不可：
  //   r      = min-of-N 现值 / 基线（与基线同一口径，两侧都是最小-of-N）
  //   noise  = 本次 N 份输出的 max/min —— 这台机器此刻对该项的重复性
  //   budget = max(1.35, noise, 基线记录时的噪声)，上限 noise_compensation_max_ratio
  // 噪声大于预算时，"1.35× 回归"与抖动在数学上不可分：把阈值抬到噪声本身并
  // 在输出里写明放宽了多少；噪声超过补偿上限（整机被别人占着）时不补偿，直接
  // 判本轮不可信。另有一条整体性判断：超过一半的项同时超预算，说明是整机降速
  // 而不是某个内核回归（真实回归不会同时命中互不相关的内核），按 §4 先 A/B。
  const tolerance = baseline.regression_max_ratio ?? 1.35;
  const noiseCap = baseline.noise_compensation_max_ratio ?? 2.0;
  const recordedNoiseAll = baseline.noise ?? {};
  // PC-3 只有在录制基线的同一台机器上才有意义。指纹不符时给"不判定"而不是
  // "判绿/判红"——两者都会让评审拿到一个看起来有效、实际无效的结论。
  const hostNote = describeHostMismatch(baseline.env, host);
  if (hostNote) {
    add('PC-3', `回归预算 ≤ ${tolerance}x 基线`, true,
      `skipped：${hostNote}。PC-3 是绝对耗时承诺，只在录制基线的同一台机器上成立；本项不参与违约判定，PC-1/PC-2/PC-4/PC-5 仍判`,
      'host-mismatch').skipped = true;
  } else if (profile === 'ci') {
    add('PC-3', `回归预算 ≤ ${tolerance}x 基线`, true,
      'skipped：ci 档不与参考机基线比绝对值（只在参考机跑 --profile=reference）',
      'ci-profile').skipped = true;
  } else if (
    Number.isFinite(baseline.samples)
    && (wasmRuns.length !== baseline.samples || nativeRuns.length !== baseline.samples)
  ) {
    // 最小-of-N 的左尾随 N 收缩：基线 5 份、判定 3 份，等于拿"best of 15"去要求
    // "best of 9"，两次运行之间那点真实差异会被系统性算成回归。宁可拒判。
    add('PC-3', `回归预算 ≤ ${tolerance}x 基线`, false,
      `采样数不一致：基线 ${baseline.samples} 份，本次 wasm ${wasmRuns.length} / native ${nativeRuns.length} 份。最小-of-N 的左尾随 N 收缩，两侧必须同 N，否则判定系统性偏红或偏绿`);
  } else {
    // S128：先量整机漂移，再判单项。
    //
    // 原判据用「超过一半的项同时超预算」（over >= ceil(checked*0.5)）区分「整机慢」与
    // 「单项回归」。这个 0.5 是拍的：62 项里 3 项超预算、其余 59 项都比基线慢 30% 时，
    // 它报「这 3 个内核回归了」——而事实是整机慢了 30%，那 3 项只是恰好越过了 1.35 线。
    // 整机慢的信号在**中位数**里：所有项一起变慢，中位数就跟着走；单项回归只抬高少数项。
    //
    // 于是判定分两段：中位漂移超过 reference_drift_max_ratio（默认 1.15）时，先把这层
    // 漂移剥掉，只看「比整机慢得更多」的项——一个都没有就判 notJudged('machine-slow')，
    // 有就照常判红。**不判绿**：整机慢可能掩盖全线退化，那种情形同样分不出来。
    const regressions = [];
    const widened = [];
    const items = [];
    const missing = [];
    for (const target of KNOWN_TARGETS) {
      const runs = target === 'wasm' ? wasmRuns : nativeRuns;
      const current = target === 'wasm' ? wasm.metrics : native.metrics;
      const recorded = baseline.reference[target] ?? {};
      const recordedNoise = recordedNoiseAll[target] ?? {};
      for (const [name, base] of Object.entries(recorded)) {
        const now = current.get(name);
        if (now === undefined) {
          // 只记是谁。定性交给报告那一段去说：这一项没有数据，不可判。
          missing.push(`${target}/${name}`);
          continue;
        }
        items.push({
          target,
          name,
          r: now / base,
          noise: Math.max(1, spreadOf(runs, name), recordedNoise[name] ?? 1),
        });
      }
    }
    const checked = items.length + missing.length;

    // S131：门槛可以是数字（两个后端共用一个），也可以是按后端给的对象
    // `{"wasm": 1.12, "native": 1.10}`（可带 `"default"`）。S130 把漂移改成按后端
    // 分别量之后，「每后端一个门槛」是最自然的下一步配置写法，而当时那句
    // `d >= (baseline.reference_drift_max_ratio ?? 1.15)` 对对象是 NaN 比较、恒 false，
    // 于是两个后端都不达门槛、漂移剥离整段被跳过，一次整机慢被静默报成 30 项回归。
    // `??` 只挡 null/undefined，挡不住类型不对——所以这里把「没给」与「给错」分开。
    const capProblems = [];
    const capByTarget = {};
    for (const target of KNOWN_TARGETS) {
      const r = driftCapOf(baseline.reference_drift_max_ratio, target);
      if (r.problem) capProblems.push(`${target}: ${r.problem}`);
      capByTarget[target] = r.cap;
    }

    // S130：漂移必须**按后端分别量**。
    //
    // 承诺写的是「同机同目标不出现性能回归」，而一个混合中位数把两个后端摊平了：
    // wasm 31 项全 1.40x、native 31 项全 1.00x 时，混合中位数（偶数取两中均值）是 1.20x，
    // 于是报告写「整机慢 20%」——这个数**不存在于任何一个后端**，而真相是「wasm 后端
    // 整体退化 40%、native 没动」。它把处置方向也指反了：整机慢该去降负载重跑，后端慢
    // 该去查那个后端。一个后端不该用另一个后端的正常当自己的挡箭牌。
    const groups = KNOWN_TARGETS.map((target) => {
      const own = items.filter((i) => i.target === target);
      const d = medianValue(own.map((i) => i.r));
      const cap = capByTarget[target];
      return {
        target,
        items: own,
        drift: d,
        cap,
        high: cap !== null && d !== null && d >= cap && own.length >= DRIFT_MIN_ITEMS,
      };
    });
    const highGroups = groups.filter((g) => g.high);
    const allHigh = highGroups.length > 0 && highGroups.length === groups.length;

    // 每项按「本组自己的漂移」剥离：判据与非漂移分支同一口径 max(1.35, 该项噪声)。
    const outliers = [];
    for (const g of groups) {
      for (const it of g.items) {
        const rel = g.high ? it.r / g.drift : it.r;
        if (rel <= tolerance) continue;
        if (it.noise > noiseCap) {
          outliers.push(
            `${it.target}/${it.name} ${it.r.toFixed(2)}x 且重复性 ${it.noise.toFixed(2)}x > 上限 ${noiseCap}x（不可判定，先降负载重跑）`,
          );
          continue;
        }
        const relBudget = Math.max(tolerance, it.noise);
        if (rel > relBudget) {
          // 括号里说「超了谁」。没有漂移时它原本印的是同一个 `rel`，于是
          // `2.00x（2.00x）` 看起来像两个不同的量；该印的是判它的那条预算。
          const compared = g.high
            ? `${g.target} 中位 ${g.drift.toFixed(2)}x 之外另有 ${rel.toFixed(2)}x，预算 ${tolerance.toFixed(2)}x`
            : `预算 ${tolerance.toFixed(2)}x`;
          outliers.push(
            `${it.target}/${it.name} ${it.r.toFixed(2)}x（${compared}`
              + `${relBudget > tolerance ? `，已按本机重复性放宽到 ${relBudget.toFixed(2)}x` : ''}）`,
          );
        } else if (relBudget > tolerance) {
          widened.push({ target: it.target, name: it.name, rel, noise: it.noise });
        }
      }
    }

    // 漂移报告：说清是哪一组慢、量到多少、没达门槛的那组又量到多少。
    const driftReport = groups
      .map((g) => `${g.target} 中位 ${g.drift === null ? '-' : g.drift.toFixed(2)}x`
        + `（${g.items.length} 项，门槛 ${g.cap === null ? '-' : `${g.cap.toFixed(2)}x`}${g.high ? '' : '，未达门槛改逐项判'}）`)
      .join(' / ');

    if (capProblems.length > 0) {
      add('PC-3', `回归预算 ≤ ${tolerance}x 基线`, false,
        `baseline.reference_drift_max_ratio 取值不认识（${capProblems.join('；')}）。`
          + `可以写一个数字（两个后端共用），或写成 {"wasm": 1.12, "native": 1.10}（可带 "default"）。`
          + `不认识时不允许静默退化成逐项判——那样一次整机慢会被报成几十项回归，`
          + `读者会去查内核而不是查配置。`);
    } else if (highGroups.length > 0 && missing.length === 0 && outliers.length === 0) {
      // 至少一组整体慢、且剥离后没有任何项单独超常 → 不可判定，不是绿。
      const peeled = groups.filter((g) => g.high);
      const maxRel = Math.max(...peeled.flatMap((g) => g.items.map((it) => it.r / g.drift)));
      // 「≤ 1.35x」这句话只有在真的没有项越过理想线时才成立。被噪声放宽过的项相对量会
      // 大于 1.35，照抄原句就是自相矛盾（1.40x ≤ 1.35x），必须换说法。
      const relVerdict = widened.length === 0
        ? `剥离后最大单项 ${maxRel.toFixed(2)}x ≤ ${tolerance}x`
        : `剥离后最大单项 ${maxRel.toFixed(2)}x，其中 ${widened.length} 项越过理想阈值 ${tolerance}x，`
          + `但都落在本机实测重复性带内（最宽 ${Math.max(...widened.map((w) => w.noise)).toFixed(2)}x）`;
      const who = allHigh
        ? '整机比录基线时慢'
        : `只有 ${highGroups.map((g) => g.target).join(' / ')} 后端比录基线时慢`;
      add('PC-3', `回归预算 ≤ ${tolerance}x 基线`, true,
        `不判定：${who}（${driftReport}）；${relVerdict}，`
          + `没有任何内核单独超过它所在后端。`
          + `整机慢不是代码回归，但也不能判绿——请在空闲时重跑，或按 docs/perf-commitment.md §4 在上一版 worktree 上 A/B`,
        'machine-slow').skipped = true;
    } else if (outliers.length > 0 || missing.length > 0) {
      const head = highGroups.length > 0
        ? `剥离 ${highGroups.map((g) => `${g.target} 中位 ${g.drift.toFixed(2)}x`).join(' / ')} 后仍有 `
        : '';
      // 两类问题处置方向相反，必须分开说：
      //   超预算 → 这项真的比基线慢，要去查内核为什么回归（A/B、翻 git log、比编译产物）
      //   没测到 → 这次根本没有数字，可能 benchmark 崩了、过滤器改错了、输出被截了，
      //            去查性能是白费；更不能把它算进「几项超常」的计数里
      // 原先合成 `${outliers.length + missing.length} 项超常`，一条
      // 「1 项超常： wasm/matmul … 缺测」自己否定了自己。
      const parts = [];
      if (outliers.length > 0) {
        parts.push(`${outliers.length} 项超过回归预算：${outliers.join('；')}`);
      }
      if (missing.length > 0) {
        parts.push(
          `${missing.length} 项本轮没测到，无数据可判（这不是回归，先查为什么没产出）：${missing.join('；')}`,
        );
      }
      add('PC-3', `回归预算 ≤ ${tolerance}x 基线`, false, `${head}${parts.join('；')}`);
    } else {
      // 没有任何一组整体慢 → 逐项判，这一支与 S128 之前逐字相同。
      const regressions = [];
      for (const it of items) {
        const { target, name, r, noise } = it;
        if (r <= tolerance) continue;
        if (noise > noiseCap) {
          regressions.push(
            `${target}/${name} ${r.toFixed(2)}x 超预算，且本项重复性 ${noise.toFixed(2)}x > 补偿上限 ${noiseCap}x（本轮不可判定，先降负载重跑）`,
          );
          continue;
        }
        const budget = Math.max(tolerance, noise);
        if (r > budget) {
          regressions.push(
            `${target}/${name} ${r.toFixed(2)}x > ${budget.toFixed(2)}x${budget > tolerance ? `（已按实测重复性 ${noise.toFixed(2)}x 放宽）` : ''}`,
          );
        } else {
          widened.push({ target, name, budget, noise });
        }
      }
      const widenedNote = widened.length === 0
        ? ''
        : `；按实测重复性放宽 ${widened.length} 项（最宽 ${Math.max(...widened.map((w) => w.noise)).toFixed(2)}x）`;
      add('PC-3', `回归预算 ≤ ${tolerance}x 基线`, regressions.length === 0,
        regressions.length === 0
          ? `${checked} 项对照基线（两侧均为最小-of-N，逐项阈值 ≥ 本机实测重复性）${widenedNote}`
          : regressions.join('; '));
    }
  }

  // PC-4 内存峰值
  const memCap = baseline.memory_max_mib ?? 24;
  if (memText === null || memText === undefined) {
    add('PC-4', `内存峰值 ≤ ${memCap} MiB`, false, '未提供 memcheck 输出');
  } else {
    const peak = parsePeakMib(memText);
    if (peak === null) {
      add('PC-4', `内存峰值 ≤ ${memCap} MiB`, false, 'memcheck 输出里没有 OS peak working set');
    } else {
      add('PC-4', `内存峰值 ≤ ${memCap} MiB`, peak <= memCap, `${peak} MiB，承诺 ≤ ${memCap} MiB`);
    }
  }

  return {
    ok: checks.every((c) => c.ok),
    checks,
    notJudged: collectNotJudged(checks),
  };
}

// 跳过原因的白名单：新增一条跳过分支却不写 reason 时，report 里会出现
// 'unspecified'，self-test 会把它当缺陷报出来，而不是让它混进 notJudged 了事。
export const NOT_JUDGED_REASONS = ['host-mismatch', 'ci-profile', 'machine-slow'];

export function collectNotJudged(checks) {
  return checks
    .filter((c) => c.skipped)
    .map((c) => ({
      id: c.id,
      reason: c.reason ?? 'unspecified',
      detail: c.detail,
    }));
}

async function readOrNull(path) {
  if (!path) return null;
  try {
    return await readFile(path, 'utf8');
  } catch {
    return null;
  }
}

async function readList(value) {
  if (!value) return { error: null, texts: [] };
  const paths = value.split(',').map((p) => p.trim()).filter(Boolean);
  const texts = [];
  for (const p of paths) {
    const text = await readOrNull(p);
    if (text === null) return { error: p, texts: [] };
    texts.push(text);
  }
  return { error: null, texts };
}

/**
 * 命令行契约。
 *
 * 旧实现是 `const opt = (k) => args.find((a) => a.startsWith(`--${k}=`))`，只认一种写法，
 * 而且从不问「这些参数我认识几个」。五种长相共用同一个洞：
 *   `--tgas`            → 无视，门照跑照绿
 *   `--record=x`        → 不是 `--record`，于是「重录基线」静默变成「判定并绿」，基线一个字节没变
 *   `--items=aut`       → mode 不匹配 auto，静默沿用旧清单
 *   `--min-samples=abc` → `samples < NaN` 为假，「每目标 ≥3 份样本」的保护消失
 *   `--mem memcheck.txt`→ 空格写法不认，PC-4 报「未提供 memcheck 输出」（其实提供了）
 */
export const PERF_SPEC = {
  flags: ['self-test', 'record'],
  values: [
    'wasm',
    'native',
    'mem',
    'profile',
    'baseline',
    'min-samples',
    'items',
    'os',
    'cpu',
    'cores',
    'moon',
    'host-cpu',
    'host-cores',
  ],
  positional: 0,
};

const intAtLeast = (raw, lo, name) => {
  if (raw === undefined) return { ok: true, n: undefined };
  const n = Number(raw);
  if (!Number.isInteger(n) || n < lo) {
    return { ok: false, detail: `--${name} 必须是 ≥ ${lo} 的整数（收到 ${raw}）` };
  }
  return { ok: true, n };
};

export function resolveOptions(argv) {
  const a = parseArgs(argv, PERF_SPEC);
  if (!a.ok) return a;

  const minSamples = intAtLeast(a.values['min-samples'], 1, 'min-samples');
  if (!minSamples.ok) return minSamples;
  const cores = intAtLeast(a.values.cores, 0, 'cores');
  if (!cores.ok) return cores;
  const hostCores = intAtLeast(a.values['host-cores'], 0, 'host-cores');
  if (!hostCores.ok) return hostCores;

  // 枚举型取值同样不能静默降级：`--items=aut` 曾让「按本次测量重算清单」变成
  // 「沿用旧清单」，`--profile=referenc` 会让 PC-3 照着 reference 档判绝对值。
  if (a.values.items !== undefined && a.values.items !== 'auto') {
    return { ok: false, detail: `--items 只接受 auto（收到 ${a.values.items}）` };
  }
  if (a.values.profile !== undefined && !['reference', 'ci'].includes(a.values.profile)) {
    return {
      ok: false,
      detail: `--profile 只接受 reference / ci（收到 ${a.values.profile}）`,
    };
  }

  return {
    ok: true,
    // S144：把 parseArgs 的产物一并交出去。`rejectSelfTestMixing` 要看 flags / values /
    // positional 三处才知道调用方到底给了什么——只留三个布尔字段就查不全。
    args: a,
    selfTest: a.flags.has('self-test'),
    record: a.flags.has('record'),
    v: a.values,
    minSamples: minSamples.n ?? 3,
    cores: cores.n ?? 0,
    hostCores: hostCores.n,
  };
}

async function main(opt_) {
  const v = opt_.v;
  const opt = (k) => v[k];
  const profile = opt('profile') ?? 'reference';
  const baselinePath = opt('baseline') ?? DEFAULT_BASELINE;
  const minSamples = opt_.minSamples;

  // `--record` 必须站在「要跟谁比」的那一档上（0.1.267）。
  //
  // `--profile=ci` 的语义是「不与参考机基线比绝对值」（PC-3 直接 skip），可 `--record`
  // 分支从不看 profile：在这档上录基线，产出的是一份自相矛盾的产物——**一份语义上
  // 不该比绝对值的测量，被写成了「要跟谁比」的那把尺子**。实测 rc=0、无任何警告：
  //
  //   --record --profile=ci ... → schema perf-baseline@1、env.cpu='unknown'、samples 3
  //
  // 且 `env.cpu` 默认落成 `'unknown'`，`describeHostMismatch` 比不出来就返回 null，
  // 于是 PC-3 在参考机上**不再 skip，而是照判**（`hostUnknownJudged`：未知主机也判）——
  // 拿 CI runner 的绝对耗时去比参考机的绝对耗时。判据一个字都没改，尺子被换了。
  if (opt_.record && profile === 'ci') {
    console.error(
      'perf gate 失败：--record 不能在 ci 档跑。ci 档的语义是「不与参考机基线比绝对值」（PC-3 直接 skip），用它录出来的基线自相矛盾——一份不该比绝对值的测量，会被写成「要跟谁比」的那把尺子',
    );
    console.log(
      JSON.stringify({ schema: 'perf-commit@2', ok: false, error: 'record-not-in-ci' }, null, 2),
    );
    process.exit(2);
  }

  const wasm = await readList(opt('wasm'));
  const native = await readList(opt('native'));
  const mem = await readList(opt('mem'));
  if (wasm.texts.length === 0 || native.texts.length === 0) {
    console.error(`perf gate 失败：需要 --wasm= 与 --native= 两份基准输出（多个文件用逗号分隔）${wasm.error ? `；读不到 ${wasm.error}` : ''}${native.error ? `；读不到 ${native.error}` : ''}`);
    console.log(JSON.stringify({ schema: 'perf-commit@2', ok: false, error: 'args' }, null, 2));
    process.exit(2);
  }
  const memPeaks = mem.texts.map(parsePeakMib).filter((v) => v !== null);
  const memText = memPeaks.length > 0 ? `  OS peak working set      : ${Math.max(...memPeaks)} MiB` : mem.texts[0] ?? null;

  // --record：用同一条命令重建基线，避免手工抄写数字。要求每目标 ≥ minSamples 份输出，
  // 否则记下的是某一次抖动的快照，PC-3 会长期假红或长期假绿。
  if (opt_.record) {
    const samples = Math.min(wasm.texts.length, native.texts.length);
    if (samples < minSamples) {
      console.error(`perf gate 失败：--record 需要每个目标至少 ${minSamples} 份运行输出（当前 wasm=${wasm.texts.length}、native=${native.texts.length}），多文件用逗号分隔`);
      console.log(JSON.stringify({ schema: 'perf-commit@2', ok: false, error: 'record-needs-samples' }, null, 2));
      process.exit(2);
    }
    const w = minOf(wasm.texts.map(parseMetrics).map((r) => r.metrics));
    const n = minOf(native.texts.map(parseMetrics).map((r) => r.metrics));
    // 基线必须记得住自己在哪台机器上录的：PC-3 比的是绝对耗时，`env` 就是那把尺子的
    // 刻度。此前这里写 `cpu: opt('cpu') ?? 'unknown'` / `cores: opt_.cores`——
    // 同一份文件里，判定侧（`hostFingerprint`）真去问 `os.cpus()`，录制侧没问。
    // 于是 `--record` 不传参就录出 `cpu 'unknown'`、`cores 0` 的基线，而这两个值
    // 在 `describeHostMismatch` 里都表示"比不出来，照判"。
    const recHost = hostFingerprint({
      cpu: opt('cpu'),
      cores: opt_.cores > 0 ? opt_.cores : undefined,
    });
    if (recordNeedsCpu(recHost)) {
      console.error(
        'perf gate 失败：--record 不能用一份说不出机器型号的指纹录基线（cpu 落成了 unknown）。PC-3 比的是绝对耗时，基线不记「跟谁比」，判定时只能按默认判——请传 --cpu，或在一台 os.cpus() 报得出型号的机器上录',
      );
      console.log(
        JSON.stringify({ schema: 'perf-commit@2', ok: false, error: 'record-needs-cpu' }, null, 2),
      );
      process.exit(2);
    }
    // 记录时顺手记下每项在 N 份样本里的重复性：判定时 `max(本次噪声, 记录噪声)`
    // 才是这台机器的真实分辨率，避免"某次录到三份恰好挨得很近"把预算收紧到不可测。
    const noiseOf = (texts) => {
      const runs = texts.map(parseMetrics);
      const out = {};
      for (const name of runs[0]?.metrics.keys() ?? []) {
        out[name] = Number(spreadOf(runs, name).toFixed(3));
      }
      return out;
    };
    const items = itemsFromNative(n, CROSS_BACKEND_MIN_NATIVE_MS);
    // S94：重录会改写"承诺覆盖哪些项"。先读旧基线，把清单的增减报到 stderr——
    // 贴边项（记录值贴着门限）进出判定域时，只有这一行字会告诉人域变了。
    let prevItems = null;
    try {
      const prevText = await readFile(baselinePath, 'utf8');
      prevItems = JSON.parse(prevText).cross_backend_items ?? null;
    } catch {
      prevItems = null;
    }
    // 默认沿用旧清单：清单是承诺，不该由每次重录重新投票。实测 0.1.242 的基线在本机
    // 重录一次，conv2d（记录 0.582 ms）掉到门限以下，清单就从 15 变 14——如果重录即
    // 重算，"固定下来的判定域"只是上一次录制的快照。`--items=auto` 才按本次测量重算。
    const decided = resolveItems({ prevItems, nativeMap: n, mode: opt('items') });
    console.error(decided.note);
    const baseline = {
      schema: 'perf-baseline@1',
      generated: new Date().toISOString(),
      sampling: `min-of-${samples}`,
      samples,
      env: {
        os: opt('os') ?? process.platform,
        cpu: recHost.cpu,
        cores: recHost.cores,
        moon: opt('moon') ?? 'unknown',
        node: process.version,
        note: '同一台机器、同一 build target 才可比；跨机请只比 PC-1/PC-2',
      },
      regression_max_ratio: 1.35,
      noise_compensation_max_ratio: 2.0,
      cross_backend_max_ratio: 5.0,
      cross_backend_min_native_ms: CROSS_BACKEND_MIN_NATIVE_MS,
      // S93：参与域固化进基线。记录时按"参考耗时 ≥ 门限"定一次清单，之后判定只认
      // 清单。这样"承诺覆盖哪些项"是一次可审计的决定，不是每次测量的副产品。
      // S94：清单的增减在 stderr 逐项报告（见上），写入侧不再静默。
      // S125：同一份差异也写进基线本身。stderr 只有当场的人看得见，而基线是被
      // 提交进 git、被归档、被下一个人读的那份东西——域变了却不在里面留痕，
      // 等于让「承诺覆盖哪些项」变成一次不可追的决定。
      cross_backend_items: decided.items,
      cross_backend_items_diff: decided.diff,
      memory_max_mib: 24,
      scaling: { add: [2.8, 6.5], matmul: [4.0, 12.5], softmax: [3.0, 7.5] },
      noise: {
        wasm: noiseOf(wasm.texts),
        native: noiseOf(native.texts),
      },
      reference: {
        wasm: Object.fromEntries(w),
        native: Object.fromEntries(n),
      },
      memory_observed_mib: parsePeakMib(memText ?? ''),
    };
    console.log(JSON.stringify(baseline, null, 2));
    return;
  }

  let baseline;
  try {
    baseline = JSON.parse(await readFile(baselinePath, 'utf8'));
  } catch (e) {
    console.error(`perf gate 失败：读不到基线 ${baselinePath}（${e.message}）`);
    console.log(JSON.stringify({ schema: 'perf-commit@2', ok: false, error: 'baseline-unreadable' }, null, 2));
    process.exit(2);
  }

  const result = evaluate({
    wasmText: wasm.texts,
    nativeText: native.texts,
    memText,
    baseline,
    profile,
    // S95：把"我在不在录制基线的那台机器上"交给门禁自己判断。--host-cpu / --host-cores
    // 允许显式声明（容器、CI runner 里 os.cpus() 常只看到限额后的核数）。
    host: hostFingerprint({ cpu: opt('host-cpu'), cores: opt_.hostCores }),
  });
  const report = {
    schema: 'perf-commit@2',
    profile,
    baseline: { path: baselinePath, generated: baseline.generated, env: baseline.env?.cpu },
    host: hostFingerprint({ cpu: opt('host-cpu'), cores: opt_.hostCores }),
    ok: result.ok,
    notJudged: result.notJudged,
    checks: result.checks,
  };
  console.log(JSON.stringify(report, null, 2));

  const failed = result.checks.filter((c) => !c.ok);
  if (!result.ok) {
    console.error(`perf gate 失败（${failed.length} 项）：\n - ` + failed.map((c) => `${c.id} ${c.name}: ${c.detail}`).join('\n - '));
    process.exit(1);
  }
}

const SELF_TEST = () => {
  // S93：跨后端的判定域由基线固定，不由本次测量决定。清单里的项永远参与，
  // 即使这一轮它快到接近计时器分辨率；不在清单里的项永远不参与，即使这一轮
  // 它慢到 0.55 ms。见下方 `domainStable`。
  const baseline = {
    scaling: { add: [2.5, 6.5], matmul: [4.0, 12.5], softmax: [2.5, 6.5] },
    env: { os: 'Windows 11 x86_64', cpu: 'i5-12600KF', cores: 16 },
    cross_backend_max_ratio: 5.0,
    regression_max_ratio: 1.35,
    memory_max_mib: 24,
    cross_backend_items: [
      'elementwise add [256, 1024]',
      'matmul 128x784 @ 784x128',
      'Linear 32x784 -> 128 (fwd)',
      'MLP 784-128-10 train step (bs=32)',
      'MLP 784-128-10 epoch, batch 64',
      'MLP 784-128-10 epoch, batch 64 in 4 slices',
      'conv2d 3x32x32 -> 8x32x32 k3',
      'softmax [256, 1024] dim=1',
      'log_softmax [256, 1024] dim=1',
      'exp [256, 1024]',
      'log [256, 1024]',
      'randn [256, 1024] (setup cost)',
    ],
    reference: { wasm: { 'matmul 128x784 @ 784x128': 8.0 }, native: { 'matmul 128x784 @ 784x128': 6.0 } },
  };
  const wasmText = `
elementwise add [256, 1024]: 2.00 ms/iter
matmul 128x784 @ 784x128: 8.00 ms/iter
Linear 32x784 -> 128 (fwd): 3.80 ms/iter
MLP 784-128-10 train step (bs=32): 11.0 ms/iter
MLP 784-128-10 epoch, batch 64: 16.0 ms/iter
MLP 784-128-10 epoch, batch 64 in 4 slices: 25.0 ms/iter
conv2d 3x32x32 -> 8x32x32 k3: 1.10 ms/iter
max_pool2d 8x32x32 k2: 0.10 ms/iter
softmax [256, 1024] dim=1: 7.00 ms/iter
log_softmax [256, 1024] dim=1: 6.80 ms/iter
exp [256, 1024]: 5.20 ms/iter
log [256, 1024]: 5.10 ms/iter
randn [256, 1024] (setup cost): 21.0 ms/iter
IR execute 6 nodes (bs=32): 0.20 ms/iter
scaling add, 4x elements: ratio=4.10x
scaling matmul, 8x flops: ratio=8.20x
scaling softmax, 4x elements: ratio=4.00x
`;
  const nativeText = wasmText.replace(/: 8\.00 ms\/iter/, ': 6.00 ms/iter');
  const mem = '  OS peak working set      : 13.33 MiB';
  const okRun = evaluate({ wasmText, nativeText, memText: mem, baseline });
  const badText = wasmText.replace('scaling add, 4x elements: ratio=4.10x', 'scaling add, 4x elements: ratio=15.90x');
  const badRun = evaluate({ wasmText: badText, nativeText, memText: mem, baseline });
  const slowText = wasmText.replace('matmul 128x784 @ 784x128: 8.00 ms/iter', 'matmul 128x784 @ 784x128: 12.00 ms/iter');
  const slowRun = evaluate({ wasmText: slowText, nativeText, memText: mem, baseline });
  const memBad = evaluate({ wasmText, nativeText, memText: '  OS peak working set      : 99.00 MiB', baseline });
  // 采样聚合：一份慢、两份正常的输出，取最小后应通过（否则等于用抖动判违约）。
  const noisy = wasmText.replace('matmul 128x784 @ 784x128: 8.00 ms/iter', 'matmul 128x784 @ 784x128: 20.00 ms/iter');
  const minPass = evaluate({ wasmText: [noisy, wasmText, noisy], nativeText, memText: mem, baseline });
  // 三份都慢，最小也超预算，必须红。
  const allSlow = evaluate({ wasmText: [noisy, noisy, noisy], nativeText: [noisy, noisy, noisy], memText: mem, baseline });
  // S72 噪声自适应：固定 1.35× 阈值在重复性差于预算的行上必然假红。阈值随实测
  // 重复性（三份输出的 max/min）抬高，但抬不过补偿上限。
  const withMatmul = (vals) => vals.map((v) => wasmText.replace('matmul 128x784 @ 784x128: 8.00 ms/iter', `matmul 128x784 @ 784x128: ${v.toFixed(2)} ms/iter`));
  // 11/13/16 → 最小 11（1.375×）但本项重复性 1.45×，抬阈值后通过。
  const noiseWidened = evaluate({ wasmText: withMatmul([11.0, 13.0, 16.0]), nativeText, memText: mem, baseline });
  // 20/21/22 → 2.5× 且重复性 1.1×，噪声盖不住，必须红。
  const noiseStillCaught = evaluate({ wasmText: withMatmul([20.0, 21.0, 22.0]), nativeText, memText: mem, baseline });
  // 11/14/26 → 重复性 2.36× 超过补偿上限 2.0×，本轮不可判定，必须红。
  const noiseCapHit = evaluate({ wasmText: withMatmul([11.0, 14.0, 26.0]), nativeText, memText: mem, baseline });
  // 基线记录时就记下 1.45× 噪声：本次三份贴得再近也不能把预算收紧到 1.35×。
  const recordedRespected = evaluate({
    wasmText: withMatmul([11.0, 11.2, 11.4]),
    nativeText,
    memText: mem,
    baseline: { ...baseline, noise: { wasm: { 'matmul 128x784 @ 784x128': 1.45 }, native: {} } },
  });
  // 整机降速：互不相关的十来个内核同时 2× 慢。真实回归不会这样，判为不可判定
  // 而不是让人去逐个内核找死代码。
  const kernelNames = Array.from({ length: 12 }, (_, i) => `kernel ${i}`);
  const manyText = (v) => `${kernelNames.map((n) => `${n}: ${v.toFixed(2)} ms/iter`).join('\n')}\n`
    + 'scaling add, 4x elements: ratio=4.00x\nscaling matmul, 8x flops: ratio=8.00x\nscaling softmax, 4x elements: ratio=4.00x\n';
  const manyBaseline = {
    ...baseline,
    reference: {
      wasm: Object.fromEntries(kernelNames.map((n) => [n, 1.0])),
      native: Object.fromEntries(kernelNames.map((n) => [n, 1.0])),
    },
  };
  const systemicRun = evaluate({ wasmText: [manyText(2.0), manyText(2.0), manyText(2.0)], nativeText: manyText(2.0), memText: mem, baseline: manyBaseline });
  const systemicNote = systemicRun.checks.find((c) => c.id === 'PC-3')?.detail ?? '';
  const systemicNowNotJudged = systemicRun.notJudged.some((n) => n.id === 'PC-3' && n.reason === 'machine-slow');
  // S72 比值聚合：比值有下界，取最小值会把噪声单向翻译成"跌破承诺带"。
  // add 的三次比值 2.10/4.10/4.30（承诺带 [2.5, 6.5] 起）：取最小会红，取中位数应绿。
  const withAddRatio = (vals) => vals.map((v) => wasmText.replace('scaling add, 4x elements: ratio=4.10x', `scaling add, 4x elements: ratio=${v.toFixed(2)}x`));
  const ratioMedian = evaluate({ wasmText: withAddRatio([2.1, 4.1, 4.3]), nativeText, memText: mem, baseline });
  // 三次都低就是真违约，中位数也救不回来。
  const ratioMedianCaught = evaluate({ wasmText: withAddRatio([1.9, 2.0, 2.1]), nativeText, memText: mem, baseline });
  // 采样数与基线不一致：5 份基线 vs 1 份输入，拒判而不是偏红。
  const sampleMismatch = evaluate({ wasmText, nativeText, memText: mem, baseline: { ...baseline, samples: 5 } });
  const pass = okRun.ok && !badRun.ok && !slowRun.ok && !memBad.ok && minPass.ok && !allSlow.ok
    && noiseWidened.ok && !noiseStillCaught.ok && !noiseCapHit.ok && recordedRespected.ok
    && ratioMedian.ok && !ratioMedianCaught.ok && !sampleMismatch.ok
    && systemicNote.includes('整机比录基线时慢') && systemicNowNotJudged;

  // S93 判定域：同一份基线、同一份 wasm，只把 native 的 max_pool2d 从 0.10 ms
  // （低于 0.5 ms 分辨率）抬到 0.55 ms，参与项数就从 12 变 13 —— "承诺覆盖哪些项"
  // 随一次抖动而变，评审复跑看到的项数必然和文档写的不同。判定域必须由基线说明，
  // 不能由本次测量反向定义。
  const countOf = (run) => Number((run.checks.find((c) => c.id === 'PC-2')?.detail ?? '').match(/清单 (\d+) 项/)?.[1] ?? -1);
  const domainLow = evaluate({ wasmText, nativeText, memText: mem, baseline });
  const domainHigh = evaluate({
    wasmText,
    nativeText: nativeText.replace('max_pool2d 8x32x32 k2: 0.10 ms/iter', 'max_pool2d 8x32x32 k2: 0.55 ms/iter'),
    memText: mem,
    baseline,
  });
  const domainStable = countOf(domainLow) > 0 && countOf(domainLow) === countOf(domainHigh);
  // 清单内侧缺数据：这一项本轮没测到，不能当成"不在域内"悄悄放行。
  const missingText = wasmText.replace('exp [256, 1024]: 5.20 ms/iter\n', '')
    .replace('exp [256, 1024]: 5.20 ms/iter', '');
  const domainMissing = evaluate({ wasmText: missingText, nativeText, memText: mem, baseline });
  const missingCaught = !domainMissing.ok;
  // 域内多数项都掉到分辨率以下：不许靠"分辨率不足"把判定面积悄悄缩掉。
  const fourFast = nativeText
    .replace('elementwise add [256, 1024]: 2.00 ms/iter', 'elementwise add [256, 1024]: 0.10 ms/iter')
    .replace('Linear 32x784 -> 128 (fwd): 3.80 ms/iter', 'Linear 32x784 -> 128 (fwd): 0.10 ms/iter')
    .replace('matmul 128x784 @ 784x128: 6.00 ms/iter', 'matmul 128x784 @ 784x128: 0.10 ms/iter')
    .replace('exp [256, 1024]: 5.20 ms/iter', 'exp [256, 1024]: 0.10 ms/iter');
  const domainLowRes = evaluate({ wasmText, nativeText: fourFast, memText: mem, baseline });
  const lowResCaught = !domainLowRes.ok;
  // S132：掉出判定域的那一项必须有名有姓。注释写「逐项列出」，实现一直只给个数——
  // 一个不判违约却也不说清是谁的盲区，读者没法判断它值不值得管。
  const oneSlow = nativeText.replace('conv2d 3x32x32 -> 8x32x32 k3: 1.10 ms/iter', 'conv2d 3x32x32 -> 8x32x32 k3: 0.40 ms/iter');
  const oneLowRes = evaluate({ wasmText, nativeText: oneSlow, memText: mem, baseline });
  const oneLowResPc2 = oneLowRes.checks.find((c) => c.id === 'PC-2');
  const lowResNamed = oneLowRes.ok === true
    && /1 项分辨率不足（conv2d 3x32x32 -> 8x32x32 k3）/.test(oneLowResPc2.detail);
  // 超过上限时那句判红说明也要报名字，截断口径与 missing 一致（3 项 + 等）。
  const lowResNamedAtCap = domainLowRes.checks.find((c) => c.id === 'PC-2');
  const lowResCapNamed = !domainLowRes.ok
    && /上限 3）：elementwise add \[256, 1024\]; matmul 128x784/.test(lowResNamedAtCap.detail);
  // S133：域外项分两类写。真实 perf 里 16 项域外全部太短（< 0.5 ms），但报告原来
  // 只说「16 项未入清单」——「我数过它们都不用管」与「有 16 个我根本没管」长得一样。
  const okPc2 = okRun.checks.find((c) => c.id === 'PC-2');
  const unlistedFastSplit = /2 项本轮 < 0\.5 ms，不进判定域/.test(okPc2.detail)
    && !/但不在清单内/.test(okPc2.detail);
  // 域外够长项（native 0.20 → 0.80，wasm 仍 0.20）是域缺口，必须点名并说清它是缺口，
  // 不能混进「太短所以不用管」。
  const wideOut = evaluate({
    wasmText,
    nativeText: nativeText.replace('IR execute 6 nodes (bs=32): 0.20 ms/iter', 'IR execute 6 nodes (bs=32): 0.80 ms/iter'),
    memText: mem,
    baseline,
  });
  const widePc2 = wideOut.checks.find((c) => c.id === 'PC-2');
  const unlistedWideNamed = wideOut.ok === true
    && /1 项本轮 ≥ 0\.5 ms 但不在清单内：IR execute 6 nodes \(bs=32\)（够长却没覆盖，属域缺口/.test(widePc2.detail)
    && /1 项本轮 < 0\.5 ms，不进判定域/.test(widePc2.detail);
  // S134：关键指标按精确名认。`softmax` 那条整行消失时，`log_softmax` 曾靠子串冒充它，
  // 让「结构完备」在 PC-2 报「没测到」的同一份输入上判绿——两个检查项互相矛盾。
  const noSoftmax = wasmText.replace('softmax [256, 1024] dim=1: 7.00 ms/iter\n', '');
  const noSoftmaxRun = evaluate({ wasmText: noSoftmax, nativeText, memText: mem, baseline });
  const noSoftmaxPc5 = noSoftmaxRun.checks.find((c) => c.id === 'PC-5');
  const requiredExactNotSubstring = noSoftmaxPc5.ok === false
    && /缺指标: softmax（只有近似项 log_softmax \[256, 1024\] dim=1，不是同一项）/.test(noSoftmaxPc5.detail);
  // 两侧不是同一批项时，「结构完备」不能只说数字。少的那一侧恰好少 1 条——
  // 用差值判，不写死条数（fixture 一改数字就假红）。
  const symMatch = /两侧条数不等：(\d+) wasm \/ (\d+) native/.exec(noSoftmaxPc5.detail ?? '');
  const pc5Symmetry = symMatch !== null && Number(symMatch[2]) - Number(symMatch[1]) === 1;
  const pc5CleanOk = okRun.checks.find((c) => c.id === 'PC-5')?.ok === true;
  // S94 写入侧：判定域被固定进基线后，产生它的那一步仍可静默改写它。重录时贴边项
  // （native 记录值贴着 0.5 ms）在 +0.05 / −0.05 之间进出，判定域就换了一批项，
  // 而 stdout 只有一份新基线——没有一行字说"域变了"。同一形状的第二个问题：
  // 记录用的门限在 `.filter(([, v]) => v >= 0.5)` 与 `cross_backend_min_native_ms: 0.5`
  // 各写一次，改一处就分裂成两套口径。
  const prevItems = baseline.cross_backend_items;
  const plusOne = [...prevItems, 'max_pool2d 8x32x32 k2'].sort();
  const noteAdded = describeItemsDiff(prevItems, plusOne);
  const noteSame = describeItemsDiff(prevItems, [...prevItems]);
  const noteFirst = describeItemsDiff(null, prevItems);
  const noteRemoved = describeItemsDiff(plusOne, prevItems);
  const recordNoteReported = noteAdded.includes('+1') && noteAdded.includes('-0')
    && noteAdded.includes('max_pool2d 8x32x32 k2');
  const recordNoteQuietWhenSame = noteSame.includes('无变化');
  const recordNoteFirstTime = noteFirst.includes('首次');
  const recordNoteRemoval = noteRemoved.includes('-1') && noteRemoved.includes('max_pool2d 8x32x32 k2');
  const recordItemsThreshold = (() => {
    const picked = itemsFromNative(new Map([['a', 0.51], ['b', 0.49]]), baseline.cross_backend_min_native_ms ?? 0.5);
    return picked.length === 1 && picked[0] === 'a';
  })();
  // 写入侧的真正修法：重录不重新投票。旧清单 12 项，本次多出一项 0.55 ms——
  // 默认必须仍是 12 项，只报"1 项不在清单内"；`--items=auto` 才变成 13 项。
  const nativeMap13 = new Map([
    ...prevItems.map((n) => [n, 5.0]),
    ['max_pool2d 8x32x32 k2', 0.55],
  ]);
  const carry = resolveItems({ prevItems, nativeMap: nativeMap13 });
  const carryOverKept = carry.items.length === prevItems.length
    && carry.note.includes(`沿用 ${prevItems.length} 项`) && carry.note.includes('不在清单内');
  const autoRecalc = resolveItems({ prevItems, nativeMap: nativeMap13, mode: 'auto' });
  const autoFlagRecalcs = autoRecalc.items.length === prevItems.length + 1 && autoRecalc.note.includes('+1');
  // 清单内某项目本次降到门限以下：仍留在域内（判定时记分辨率不足），不许从清单里删掉。
  const belowMap = new Map(prevItems.map((n) => [n, n === 'exp [256, 1024]' ? 0.2 : 5.0]));
  const belowKept = resolveItems({ prevItems, nativeMap: belowMap });
  const belowFloorKept = belowKept.items.includes('exp [256, 1024]')
    && belowKept.items.length === prevItems.length && belowKept.note.includes('低于门限');
  // 清单内某项本次根本没测到：仍留在域内，判定时会判红（证据缺口不等于除名）。
  const gapMap = new Map(prevItems.filter((n) => n !== 'log [256, 1024]').map((n) => [n, 5.0]));
  const missingKept = resolveItems({ prevItems, nativeMap: gapMap });
  const missingItemKept = missingKept.items.includes('log [256, 1024]')
    && missingKept.note.includes('未测到');
  // S125：清单变了这件事只写在 stderr，基线文件里只剩新数组——域的变化不可追。
  // 差异要先成为结构，才可能被写进基线、被归档、被下一个人读到。
  // 取一个不在自测基线清单里的名字：用已在清单内的名字会让 prev 出现重复项，
  // removed 数成 2，断言就测不到它想测的东西。
  const removedName = 'deleted_op [128, 128]';
  const prev15 = [...prevItems, removedName];
  // 精确场景：上一份基线含这个算子，本次测量里它整个没出现（重命名/删项）。
  const mapNoConv2d = new Map(prevItems.map((n) => [n, 5.0]));
  const autoDiff = resolveItems({ prevItems: prev15, nativeMap: mapNoConv2d, mode: 'auto' });
  const pureDiff = itemsDiff(prev15, prevItems, { mode: 'auto' });
  const diffRecordsRemoval = pureDiff.mode === 'auto'
    && pureDiff.prev_count === prev15.length
    && pureDiff.count === prevItems.length
    && pureDiff.removed.length === 1 && pureDiff.removed.includes(removedName)
    && pureDiff.added.length === 0
    && pureDiff.first === false;
  // 结构层做对还不够：resolveItems 必须真的把它带出去，否则调用方拿不到。
  const autoDiffWired = autoDiff.diff.mode === 'auto'
    && autoDiff.diff.count === autoDiff.items.length;
  // 沿用清单时域的名义没变，但三类偏差必须留在 diff 里：它们是下一次该不该动
  // 清单的唯一证据，只存在于那行 stderr 就等于不存在。
  const carryDiff = carry.diff.mode === 'carry'
    && Array.isArray(carry.diff.unlisted)
    && Array.isArray(carry.diff.below)
    && Array.isArray(carry.diff.missing)
    && carry.diff.added.length === 0 && carry.diff.removed.length === 0;
  // 首次固化：没有上一份可 diff，`first` 必须为真、added 是全量，removed 为空。
  const firstDiff = resolveItems({ prevItems: null, nativeMap: nativeMap13 }).diff;
  const firstTimeFlags = firstDiff.first === true
    && firstDiff.prev_count === 0
    && firstDiff.removed.length === 0
    && firstDiff.added.length === firstDiff.count;
  // 没变的时候 diff 也必须是「空的却写着」：added/removed 皆空、两侧计数相等，
  // 否则「无变化」与「没记录」在产物里分不开。
  const sameDiff = itemsDiff(['a', 'b'], ['a', 'b']);
  const diffQuietWhenSame = sameDiff.added.length === 0 && sameDiff.removed.length === 0
    && sameDiff.count === sameDiff.prev_count && sameDiff.count === 2;
  // 渲染层与结构层必须说同一件事：note 里的 +/- 计数要与 diff 对齐。
  const noteMatchesDiff = describeItemsDiff(prev15, prevItems)
    .includes(`+${pureDiff.added.length} 新增 / -${pureDiff.removed.length} 移除`)
    && pureDiff.removed.length === 1;
  // S95 参考机：PC-3 是绝对耗时承诺，只在录制基线的机器上成立。基线里记了
  // env.cpu / env.cores，但判定时从不读——换机跑 reference 档，会把 CPU 差异
  // 整片判成回归，报告里却没有任何一行说"你不是在一号机上"。
  const slowOnAnyHost = withMatmul([30.0, 30.0, 30.0]);
  const otherHost = { cpu: 'AMD Ryzen 9 7950X 16-Core Processor', cores: 32, os: 'linux' };
  const onOtherHost = evaluate({ wasmText: slowOnAnyHost, nativeText, memText: mem, baseline, host: otherHost });
  const pc3Other = onOtherHost.checks.find((c) => c.id === 'PC-3');
  const hostMismatchNotJudged = pc3Other.ok === true && pc3Other.skipped === true
    && pc3Other.detail.includes('非参考机')
    && onOtherHost.notJudged.some((n) => n.id === 'PC-3' && n.reason === 'host-mismatch');
  // 同一条 notJudged 里必须能分出「ci 档本来不判绝对值」：只报 id 时，归档的
  // perf-commit.json 与外机跳过长得一模一样，读的人只能去猜或者翻原文。
  const onCiProfile = evaluate({ wasmText: slowOnAnyHost, nativeText, memText: mem, baseline, profile: 'ci' });
  const ciProfileNotJudged = onCiProfile.ok === true
    && onCiProfile.notJudged.length === 1
    && onCiProfile.notJudged[0].id === 'PC-3'
    && onCiProfile.notJudged[0].reason === 'ci-profile'
    && typeof onCiProfile.notJudged[0].detail === 'string'
    && onCiProfile.notJudged[0].detail.length > 0;
  const reasonsDistinguishable = hostMismatchNotJudged && ciProfileNotJudged
    && onOtherHost.notJudged[0].reason !== onCiProfile.notJudged[0].reason;
  // 新增跳过分支却忘了写 reason：必须落成 'unspecified' 而不是静默省略字段，
  // 否则「没写原因」和「没有原因」在报告里是同一件事。
  const unspecifiedSurfaced = collectNotJudged([
    { id: 'PC-X', skipped: true, detail: '未知分支' },
  ])[0].reason === 'unspecified';
  const reasonWhitelistHonest = NOT_JUDGED_REASONS.every((r) => r !== 'unspecified');
  // 不判定的项仍要带 detail：只有 reason 没有原文，等于把「为什么」换个名字接着藏。
  const notJudgedCarriesDetail = onOtherHost.notJudged.every(
    (n) => typeof n.detail === 'string' && n.detail.length > 0);
  const sameHost = { cpu: '12th Gen Intel(R) Core(TM) i5-12600KF', cores: 16, os: 'win32' };
  const onSameHost = evaluate({ wasmText: slowOnAnyHost, nativeText, memText: mem, baseline, host: sameHost });
  const pc3Same = onSameHost.checks.find((c) => c.id === 'PC-3');
  const hostMatchJudged = pc3Same.ok === false && !pc3Same.skipped;

  // S128：整机漂移。原判据靠「超过一半项超预算」认整机慢，这个 0.5 是拍的：
  // 62 项里 2 项超、其余 59 项都慢 30% 时，它把 2 项判成回归——而它们是跟着整机慢的。
  // 整机慢写在**中位数**里：所有项一起慢，中位数跟着走；单项回归只抬高少数项。
  const mkRef = (text, factor) => {
    const out = {};
    for (const line of String(text).trim().split('\n')) {
      const m = /^(.+?): ([\d.]+) ms\/iter$/.exec(line.trim());
      if (m) out[m[1]] = Number(m[2]) / factor;
    }
    return out;
  };
  const driftBaseline = {
    ...baseline,
    reference: { wasm: mkRef(wasmText, 1.30), native: mkRef(nativeText, 1.30) },
  };
  // 整机慢 30%，没有任何一项单独超常 → 不可判定，不判红
  const driftAll = evaluate({ wasmText, nativeText, memText: mem, baseline: driftBaseline, host: sameHost });
  const driftPc3 = driftAll.checks.find((c) => c.id === 'PC-3');
  const driftNotJudged = driftPc3.ok === true && driftPc3.skipped === true
    && driftAll.notJudged.some((n) => n.id === 'PC-3' && n.reason === 'machine-slow');
  // 反向：整机慢之外还有一项真 2.60x，不许被漂移一起放过，且要说出它是相对的多少
  const hotName = 'Linear 32x784 -> 128 (fwd)';
  const hotNativeText = nativeText.replace(
    new RegExp(`${hotName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}: [\\d.]+`),
    `${hotName}: ${(driftBaseline.reference.native[hotName] * 2.60).toFixed(3)}`,
  );
  const driftOutlier = evaluate({
    wasmText, nativeText: hotNativeText, memText: mem, baseline: driftBaseline, host: sameHost,
  });
  const driftOutlierPc3 = driftOutlier.checks.find((c) => c.id === 'PC-3');
  const driftOutlierCaught = driftOutlierPc3.ok === false && !driftOutlierPc3.skipped
    && /之外另有/.test(driftOutlierPc3.detail);
  // 漂移正常（1.0x）时判定口径不许变：这是「新规则有没有误伤日常」的那一半
  const driftQuiet = evaluate({
    wasmText, nativeText,
    memText: mem,
    baseline: { ...baseline, reference: { wasm: mkRef(wasmText, 1.0), native: mkRef(nativeText, 1.0) } },
    host: sameHost,
  });
  const driftQuietPc3 = driftQuiet.checks.find((c) => c.id === 'PC-3');
  const driftQuietOk = driftQuietPc3.ok === true && !driftQuietPc3.skipped;
  // 少样本：只有 2 项时，其中 1 项慢 1.5x，中位数 1.25 会被误读成「整机慢 25%」——
  // 项数不足时不许走漂移分支，必须照常判红（用原始 baseline，它只有 matmul 一项）
  const fewItems = evaluate({
    wasmText, nativeText, memText: mem,
    baseline: { ...baseline, reference: { wasm: { 'matmul 128x784 @ 784x128': 8.0 }, native: { 'matmul 128x784 @ 784x128': 4.0 } } },
    host: sameHost,
  });
  const fewPc3 = fewItems.checks.find((c) => c.id === 'PC-3');
  const driftNeedsSamples = fewPc3.ok === false && !fewPc3.skipped;
  const medianValueOk = medianValue([3, 1, 2]) === 2
    && medianValue([1, 2, 3, 4]) === 2.5
    && medianValue([]) === null
    && medianValue([1, null, 3]) === 2;
  // S129：漂移分支必须带上逐项噪声补偿，不能把 1.35 当硬线。
  // fixture 里 exp 的基线是 5.20/1.30 = 4.00，把它抬到 r=1.82 就是 rel = 1.40：
  // 越过理想阈值 1.35，但本机对 exp 的重复性记录是 1.68x，1.40 在它自己的抖动带里。
  const driftNoiseBase = {
    ...driftBaseline,
    noise: { wasm: { 'exp [256, 1024]': 1.68 }, native: {} },
  };
  const expAt = (r) => wasmText.replace(
    'exp [256, 1024]: 5.20 ms/iter',
    `exp [256, 1024]: ${(driftNoiseBase.reference.wasm['exp [256, 1024]'] * r).toFixed(3)} ms/iter`,
  );
  const driftNoiseRelax = evaluate({
    wasmText: expAt(1.82), nativeText, memText: mem, baseline: driftNoiseBase, host: sameHost,
  });
  const driftNoiseRelaxPc3 = driftNoiseRelax.checks.find((c) => c.id === 'PC-3');
  const driftNoiseRelaxed = driftNoiseRelaxPc3.ok === true && driftNoiseRelaxPc3.skipped === true
    && /重复性带内/.test(driftNoiseRelaxPc3.detail);
  // 反向：同一项抬到 rel=2.17，越过 1.68 的噪声带，仍必须红
  const driftNoiseLoud = evaluate({
    wasmText: expAt(2.821), nativeText, memText: mem, baseline: driftNoiseBase, host: sameHost,
  });
  const driftNoiseLoudPc3 = driftNoiseLoud.checks.find((c) => c.id === 'PC-3');
  const driftNoiseStillCaught = driftNoiseLoudPc3.ok === false && !driftNoiseLoudPc3.skipped
    && /已按本机重复性放宽到 1\.68x/.test(driftNoiseLoudPc3.detail);
  // S130：漂移要按后端分别量。wasm 31 项全 1.40x、native 31 项全 1.00x 时，混合中位数
  // 是 1.20x——那个数不存在于任何一个后端，而报告会写「整机慢 20%」，把处置方向指反。
  const splitBaseline = {
    ...baseline,
    reference: { wasm: mkRef(wasmText, 1.40), native: mkRef(nativeText, 1.00) },
  };
  const splitRun = evaluate({ wasmText, nativeText, memText: mem, baseline: splitBaseline, host: sameHost });
  const splitPc3 = splitRun.checks.find((c) => c.id === 'PC-3');
  const backendSplitReported = splitPc3.ok === true && splitPc3.skipped === true
    && /只有 wasm 后端比录基线时慢/.test(splitPc3.detail)
    && /wasm 中位 1\.40x/.test(splitPc3.detail)
    && /native 中位 1\.00x/.test(splitPc3.detail)
    && splitRun.notJudged.some((n) => n.id === 'PC-3' && n.reason === 'machine-slow');
  // 反向：两个后端都慢 1.40x 时，仍要说「整机」——分组不许把真·整机慢拆丢
  const bothBaseline = {
    ...baseline,
    reference: { wasm: mkRef(wasmText, 1.40), native: mkRef(nativeText, 1.40) },
  };
  const bothRun = evaluate({ wasmText, nativeText, memText: mem, baseline: bothBaseline, host: sameHost });
  const bothPc3 = bothRun.checks.find((c) => c.id === 'PC-3');
  const backendBothHigh = bothPc3.ok === true && bothPc3.skipped === true
    && /整机比录基线时慢/.test(bothPc3.detail)
    && /wasm 中位 1\.40x/.test(bothPc3.detail)
    && /native 中位 1\.40x/.test(bothPc3.detail);
  // S131：门槛可以是数字、也可以按后端给。给错类型时必须显式报错——`d >= {}` 是
  // NaN 比较恒 false，会把「整机慢」静默翻成「几十项回归」，比不判更糟。
  const perBackendCap = { ...bothBaseline, reference_drift_max_ratio: { wasm: 1.12, native: 1.1 } };
  const perBackendRun = evaluate({ wasmText, nativeText, memText: mem, baseline: perBackendCap, host: sameHost });
  const perBackendPc3 = perBackendRun.checks.find((c) => c.id === 'PC-3');
  const driftCapPerBackend = perBackendPc3.ok === true && perBackendPc3.skipped === true
    && /门槛 1\.12x/.test(perBackendPc3.detail)
    && /门槛 1\.10x/.test(perBackendPc3.detail);
  const unreadableCap = { ...bothBaseline, reference_drift_max_ratio: 'loose' };
  const unreadableRun = evaluate({ wasmText, nativeText, memText: mem, baseline: unreadableCap, host: sameHost });
  const unreadablePc3 = unreadableRun.checks.find((c) => c.id === 'PC-3');
  const driftCapUnreadable = unreadablePc3.ok === false && !unreadablePc3.skipped
    && /取值不认识/.test(unreadablePc3.detail);
  // 纯函数：没给 / 数字 / 对象取本后端 / 对象只给 default / 对象缺键 / 数组
  const driftCapOfOk = driftCapOf(undefined, 'wasm').cap === 1.15
    && driftCapOf(1.2, 'native').cap === 1.2
    && driftCapOf({ wasm: 1.12, native: 1.1 }, 'native').cap === 1.1
    && driftCapOf({ default: 1.2 }, 'wasm').cap === 1.2
    && typeof driftCapOf({ wasm: 1.12 }, 'native').problem === 'string'
    && typeof driftCapOf([1.12], 'wasm').problem === 'string';
  // S138：对象里「键不在」与「键在、但值不是数字」是两件事，不能都说成「没有这个键」。
  // 最坏的一种是 `{wasm: "1.20", default: 1.10}`：值是个字符串，静默退到 default，
  // 用户设的 wasm 门槛从未生效，而报告里连一个字都没有——配置看着已经改了。
  const capTypedKey = driftCapOf({ wasm: '1.20' }, 'wasm');
  const capTypedKeyWithDefault = driftCapOf({ wasm: '1.20', default: 1.1 }, 'wasm');
  const capTypedDefault = driftCapOf({ default: '1.10' }, 'native');
  const capMissingKey = driftCapOf({ native: 1.1 }, 'wasm');
  const driftCapShapesOk = capTypedKey.cap === null
    && /wasm/.test(capTypedKey.problem) && /1\.20/.test(capTypedKey.problem)
    && !/没有 wasm/.test(capTypedKey.problem)
    && capTypedKeyWithDefault.cap === null
    && capTypedDefault.cap === null && /default/.test(capTypedDefault.problem)
    && capMissingKey.cap === null && /没有 wasm/.test(capMissingKey.problem);
  // 基线没记机器指纹（老基线）：不能凭空认定"不是参考机"，仍判，只是无从比对。
  const onLegacyBaseline = evaluate({
    wasmText: slowOnAnyHost, nativeText, memText: mem,
    baseline: { ...baseline, env: undefined }, host: otherHost,
  });
  const legacyPc3 = onLegacyBaseline.checks.find((c) => c.id === 'PC-3');
  const hostUnknownJudged = legacyPc3.ok === false && !legacyPc3.skipped;
  // 核数不同也算不符：同一型号换核数（关核/超线程关掉）绝对性能已不可比。
  const coresDiffer = describeHostMismatch({ cpu: 'i5-12600KF', cores: 16 }, { cpu: 'i5-12600KF', cores: 8 });
  const coresMismatchCaught = typeof coresDiffer === 'string' && coresDiffer.includes('非参考机');
  // 录制侧必须与判定侧用同一套提问方式：`--record` 不传 --cpu 时，
  // 指纹也得是这台机器的真型号，而不是 'unknown'。
  const probedHost = hostFingerprint({});
  const recordCpuProbed =
    probedHost.cpu !== 'unknown' && probedHost.cpu === String(os.cpus()[0]?.model ?? '').trim();
  const recordCoresProbed = probedHost.cores === os.cpus().length;
  const blankCpuIgnored = hostFingerprint({ cpu: '   ' }).cpu === probedHost.cpu;
  const blankCoresIgnored = hostFingerprint({ cores: 0 }).cores === probedHost.cores;
  const overrideRespected =
    hostFingerprint({ cpu: '9900K', cores: 3 }).cpu === '9900K' &&
    hostFingerprint({ cpu: '9900K', cores: 3 }).cores === 3;
  // 拿不到型号的机器：指纹是 unknown，而 --record 的准入必须拒绝它。
  const noCpuHost = hostFingerprint({}, []);
  const noCpuBoundary =
    noCpuHost.cpu === 'unknown' && noCpuHost.cores === 0 && recordNeedsCpu(noCpuHost) === true;
  const cpuBoundaryPassed = recordNeedsCpu({ cpu: 'i5-12600KF' }) === false;
  // S135：PC-3 把「没测到」也算进「N 项超常」，两类问题处置方向被合成一句。
  // 真实触发（删 5 份 wasm 的 matmul 行）：`1 项超常： wasm/matmul … 缺测`——
  // 冒号两边互相否定，而读者会先去查内核性能，性能数据根本不存在。
  const pc3GoneText = wasmText.replace('matmul 128x784 @ 784x128: 8.00 ms/iter\n', '')
    .replace('matmul 128x784 @ 784x128: 8.00 ms/iter', '');
  const pc3Gone = evaluate({ wasmText: pc3GoneText, nativeText, memText: mem, baseline });
  const pc3GoneDetail = (pc3Gone.checks.find((c) => c.id === 'PC-3') ?? {}).detail ?? '';
  const pc3MissingNotOver = !pc3Gone.ok
    && /1 项本轮没测到/.test(pc3GoneDetail)
    && /无数据可判/.test(pc3GoneDetail)
    && !/项超常/.test(pc3GoneDetail)
    && !/缺测/.test(pc3GoneDetail);
  // 反向：真的超预算时不许说「没测到」，且要保留「超过回归预算」的定性。
  const pc3SlowDetail = (slowRun.checks.find((c) => c.id === 'PC-3') ?? {}).detail ?? '';
  const pc3OverWording = !slowRun.ok
    && /1 项超过回归预算/.test(pc3SlowDetail)
    && !/没测到/.test(pc3SlowDetail);
  // 括号里说的必须是「超了谁」。没有漂移时它原本印的就是同一个 rel，于是
  // `1.50x（1.50x）` 两个数一模一样，读者会以为括号里是另一个量（S136）。
  const pc3NoEcho = !slowRun.ok && !/(\d+\.\d\d)x（\1x/.test(pc3SlowDetail);
  // 两类同时出现：必须分成两条说，且超预算在前（先可判的，再不可判的）。
  const pc3Both = evaluate({
    wasmText: pc3GoneText,
    nativeText: nativeText.replace('matmul 128x784 @ 784x128: 6.00 ms/iter', 'matmul 128x784 @ 784x128: 12.00 ms/iter'),
    memText: mem,
    baseline,
  });
  const pc3BothDetail = (pc3Both.checks.find((c) => c.id === 'PC-3') ?? {}).detail ?? '';
  const pc3BothSplit = /1 项超过回归预算/.test(pc3BothDetail)
    && /1 项本轮没测到/.test(pc3BothDetail)
    && pc3BothDetail.indexOf('超过回归预算') < pc3BothDetail.indexOf('没测到');

  const passAll = pass && domainStable && missingCaught && lowResCaught
    && recordNoteReported && recordNoteQuietWhenSame && recordNoteFirstTime
    && recordNoteRemoval && recordItemsThreshold
    && carryOverKept && autoFlagRecalcs && belowFloorKept && missingItemKept
    && diffRecordsRemoval && autoDiffWired && carryDiff && firstTimeFlags && diffQuietWhenSame
    && noteMatchesDiff
    && hostMismatchNotJudged && hostMatchJudged && hostUnknownJudged && coresMismatchCaught
    && reasonsDistinguishable && unspecifiedSurfaced && reasonWhitelistHonest
    && notJudgedCarriesDetail
    && recordCpuProbed && recordCoresProbed && blankCpuIgnored && blankCoresIgnored
    && overrideRespected && noCpuBoundary && cpuBoundaryPassed
    && driftNotJudged && driftOutlierCaught && driftQuietOk && driftNeedsSamples && medianValueOk
    && driftNoiseRelaxed && driftNoiseStillCaught && backendSplitReported && backendBothHigh
    && driftCapPerBackend && driftCapUnreadable && driftCapOfOk && driftCapShapesOk
    && lowResNamed && lowResCapNamed
    && unlistedFastSplit && unlistedWideNamed
    && requiredExactNotSubstring && pc5Symmetry && pc5CleanOk
    && pc3MissingNotOver && pc3OverWording && pc3NoEcho && pc3BothSplit;

  // S142：基线里多出一个本门不判的后端键时，没有任何一条判据会读到它，`ok` 自然也不会红——
  // 报告读起来像「三个后端都核过了」，实际只核了两个。三处存放后端键的位置各测一次，
  // 另测 `default` 不被误判成后端（它是门槛对象的兜底档，S138）。
  const pc0Of = (run) => run.checks.find((c) => c.id === 'PC-0');
  const pc0CleanOk = pc0Of(okRun)?.ok === true
    && /wasm \/ native/.test(pc0Of(okRun)?.detail ?? '');
  const refUnknown = evaluate({
    wasmText, nativeText, memText: mem,
    baseline: { ...baseline, reference: { ...baseline.reference, cuda: { 'matmul 128x784 @ 784x128': 0.9 } } },
  });
  const noiseUnknown = evaluate({
    wasmText, nativeText, memText: mem,
    baseline: { ...baseline, noise: { ...(baseline.noise ?? {}), cuda: {} } },
  });
  const capUnknown = evaluate({
    wasmText, nativeText, memText: mem,
    baseline: { ...baseline, reference_drift_max_ratio: { wasm: 1.15, native: 1.15, cuda: 1.9 } },
  });
  const capDefaultOk = evaluate({
    wasmText, nativeText, memText: mem,
    baseline: { ...baseline, reference_drift_max_ratio: { wasm: 1.15, native: 1.15, default: 1.2 } },
  });
  const backendKeysAudited = pc0CleanOk
    && !refUnknown.ok && (pc0Of(refUnknown)?.detail ?? '').includes('reference.cuda')
    && !noiseUnknown.ok && (pc0Of(noiseUnknown)?.detail ?? '').includes('noise.cuda')
    && !capUnknown.ok && (pc0Of(capUnknown)?.detail ?? '').includes('reference_drift_max_ratio.cuda')
    && capDefaultOk.ok && pc0Of(capDefaultOk)?.ok === true;

  // S101：命令行是调用方与门禁之间的契约。三条探针都不读任何文件，因此可以在
  // CI 的 quality 作业里跑——那时 bench 输出与基线一份都还没生成。
  //
  // 护栏：子进程也会带 `--self-test`，若不打断，它会再 spawn 三个子进程，无限递归。
  // 用环境变量在子进程里直接跳过探针（只跑纯计算那部分）。
  let argvOk = true;
  let argvStatus = { unknown: null, recordWithValue: null, badSamples: null };
  if (!process.env.PERF_SELFTEST_CHILD) {
    const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
    const childEnv = { ...process.env, PERF_SELFTEST_CHILD: '1' };
    const cli = (args) =>
      spawnSync(process.execPath, [SELF, ...args], { encoding: 'utf8', env: childEnv });
    const text2 = (x) => `${x.stdout ?? ''}${x.stderr ?? ''}`;
    const unknown = cli(['--tgas', '--self-test']);
    const recordWithValue = cli(['--record=x', '--self-test']);
    const badSamples = cli(['--min-samples=abc', '--self-test']);
    const badEnum = cli(['--items=aut', '--self-test']);
    // `--record` 与 `--profile=ci` 同时出现必须早退（不读任何文件），否则 ci 档的
    // 测量会被写成 reference 判据。这条探针不需要产物，因此能在 quality 作业里跑。
    const recordInCi = cli(['--record', '--profile=ci']);
    // S144：`--record --self-test` 曾经 rc=0——`--record` 会重写基线文件，而自检不写盘。
    const mixedRecord = cli(['--record', '--self-test']);
    argvStatus = {
      unknown: unknown.status,
      recordWithValue: recordWithValue.status,
      badSamples: badSamples.status,
      badEnum: badEnum.status,
      recordInCi: recordInCi.status,
      mixedRecord: mixedRecord.status,
    };
    argvOk =
      unknown.status !== 0 &&
      /unknown argument --tgas/.test(text2(unknown)) &&
      recordWithValue.status !== 0 &&
      /--record 不接受取值/.test(text2(recordWithValue)) &&
      badSamples.status !== 0 &&
      /min-samples/.test(text2(badSamples)) &&
      badEnum.status !== 0 &&
      /--items 只接受 auto/.test(text2(badEnum)) &&
      recordInCi.status === 2 &&
      /record-not-in-ci/.test(text2(recordInCi)) &&
      mixedRecord.status !== 0 &&
      /--self-test 不接受 --record/.test(text2(mixedRecord));
  }

  const allOk = passAll && backendKeysAudited && argvOk;
  console.log(JSON.stringify({
    schema: 'perf-commit-selftest@1',
    mixingProbes: [['--record']],
    cleanPass: okRun.ok,
    quadraticCaught: !badRun.ok,
    regressionCaught: !slowRun.ok,
    memoryCaught: !memBad.ok,
    minOfNPasses: minPass.ok,
    allSlowCaught: !allSlow.ok,
    noiseWidenedPasses: noiseWidened.ok,
    noiseWidenedStillCaught: !noiseStillCaught.ok,
    noiseCapCaught: !noiseCapHit.ok,
    recordedNoiseRespected: recordedRespected.ok,
    ratioMedianPasses: ratioMedian.ok,
    ratioMedianStillCaught: !ratioMedianCaught.ok,
    sampleMismatchCaught: !sampleMismatch.ok,
    systemicReported: systemicNote.includes('整机比录基线时慢') && systemicNowNotJudged,
    backendKeysAudited,
    backendKeys: {
      clean: (pc0Of(okRun)?.detail ?? '').slice(0, 80),
      reference: (pc0Of(refUnknown)?.detail ?? '').slice(0, 100),
      capDefault: (pc0Of(capDefaultOk)?.detail ?? '').slice(0, 80),
    },
    // 每条新断言都要能看到落在哪儿，否则 false 时只能靠猜
    driftNotes: {
      all: (driftAll.checks.find((c) => c.id === 'PC-3')?.detail ?? '').slice(0, 80),
      outlier: (driftOutlier.checks.find((c) => c.id === 'PC-3')?.detail ?? '').slice(0, 80),
      few: (fewItems.checks.find((c) => c.id === 'PC-3')?.detail ?? '').slice(0, 80),
      systemic: systemicNote.slice(0, 80),
      noise: (driftNoiseRelaxPc3.detail ?? '').slice(0, 80),
      split: (splitPc3.detail ?? '').slice(0, 80),
      both: (bothPc3.detail ?? '').slice(0, 80),
      cap: (perBackendPc3.detail ?? '').slice(0, 80),
      capBad: (unreadablePc3.detail ?? '').slice(0, 120),
      lowRes: (oneLowResPc2.detail ?? '').slice(0, 80),
      lowResCap: (lowResNamedAtCap.detail ?? '').slice(0, 140),
      fastOut: (okPc2.detail ?? '').slice(0, 100),
      wideOut: (widePc2.detail ?? '').slice(0, 160),
      pc5Exact: (noSoftmaxPc5.detail ?? '').slice(0, 200),
      pc3Missing: pc3GoneDetail.slice(0, 140),
      pc3Both: pc3BothDetail.slice(0, 180),
    },
    domainItems: countOf(domainLow),
    domainStable,
    missingItemCaught: missingCaught,
    pc3MissingNotOver,
    pc3OverWording,
    pc3NoEcho,
    pc3BothSplit,
    lowResCapCaught: lowResCaught,
    recordNoteReported,
    recordNoteQuietWhenSame,
    recordNoteFirstTime,
    recordNoteRemoval,
    recordItemsThreshold,
    carryOverKept,
    autoFlagRecalcs,
    belowFloorKept,
    missingItemKept,
    diffRecordsRemoval,
    autoDiffWired,
    carryDiff,
    firstTimeFlags,
    diffQuietWhenSame,
    noteMatchesDiff,
    hostMismatchNotJudged,
    ciProfileNotJudged,
    reasonsDistinguishable,
    unspecifiedSurfaced,
    reasonWhitelistHonest,
    notJudgedCarriesDetail,
    hostMatchJudged,
    driftNotJudged,
    driftOutlierCaught,
    driftQuietOk,
    driftNeedsSamples,
    driftNoiseRelaxed,
    driftNoiseStillCaught,
    backendSplitReported,
    backendBothHigh,
    driftCapPerBackend,
    driftCapUnreadable,
    driftCapOfOk,
    driftCapShapesOk,
    lowResNamed,
    lowResCapNamed,
    unlistedFastSplit,
    unlistedWideNamed,
    requiredExactNotSubstring,
    pc5Symmetry,
    pc5CleanOk,
    medianValueOk,
    hostUnknownJudged,
    coresMismatchCaught,
    recordCpuProbed,
    recordCoresProbed,
    blankCpuIgnored,
    blankCoresIgnored,
    overrideRespected,
    noCpuBoundary,
    cpuBoundaryPassed,
    recordInCiRejected: argvStatus.recordInCi === 2,
    argv: argvStatus,
    argvOk,
    ok: allOk,
  }, null, 2));
  return allOk;
};

const BOOT = resolveOptions(process.argv.slice(2));
if (!BOOT.ok) rejectArgs('check_perf_commit', BOOT.detail);
if (BOOT.selfTest) {
  // S144：`--record --self-test` 曾经 rc=0。`--record` 是本门唯一会**重写基线文件**的动作
  // （docs/perf-baseline.json），而自检不写盘——使用者以为基线重录完了，磁盘上一个字节没动。
  rejectSelfTestMixing('check_perf_commit', BOOT.args, ['record']);
  process.exit(SELF_TEST() ? 0 : 1);
} else {
  await main(BOOT);
}
