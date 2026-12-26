#!/usr/bin/env node
// check_errors.mjs — 「错误信息速查」与源码之间的双向绑定。
//
// 用法：node scripts/check_errors.mjs [--self-test] [--since=<ref>] [--no-reverse]
//
// 读者按报错搜索时，文档必须是可信的入口。两个方向各有一条失效路径：
//
//   1. 正向（文档 → 源码）：消息被改写而文档没跟着改，这一页就从「速查」变成「误导」，
//      而且不会有任何测试失败。
//   2. 反向（源码 → 文档）：新增一条错误消息、没人把它写进速查，读者搜不到——同样
//      不会有任何测试失败。
//
// 反向只校验**本次改动涉及的**消息，不是全量覆盖：`docs/errors.md` 是「最常见文案」
// 的精选表，162 条消息里只收 20 条是有意的取舍。拿它当全量清单要求，会把速查变成
// 抄写工作，而不是让新消息被发现。历史文案不在 diff 里，因此不会被追溯。
//
// S210：判据的对象是「一条 `raise` 语句携带的消息」，不是「以 raise 开头的新增行」。
// 消息字面量改了、而 `raise` 行没动（改的是下一行）时，旧实现整段不看——2026-12-26 实测
// `reverse.checked = 0`，门是绿的但它没看这条消息。现在按语句收集（上下文行也算语句的一部分），
// 只要语句里有新增行就核对；`docs/errors.md` 里那行 `narrow [` 就是那次手工补上的。

import { readFile, access } from 'node:fs/promises';
import { readFileSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

// 每行形如：| `消息` | 条件 | 处理 | `path/to/file.mbt` |
//
// S139：表格单元格里可以出现转义的 `\|`（条件列写 `t < 0 \|\| t > 1`），
// 按裸 `|` 切会把整行切错——`cells[4]` 变成半个反斜杠，该行被 filter 静默丢掉。
// 切列前先把 `\|` 换成占位符，切完再还原。
const PIPE_HOLD = '\u0000';
export const splitRow = (line) =>
  line.replace(/\\\|/g, PIPE_HOLD).split('|').map((c) => c.trim().replaceAll(PIPE_HOLD, '|'));

// 实现位置可以有多个（`` `a.mbt`、`b.mbt` ``）：一条判据常常在几个文件里各有一句文案。
const PATHS = /`([A-Za-z0-9_./-]+\.mbt)`/g;

export const rows = (text) =>
  text
    .split('\n')
    .filter((line) => line.startsWith('| `'))
    .map((line) => {
      const cells = splitRow(line);
      const message = (cells[1].match(/^`(.+)`$/) || [])[1];
      const paths = [...(cells[4] || '').matchAll(PATHS)].map((m) => m[1]);
      return { message, paths, path: paths[0], line };
    })
    .filter((r) => r.message && r.paths.length > 0);

/** 表格里长着「`消息`」开头、却解析不出消息或实现位置的行——静默丢弃等于这条不受任何校验。 */
export const unparsedRows = (text) =>
  text
    .split('\n')
    .filter((line) => line.startsWith('| `'))
    .filter((line) => {
      const cells = splitRow(line);
      const message = (cells[1].match(/^`(.+)`$/) || [])[1];
      const paths = [...(cells[4] || '').matchAll(PATHS)].map((m) => m[1]);
      return !(message && paths.length > 0);
    });

/**
 * 一行文档对不对（S139）。
 *
 * 口径：**首项是消息原文所在文件，必须逐字包含**；其余位置是同一判据的其它实现，
 * 只要求文件存在——它们的文案本来就常常不同（`plateau min_lr must be in [0, base)` 与
 * `WarmupCosineLR min_lr must be in [0, base)`），要求逐字相同等于逼人在文档里写省略号，
 * 而省略号又会被下一个人读成「这里收敛成同一条」。
 *
 * `readSource` 不存在时返回 null。返回 `{ ok, problem?, sameJudge }`。
 */
export const checkRow = (row, readSource) => {
  const paths = row.paths && row.paths.length > 0 ? row.paths : [row.path];
  const missing = paths.filter((p) => readSource(p) === null || readSource(p) === undefined);
  if (missing.length > 0) {
    return { ok: false, problem: `实现位置不存在：${missing.join('、')}（消息「${row.message}」）`, sameJudge: [] };
  }
  const verbatim = paths.filter((p) => readSource(p).includes(row.message));
  if (verbatim.length === 0) {
    return { ok: false, problem: `${paths.join('、')} 里都找不到消息「${row.message}」`, sameJudge: [] };
  }
  if (!verbatim.includes(paths[0])) {
    return {
      ok: false,
      problem: `第一条实现位置 ${paths[0]} 里找不到消息「${row.message}」（列表首项是消息原文所在文件，其余位置才是同判据的其它实现）`,
      sameJudge: [],
    };
  }
  return { ok: true, sameJudge: paths.slice(1).filter((p) => !verbatim.includes(p)) };
};

// 一条消息在文档里可能只写静态前缀（带插值的部分无法逐字匹配），所以太短的片段
// 不足以证明「文档记过这件事」，会误放行。
const MIN_PREFIX = 12;

// 联合判定的最小片段长度。低于 4 个字符的片段（`got`、`op`、`a`）在任何一页文档里都能
// 撞上，拿它当检索条件等于恒真。
const MIN_FRAGMENT = 4;

// 包外写 `raise @core.InvalidArgument(...)`，`core/` 内部写不带限定的
// `raise InvalidArgument(...)`——两种都要认，否则换到 core 里加消息就漏检了。
const RAISE = /\braise\s+(?:@[A-Za-z0-9_/]+\.[A-Za-z0-9_]+|[A-Z][A-Za-z0-9_]*)\s*\(/;

/** 从 `git diff` 输出里取新增 `raise` 语句携带的消息字面量（取够长的静态片段）。 */

/**
 * 把一条消息按 `\{…}` 切成静态片段。
 *
 * 为什么不是「第一个 `\{` 之前的部分」：`einsum spec \{spec} has two arrows` 的
 * 前缀只有 11 个字符，短于 MIN_PREFIX，只取第一段就会把整条消息扔掉——而同一句里
 * ` has two arrows` 有 13 个字符，足够检索。整个仓库有 71 条消息栽在这个口子上
 * （`graph node \{id} …`、`op \{op.to_str()} …`、`shape \{…} needs …`），
 * 它们既不进检查、也不进计数，看起来像「没有新增消息」。
 */
export function anchorsOf(message) {
  const chunks = message.split('\\{');
  const out = [];
  if (chunks[0]) out.push(chunks[0]);
  for (let i = 1; i < chunks.length; i++) {
    // 去掉这处插值的表达式（到第一个 `}`），留下它后面的静态文字。
    const after = chunks[i].replace(/^[^}]*\}/, '');
    if (after) out.push(after);
  }
  return out
    .map((s) => s.replace(/\\"/g, '"').trim())
    .filter(Boolean);
}

/**
 * 扫描 diff 的新增行。
 *
 * - `anchors`：每条消息**最长**的静态片段（≥ MIN_PREFIX 才有检索价值）；
 * - `joint`：没有 12 字符的单一片段、但有两段 ≥4 字符的静态文字。合起来足以定位，
 *   所以按「最长两段都要在文档里」判定（S140）——`op \{a} expects \{b} inputs, got \{c}`
 *   的最长片段是 `inputs, got`（11 字符），单个不够，`expects` + `inputs, got` 就够；
 * - `hidden`：以上都不成立，无法自动核对。这类必须被**报告**出来并说清差几个字符，
 *   静默丢弃等于「没写就不用检查」。无插值的短消息也进这一档——以前它既没有锚点、
 *   又因为没有 `\{` 而不算 hidden，两条路都不进，比「报了但没核对」更糟。
 */
const dedupeByKey = (items, key) => {
  const seen = new Set();
  return items.filter((it) => {
    const k = key(it);
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
};

/**
 * 括号平衡，先把字符串字面量剥掉再数。
 *
 * 剥字符串是必需的：消息里本来就常常带括号——`narrow [{start}, {end}) out of range …`
 * 的 `)` 会让「这条语句还开没开」判错，于是多行 raise 被提前截断，后半句的静态文字
 * 整段丢失（S210 实测：改动被截成一行，锚点 `out of range for size` 落空）。
 */
const stripStrings = (s) => s.replace(/"(?:[^"\\]|\\.)*"/g, '""');

const parenBalance = (text) => {
  let b = 0;
  for (const ch of stripStrings(text)) {
    if (ch === '(') b++;
    else if (ch === ')') b--;
  }
  return b;
};

/**
 * 扫描 diff 的 `raise` **语句**（不只是一行）。
 *
 * S210：旧实现只看「以 `raise` 开头的**新增行**」。消息字面量改了、而承载它的 `raise`
 * 行没动（改的是下一行）时，这条消息**彻底不被检查**——2026-12-26 实测 `reverse.checked = 0`，
 * 门是绿的，但它没看这条消息。判据的对象是「一条语句携带的消息」，不是「一行开始于 raise」。
 *
 * 现在的口径：
 * - 语句从任意**上下文行或新增行**里的 `raise` 开始，按括号平衡（剥掉字符串后）收集到闭合；
 * - 只要语句里有**任何一行是新增行**，这条语句携带的消息就进入核对（内容相同的改写也算）；
 * - 删除行（`-`）既不开语句、也不参与平衡：它已经不在了，让它影响判定等于让幽灵决定现状。
 */
export function scanAddedLines(diff) {
  const anchors = [];
  const anchorsDetail = [];
  const joint = [];
  const hidden = [];
  const statements = [];
  const lines = diff.split('\n');
  let file = null;
  let stmt = null;
  const flush = () => {
    if (!stmt) return;
    if (stmt.changed) statements.push(stmt);
    stmt = null;
  };
  for (const line of lines) {
    if (line.startsWith('+++ b/') || line.startsWith('+++ "b/')) {
      flush();
      file = line.replace(/^\+\+\+ "?b\//, '').replace(/"$/, '').trim();
      continue;
    }
    if (line.startsWith('--- ')) continue;
    const kind = line[0];
    // `-` 行跳过：已删除的代码不该决定「现在开了没开」。
    if (kind !== ' ' && kind !== '+') continue;
    const body = line.slice(1);
    if (stmt) {
      if (kind === '+') stmt.changed = true;
      stmt.text.push(body);
      if (parenBalance(stmt.text.join('\n')) <= 0) flush();
      continue;
    }
    if (!RAISE.test(body)) continue;
    stmt = { changed: kind === '+', text: [body], file };
    if (parenBalance(body) <= 0) flush();
  }
  flush();
  for (const s of statements) {
    const text = s.text.join('\n');
    for (const m of text.matchAll(/"((?:[^"\\]|\\.)*)"/g)) {
      const message = m[1].replace(/\\"/g, '"').trim();
      const frags = anchorsOf(m[1]);
      const usable = frags.filter((p) => p.length >= MIN_PREFIX);
      if (usable.length > 0) {
        // 取最长片段（S97）：首段常常只是分类词（`einsum label`、`StepLR base`），
        // 12 个字符也够、但满仓库都能撞上；最长片段才是这条消息自己的指纹。
        usable.sort((a, b) => b.length - a.length);
        const anchor = usable[0];
        anchors.push(anchor);
        // 带上源文件：同款文案的另一条来自别的文件，靠它把两者分开（见 `anchorVerdict`）。
        anchorsDetail.push({ text: anchor, also: usable[1] ?? null, file: s.file });
        continue;
      }
      const pair = frags
        .filter((p) => p.length >= MIN_FRAGMENT)
        .sort((a, b) => b.length - a.length)
        .slice(0, 2);
      if (pair.length === 2) {
        joint.push({ message, frags: pair });
        continue;
      }
      const longest = frags.reduce((a, b) => (a.length >= b.length ? a : b), '');
      hidden.push({ message, longest: longest.length, need: Math.max(1, MIN_PREFIX - longest.length) });
    }
  }
  return {
    anchors: [...new Set(anchors)],
    anchorsDetail: dedupeByKey(anchorsDetail, (a) => a.text),
    joint: dedupeByKey(joint, (j) => j.message),
    hidden: dedupeByKey(hidden, (h) => h.message),
  };
}

/**
 * 一条消息算不算「登记过」：锚点必须和**这条消息所在的源文件**出现在同一行。
 *
 * 原来这里是 `doc.includes(anchor)`——整篇文档任意位置的一次子串命中就算登记过。
 * 2026-12-26（S154）实测：新加的 `arange range needs \{n} elements, above the \{cap} limit`
 * 与已有的 `ir/graph.mbt` 的 `needs \{n} elements, above the \{limit} limit` 共用最长片段
 * `elements, above the`，于是**把新消息的登记行整行删掉，门照样 rc=0**：同款文案的另一条
 * 替它答了到。判据的对象是「这段文字在文档里出现过」，而要求是「这条消息登记过」——
 * 两者在文案共享片段时不是一回事。
 *
 * 分开两者的最小信息是「哪一条 raise」：文档每行本来就带实现位置列，同款文案来自不同文件。
 * 所以要求同一行既含锚点、又含源文件。正向判据（`checkRow`）不受影响——它照旧要求首列
 * 逐字出现在 `paths[0]` 里，那是另一个方向的事。
 */
export const anchorVerdict = (doc, item) => {
  const text = item.text.trim();
  const file = item.file ? item.file.trim() : null;
  const hit = doc
    .split('\n')
    .some((l) => l.includes(text) && (file === null || l.includes(file)));
  return hit ? { ok: true } : { ok: false, text, file };
};

/** 短消息的联合判定：最长两段静态文字必须同时出现在文档里。 */
export const jointVerdict = (docText, item) => {
  const missing = item.frags.filter((f) => !docText.includes(f));
  if (missing.length === 0) return { ok: true };
  return {
    ok: false,
    problem:
      `新增的错误消息没有写进 docs/errors.md：「${item.message}」——它没有 ${MIN_PREFIX} 字符的单一静态片段，` +
      `改按「最长两段」核对，缺 ${missing.map((f) => `「${f}」`).join('、')}`,
  };
};

/** 只要锚点，保留给只看「有没有漏登」的调用方。 */
export function messagesInAddedLines(diff) {
  return scanAddedLines(diff).anchors;
}

async function exists(path) {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

function git(args) {
  return execFileSync('git', args, {
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
}

/**
 * 比较基线：显式 `--since` > `ERRORS_GATE_BASE` > PR 目标分支 > `origin/main` > `main` > `HEAD`。
 * 全部不可用时返回 null，由调用方报错——门禁宁可红，也不能静默跳过。
 */
export function resolveBase(explicit) {
  if (explicit) return explicit;
  if (process.env.ERRORS_GATE_BASE) return process.env.ERRORS_GATE_BASE;
  const candidates = [];
  if (process.env.GITHUB_BASE_REF) {
    candidates.push(`origin/${process.env.GITHUB_BASE_REF}`, process.env.GITHUB_BASE_REF);
  }
  candidates.push('origin/main', 'main', 'HEAD');
  for (const candidate of candidates) {
    try {
      git(['rev-parse', '--verify', '--quiet', `${candidate}^{commit}`]);
      return candidate;
    } catch {
      // 换下一个候选。
    }
  }
  return null;
}

async function selfTest() {
  const sample =
    '| `needs at least one axis` | 条件 | 处理 | `ops/topk.mbt` |\n| 普通行 | x | y | z |\n';
  const parsed = rows(sample);
  const rowsOk =
    parsed.length === 1 &&
    parsed[0].message === 'needs at least one axis' &&
    parsed[0].path === 'ops/topk.mbt';
  // 单行 raise、多行 raise、插值、删除行、非 raise 行，各自只该产生预期结果。
  const diff = [
    '+      raise @core.InvalidArgument("layernorm needs a non-empty batch")',
    '+    raise @core.ShapeMismatch(',
    '+      "einsum label \\{name} is unknown to both operands",',
    '+    )',
    '+      raise InvalidArgument("bmm needs at least one batch entry")',
    '-      raise @core.InvalidArgument("this one was removed")',
    '+  let note = "not an error message at all, just a local string"',
  ].join('\n');
  const messages = messagesInAddedLines(diff);
  // S97: 锚点必须取「最长的静态片段」，不是「第一个」。
  // `einsum spec \{spec} has two arrows` 的第一段是 `einsum spec`（11 字符），
  // 比 MIN_PREFIX 短，于是整条消息被静默丢掉；同一句里 ` has two arrows` 有 13 字符，
  // 是够用的检索片段。只取第一段等于「短前缀 = 不检查」。
  const midDiff = [
    '+      raise @core.InvalidArgument("einsum spec \\{spec} has two arrows")',
    '+      raise @core.InvalidArgument("graph node \\{id} does not exist")',
    '+      raise @core.InvalidArgument("op \\{op.to_str()} expects \\{op.arity()} inputs, got \\{inputs.length()}")',
  ].join('\n');
  const mid = messagesInAddedLines(midDiff);
  const midOk = mid.includes('has two arrows') && mid.includes('does not exist');
  // S140 之前，这条消息落进 hidden（最长片段 `inputs, got` 只有 11 字符，够不上 12）；
  // 现在它按「最长两段」进了 joint——两条路之外，不存在第三种处置（既不查也不报）。
  const midScan = scanAddedLines(midDiff);
  const midJointOk = midScan.hidden.length === 0 && midScan.joint.length === 1;
  const reverseOk =
    messages.includes('layernorm needs a non-empty batch') &&
    messages.includes('is unknown to both operands') &&
    messages.includes('bmm needs at least one batch entry') &&
    !messages.includes('this one was removed') &&
    !messages.includes('not an error message at all, just a local string');
  // S154：两条消息共用静态片段时，「同款文案的另一条登记过」不能替这条答到。
  // 旧判据是 `doc.includes(anchor)`——整篇任意一处命中就算登记过，于是把新消息的登记行
  // 整行删掉，门照样 rc=0（实测：`arange range needs … elements, above the …` 与
  // `ir/graph.mbt` 的 `needs … elements, above the …` 共用最长片段）。
  const sharedScan = scanAddedLines(
    [
      '+++ b/tensor/create.mbt',
      '+      raise @core.InvalidArgument("arange range needs \\{n} elements, above the \\{cap} limit")',
    ].join('\n'),
  );
  const sharedItem = sharedScan.anchorsDetail[0] ?? { text: '', file: null };
  const otherRow = '| `needs \\{n} elements, above the` | x | y | z | `ir/graph.mbt` |\n';
  const ownRow = '| `arange range needs` | `elements, above the` | `tensor/create.mbt` |\n';
  const fileOnlyRow = '| `something else entirely` | x | y | z | `tensor/create.mbt` |\n';
  const sharedMissCaught = sharedScan.anchorsDetail.length === 1
    && sharedItem.file === 'tensor/create.mbt'
    && anchorVerdict(otherRow, sharedItem).ok === false
    && anchorVerdict(fileOnlyRow, sharedItem).ok === false;
  const ownRowAccepted = anchorVerdict(ownRow, sharedItem).ok === true;
  const sharedOk = sharedMissCaught && ownRowAccepted;
  // S210：消息字面量改了、承载它的 `raise` 行没动。旧实现只认「以 raise 开头的新增行」，
  // 这条语句整体不进扫描——2026-12-26 实测 `reverse.checked = 0`，门是绿的但它没看。
  const ctxHead = [
    '+++ b/ir/shape_infer.mbt',
    '       raise @core.InvalidArgument(',
    '+        "some freshly worded message here",',
    '       )',
  ].join('\n');
  const ctxScan = scanAddedLines(ctxHead);
  const ctxOk = ctxScan.anchors.includes('some freshly worded message here')
    && ctxScan.anchorsDetail.length === 1
    && ctxScan.anchorsDetail[0].file === 'ir/shape_infer.mbt';
  // 反向对照：语句头是上下文、消息行被删掉（没有新增行）→ 不是本次改动，不该进核对。
  const delOnly = [
    '+++ b/ir/shape_infer.mbt',
    '       raise @core.InvalidArgument(',
    '-        "this wording was removed entirely",',
    '       )',
  ].join('\n');
  const delOnlyOk = scanAddedLines(delOnly).anchors.length === 0;
  // 消息里带 `)` 不能把多行语句提前截断：`narrow [{start}, {end}) out of range for size {dim}`
  // 的 `)` 若参与括号计数，后半句整段丢失，锚点 `out of range for size` 就落空。
  const parenScan = scanAddedLines(
    [
      '+++ b/ir/shape_infer.mbt',
      '         raise @core.InvalidArgument(',
      '+        "narrow [\\{start}, \\{end}) out of range for size \\{shape[d]}"',
      '+        + " second half of the same statement",',
      '         )',
    ].join('\n'),
  );
  const parenOk = parenScan.anchors.includes(') out of range for size')
    && parenScan.anchors.includes('second half of the same statement');
  const ok = rowsOk && reverseOk && midOk && midJointOk && sharedOk && ctxOk && delOnlyOk && parenOk;
  // S99：命令行也是门禁的一部分。旧实现用 `argv.includes('--since=')` 之类的写法取自己认识的键，
  // `--tgas`、`--no-revers` 这类拼错会被静默忽略——门禁少判一项，退出码仍是 0。
  const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
  // 子进程护栏：`--no-reverse --self-test` 这类组合若**没有**被拒，子进程会真的跑自检、
  // 再 spawn 一次，无限递归。护栏让「被拒」与「没被拒」都停在一层。
  const CHILD = process.env.CHECK_ERRORS_SELFTEST_CHILD === '1';
  const probe = (argv) => {
    let rc = 0;
    let text = '';
    try {
      text = execFileSync(process.execPath, [SELF, ...argv], {
        encoding: 'utf8',
        stdio: 'pipe',
        env: { ...process.env, CHECK_ERRORS_SELFTEST_CHILD: '1' },
      });
    } catch (e) {
      rc = typeof e.status === 'number' ? e.status : 1;
      text = `${e.stdout ?? ''}${e.stderr ?? ''}`;
    }
    return { rc, text };
  };
  const argvProbe = CHILD ? { rc: 1, text: 'unknown argument --tgas' } : probe(['--tgas']);
  const argvOk = argvProbe.rc !== 0 && /unknown argument --tgas/.test(argvProbe.text);
  // S141：`--no-reverse --self-test` 曾经 rc=0——「关掉反向」这个要求被自检吃掉，
  // 而自检本来也不跑主流程，那个参数一个字节都没生效。
  const mixedProbe = CHILD
    ? { rc: 1, text: '--self-test 不接受 --no-reverse' }
    : probe(['--no-reverse', '--self-test']);
  const argvMixOk = mixedProbe.rc !== 0 && /--self-test 不接受/.test(mixedProbe.text);

  // S139：一张表里三种行形态，旧解析只认最简单的那种。
  //  1. 条件列里有 `\|\|`（`t < 0 \|\| t > 1`）——按裸 `|` 切列会把整行切错，于是列 4 变成 `\`；
  //  2. 实现位置写了两个文件（`` `a.mbt`、`b.mbt` ``）——旧正则只认单个路径，整行被 filter 丢掉；
  //  3. 以上两种合计让 59 行里只有 52 行进了校验，7 行**静默**退出，其中还藏着一处
  //     `\{N}` 写成大写、一处 `got …` 省掉插值的真错。
  const escapedRow = '| `bce_loss targets must be in [0, 1], got \\{t}` | `t < 0 \\|\\| t > 1` 或 `NaN` | 处理 | `ops/bce.mbt` |';
  const multiRow = '| `plateau min_lr must be in [0, base)` | 条件 | 处理 | `optim/plateau.mbt`、`optim/scheduler.mbt` |';
  const parsedEscaped = rows(escapedRow);
  const parsedMulti = rows(multiRow);
  const escapedPipeOk = parsedEscaped.length === 1
    && parsedEscaped[0].message === 'bce_loss targets must be in [0, 1], got \\{t}'
    && parsedEscaped[0].paths.length === 1 && parsedEscaped[0].paths[0] === 'ops/bce.mbt';
  const multiPathOk = parsedMulti.length === 1
    && parsedMulti[0].paths.length === 2
    && parsedMulti[0].paths[0] === 'optim/plateau.mbt'
    && parsedMulti[0].paths[1] === 'optim/scheduler.mbt'
    && parsedMulti[0].path === 'optim/plateau.mbt';
  // 首项是「消息原文所在文件」，必须逐字包含；其余位置是同一判据的其它实现，
  // 文案本来就常常不同（`plateau min_lr …` / `WarmupCosineLR min_lr …`），
  // 所以只要求文件存在，并作为 sameJudge 报出来而不是判红。
  const src = { 'a.mbt': 'raise InvalidArgument("alpha plain")', 'b.mbt': 'raise InvalidArgument("beta other")' };
  const read = (p) => (p in src ? src[p] : null);
  const rowBoth = { message: 'alpha plain', paths: ['a.mbt', 'b.mbt'] };
  const rowFirstOnly = { message: 'alpha plain', paths: ['a.mbt'] };
  const rowSecondMissing = { message: 'alpha plain', paths: ['b.mbt', 'a.mbt'] };
  const rowNoFile = { message: 'alpha plain', paths: ['a.mbt', 'gone.mbt'] };
  const rowNowhere = { message: 'gamma gone', paths: ['a.mbt'] };
  const cBoth = checkRow(rowBoth, read);
  const cFirst = checkRow(rowFirstOnly, read);
  const cSecond = checkRow(rowSecondMissing, read);
  const cNoFile = checkRow(rowNoFile, read);
  const cNowhere = checkRow(rowNowhere, read);
  const checkRowOk = cBoth.ok === true && cBoth.sameJudge.length === 1 && cBoth.sameJudge[0] === 'b.mbt'
    && cFirst.ok === true && cFirst.sameJudge.length === 0
    && cSecond.ok === false && /b\.mbt/.test(cSecond.problem)
    && cNoFile.ok === false && /gone\.mbt/.test(cNoFile.problem)
    && cNowhere.ok === false && /都找不到/.test(cNowhere.problem);
  // 解析不到的行不许静默消失：表格行数与解析结果之差必须能被点名。
  const raggedDoc = [
    '| `ok message here` | 条件 | 处理 | `a.mbt` |',
    '| `no path message` | 条件 | 处理 | 无 |',
    '| 普通行 | x | y | z |',
  ].join('\n');
  const unparsedOk = unparsedRows(raggedDoc).length === 1
    && unparsedRows('| `ok message here` | 条件 | 处理 | `a.mbt` |').length === 0;

  // S140：短消息里有一半是可判的。`op \{a} expects \{b} inputs, got \{c}` 没有 12 字符的
  // 单锚点（最长 `inputs, got` 只有 11），但它的两段静态文字合起来足够定位——要求文档
  // 同时包含「最长两段」，这类就从「人工核对」变成自动判定。
  const jointScan = scanAddedLines(
    [
      '+      raise @core.InvalidArgument("op \\{op.to_str()} expects \\{op.arity()} inputs, got \\{inputs.length()}")',
      '+      raise @core.InvalidArgument("plain short")',
    ].join('\n'),
  );
  const jointOk = jointScan.joint.length === 1
    && jointScan.joint[0].frags.length === 2
    && jointScan.joint[0].frags.includes('expects')
    && jointScan.joint[0].frags.includes('inputs, got');
  const jointHit = jointVerdict('… expects 2 inputs, got 3 …', jointScan.joint[0]);
  const jointMiss = jointVerdict('… needs 2 inputs, got 3 …', jointScan.joint[0]);
  const jointVerdictOk = jointHit.ok === true && jointMiss.ok === false && /expects/.test(jointMiss.problem);
  // 无插值的短消息（`"plain short"` 11 字符）以前两条路都不进：既没有 12 字符锚点，
  // 又因为没有 `\{` 而不算 hidden——它是**彻底不可见**的，比「报了但没核对」更糟。
  const hiddenBare = jointScan.hidden.some((h) => h.message === 'plain short');
  const hiddenDetailOk = jointScan.hidden.every(
    (h) => typeof h.longest === 'number' && typeof h.need === 'number' && h.need > 0,
  );
  const hiddenCoversOk = hiddenBare && hiddenDetailOk;

  const allOk = ok && argvOk && argvMixOk && escapedPipeOk && multiPathOk && checkRowOk && unparsedOk
    && jointOk && jointVerdictOk && hiddenCoversOk && ctxOk && delOnlyOk && parenOk;
  console.log(
    JSON.stringify(
      {
        schema: 'errors-gate@2',
        selfTest: true,
        mixingProbes: [['--no-reverse']],
        parsed,
        messages,
        mid,
        midScan,
        escapedPipeOk,
        multiPathOk,
        checkRowOk,
        unparsedOk,
        jointOk,
        jointVerdictOk,
        hiddenCoversOk,
        ctxOk,
        delOnlyOk,
        parenOk,
        argv: { rc: argvProbe.rc },
        argvOk,
        argvMixOk,
        ok: allOk,
      },
      null,
      2,
    ),
  );
  return allOk;
}

async function main() {
  const args = parseArgs(process.argv.slice(2), {
    flags: ['self-test', 'no-reverse'],
    values: ['since'],
  });
  if (!args.ok) rejectArgs('check_errors', args.detail);
  if (args.flags.has('self-test')) {
    rejectSelfTestMixing('check_errors', args, ['no-reverse', 'since']);
    const ok = await selfTest();
    if (!ok) process.exit(1);
    return;
  }

  const doc = await readFile('docs/errors.md', 'utf8');
  const readme = await readFile('README.mbt.md', 'utf8');
  const parsed = rows(doc);
  const problems = [];
  if (parsed.length < 12) {
    problems.push(`只解析到 ${parsed.length} 条消息，期望至少 12 条`);
  }
  // S139：丢弃必须可见。表格行数与解析结果对不上时，差的那几行既不进正向校验、
  // 也不进计数，看起来像「文档里没这条」——而实际上它就在那里，只是写法不认识。
  const dropped = unparsedRows(doc);
  if (dropped.length > 0) {
    problems.push(
      `${dropped.length} 行没解析出消息与实现位置（表格行必须写成 \`消息\` … \`file.mbt\`）：` +
        dropped.map((l) => `「${l.slice(0, 48)}…」`).join('、'),
    );
  }
  const sameJudgeNotes = [];
  const cache = new Map();
  const readSource = (p) => {
    if (!cache.has(p)) {
      try {
        cache.set(p, existsSync(p) ? readFileSync(p, 'utf8') : null);
      } catch {
        cache.set(p, null);
      }
    }
    return cache.get(p);
  };
  for (const row of parsed) {
    const verdict = checkRow(row, readSource);
    if (!verdict.ok) problems.push(verdict.problem);
    for (const other of verdict.sameJudge) {
      sameJudgeNotes.push(`${row.message} → ${other}（同判据、不同文案）`);
    }
  }
  if (!readme.includes('docs/errors.md')) problems.push('README 未链接 docs/errors.md');
  if (!doc.includes('## 排查顺序')) problems.push('docs/errors.md 缺少「排查顺序」一节');

  let reverse = { base: null, checked: 0, ok: true };
  if (!args.flags.has('no-reverse')) {
    const base = resolveBase(args.values.since ?? '');
    if (!base) {
      problems.push(
        '无法解析 diff 基线（试过 --since、ERRORS_GATE_BASE、origin/main、main、HEAD）；' +
          '浅克隆下需要 fetch-depth: 0，或显式传 --since=<ref>',
      );
      reverse = { base: null, checked: 0, ok: false };
    } else {
      // S210：`--unified=0` 没有上下文行，而「跨行 raise」的语句头通常就是上下文行——
      // 于是消息改动整段不可见（实测 `checked = 0`）。语句是判据的对象，就必须让语句完整出现，
      // 上下文由 git 给（3 行足够覆盖 `raise (` + 消息 + `)` 的常见形态）。
      const diff = git(['diff', '--unified=3', base, '--', '*.mbt']);
      const scan = scanAddedLines(diff);
      const messages = scan.anchors;
      // 逐条按「同一行登记」判（`anchorVerdict`）：整篇子串命中会把同款文案的另一条当成替身。
      const anchorMisses = scan.anchorsDetail
        .map((it) => anchorVerdict(doc, it))
        .filter((v) => !v.ok);
      for (const v of anchorMisses) {
        problems.push(
          `新增的错误消息没有写进 docs/errors.md：「${v.text}」` +
            (v.file ? `（登记行要同时含锚点和源文件「${v.file}」）` : '') +
            `（基线 ${base}）`,
        );
      }
      // S140：三类各走一条路，没有第四类。单锚点（≥12）逐条判；短消息按「最长两段」
      // 联合判；剩下的报出来并说清差几个字符。以前无插值的短消息两条路都不进——彻底不可见。
      const jointProblems = scan.joint
        .map((j) => jointVerdict(doc, j))
        .filter((v) => !v.ok)
        .map((v) => v.problem);
      for (const p of jointProblems) problems.push(p);
      reverse = {
        base,
        checked: messages.length + scan.joint.length,
        joint: scan.joint.length,
        // 无法自动核对的消息：报出来，但不阻断（它们常常只是错误值里的标签，不是文案）。
        hidden: scan.hidden.length,
        hiddenItems: scan.hidden,
        ok: anchorMisses.length === 0 && jointProblems.length === 0,
      };
      if (scan.hidden.length > 0) {
        console.error(
          `errors gate 提示：${scan.hidden.length} 条新增消息无法自动核对（没有 ${MIN_PREFIX} 字符的单一片段，` +
            `也不足两段 ${MIN_FRAGMENT} 字符以上的静态文字）：\n` +
            scan.hidden
              .map(
                (h) =>
                  ` - 「${h.message}」（最长静态片段 ${h.longest} 字符，差 ${h.need} 个字符就能进自动核对；` +
                  `若它只是错误值里的标签而不是面向用户的文案，本门不管）`,
              )
              .join('\n'),
        );
      }
    }
  } else {
    reverse = { base: null, checked: 0, ok: true, skipped: true };
  }

  const ok = problems.length === 0;
  console.log(
    JSON.stringify(
      {
        schema: 'errors-gate@2',
        messages: parsed.length,
        // S139：一行可以点名多个实现位置；不是每条都逐字包含该消息（同判据不同文案），
        // 这些位置在这里报出来，不阻断。
        sameJudge: sameJudgeNotes,
        reverse,
        problems,
        ok,
      },
      null,
      2,
    ),
  );
  if (!ok) {
    console.error(`errors gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();
