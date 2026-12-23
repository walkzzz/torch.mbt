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
//   PC-3 回归预算：reference 档下每项耗时不超过基线 ×1.35（同机同目标、两侧同为最小-of-N）
//   PC-4 内存峰值：memcheck 的 OS peak working set 不超过承诺上限
//   PC-5 结构完备：关键指标齐全、无 failed 条目
//
// 退出码：0 全部通过；1 有承诺违约；2 用法/基线/输入错误。
// 输出：一行 JSON（schema=perf-commit@1）。

import { readFile } from 'node:fs/promises';

const DEFAULT_BASELINE = 'docs/perf-baseline.json';
const SCALING_NAMES = {
  add: 'scaling add, 4x elements',
  matmul: 'scaling matmul, 8x flops',
  softmax: 'scaling softmax, 4x elements',
};
const REQUIRED = ['matmul', 'MLP 784-128-10 train step', 'conv2d', 'softmax', 'IR execute'];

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


// memcheck 打印 `  OS peak working set      : 13.33 MiB`
export const parsePeakMib = (text) => {
  const hits = [...text.matchAll(/OS peak working set\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*MiB/g)];
  if (hits.length === 0) return null;
  return Math.max(...hits.map((h) => Number(h[1])));
};

const near = (name, keys) => keys.find((k) => name.includes(k));

export function evaluate({ wasmText, nativeText, memText, baseline, profile = 'reference' }) {
  const checks = [];
  const add = (id, name, ok, detail) => checks.push({ id, name, ok, detail });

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
  const ratioWasm = minOf(wasmTexts.map(parseRatios));
  const ratioNative = minOf(nativeTexts.map(parseRatios));
  const samples = `${wasmTexts.length}/${nativeTexts.length}`;

  // PC-5 结构完备
  const structural = [];
  for (const [label, parsed] of [['wasm', wasm], ['native', native]]) {
    if (parsed.failed.length > 0) structural.push(`${label} failed: ${parsed.failed.join(', ')}`);
    for (const key of REQUIRED) {
      if (![...parsed.metrics.keys()].some((k) => k.includes(key))) {
        structural.push(`${label} 缺指标: ${key}`);
      }
    }
    if (parsed.metrics.size < 12) structural.push(`${label} 只有 ${parsed.metrics.size} 条度量`);
  }
  add('PC-5', '结构完备（关键指标齐全、无 failed）', structural.length === 0,
    structural.length === 0
      ? `${wasm.metrics.size} wasm / ${native.metrics.size} native 条度量（wasm/native 各取 ${samples} 份输出的最小值）`
      : structural.join('; '));

  // PC-1 复杂度缩放
  const band = baseline.scaling ?? {};
  for (const [key, label] of Object.entries(SCALING_NAMES)) {
    const [lo, hi] = band[key] ?? [0, Infinity];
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

  // PC-2 跨后端比率。只对 native ≥ minNativeMs 的稳定项生效：图编译这类
  // 0.00x ms 量级的数值，两边都接近计时器分辨率，比值本身就是噪声。
  const cap = baseline.cross_backend_max_ratio ?? 5.0;
  const minNativeMs = baseline.cross_backend_min_native_ms ?? 0.5;
  const worst = [];
  for (const [name, w] of wasm.metrics) {
    const n = native.metrics.get(name);
    if (n === undefined || n < minNativeMs) continue;
    worst.push({ name, ratio: w / n });
  }
  const over = worst.filter((x) => x.ratio > cap).sort((a, b) => b.ratio - a.ratio);
  add('PC-2', `跨后端 wasm/native ≤ ${cap}x（native ≥ ${minNativeMs} ms 的项）`, over.length === 0,
    over.length === 0
      ? `${worst.length} 项参与，最差 ${worst.sort((a, b) => b.ratio - a.ratio)[0]?.name ?? '-'} ${worst[0]?.ratio.toFixed(2) ?? '-'}x`
      : over.map((x) => `${x.name} ${x.ratio.toFixed(2)}x`).join('; '));

  // PC-3 回归预算。只在 reference 档生效：CI 跑在公共 runner 上，换机后
  // 绝对值与参考机基线不可比，硬比会把环境差异误判成代码回归。
  const tolerance = baseline.regression_max_ratio ?? 1.35;
  if (profile === 'ci') {
    add('PC-3', `回归预算 ≤ ${tolerance}x 基线`, true,
      'skipped：ci 档不与参考机基线比绝对值（只在参考机跑 --profile=reference）');
  } else {
    const regressions = [];
    for (const target of ['wasm', 'native']) {
      const current = target === 'wasm' ? wasm.metrics : native.metrics;
      const recorded = baseline.reference[target] ?? {};
      for (const [name, base] of Object.entries(recorded)) {
        const now = current.get(name);
        if (now === undefined) {
          regressions.push(`${target}/${name} 缺测`);
          continue;
        }
        const r = now / base;
        if (r > tolerance) regressions.push(`${target}/${name} ${r.toFixed(2)}x > ${tolerance}x`);
      }
    }
    add('PC-3', `回归预算 ≤ ${tolerance}x 基线`, regressions.length === 0,
      regressions.length === 0
        ? `${Object.keys(baseline.reference.wasm ?? {}).length} 项对照基线（两侧均为最小-of-N）`
        : regressions.join('; '));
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

  return { ok: checks.every((c) => c.ok), checks };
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

async function main() {
  const args = process.argv.slice(2);
  const opt = (k) => args.find((a) => a.startsWith(`--${k}=`))?.split('=').slice(1).join('=');
  const profile = opt('profile') ?? 'reference';
  const baselinePath = opt('baseline') ?? DEFAULT_BASELINE;
  const minSamples = Number(opt('min-samples') ?? 3);

  const wasm = await readList(opt('wasm'));
  const native = await readList(opt('native'));
  const mem = await readList(opt('mem'));
  if (wasm.texts.length === 0 || native.texts.length === 0) {
    console.error(`perf gate 失败：需要 --wasm= 与 --native= 两份基准输出（多个文件用逗号分隔）${wasm.error ? `；读不到 ${wasm.error}` : ''}${native.error ? `；读不到 ${native.error}` : ''}`);
    console.log(JSON.stringify({ schema: 'perf-commit@1', ok: false, error: 'args' }, null, 2));
    process.exit(2);
  }
  const memPeaks = mem.texts.map(parsePeakMib).filter((v) => v !== null);
  const memText = memPeaks.length > 0 ? `  OS peak working set      : ${Math.max(...memPeaks)} MiB` : mem.texts[0] ?? null;

  // --record：用同一条命令重建基线，避免手工抄写数字。要求每目标 ≥ minSamples 份输出，
  // 否则记下的是某一次抖动的快照，PC-3 会长期假红或长期假绿。
  if (args.includes('--record')) {
    const samples = Math.min(wasm.texts.length, native.texts.length);
    if (samples < minSamples) {
      console.error(`perf gate 失败：--record 需要每个目标至少 ${minSamples} 份运行输出（当前 wasm=${wasm.texts.length}、native=${native.texts.length}），多文件用逗号分隔`);
      console.log(JSON.stringify({ schema: 'perf-commit@1', ok: false, error: 'record-needs-samples' }, null, 2));
      process.exit(2);
    }
    const w = minOf(wasm.texts.map(parseMetrics).map((r) => r.metrics));
    const n = minOf(native.texts.map(parseMetrics).map((r) => r.metrics));
    const baseline = {
      schema: 'perf-baseline@1',
      generated: new Date().toISOString(),
      sampling: `min-of-${samples}`,
      samples,
      env: {
        os: opt('os') ?? process.platform,
        cpu: opt('cpu') ?? 'unknown',
        cores: Number(opt('cores') ?? 0),
        moon: opt('moon') ?? 'unknown',
        node: process.version,
        note: '同一台机器、同一 build target 才可比；跨机请只比 PC-1/PC-2',
      },
      regression_max_ratio: 1.35,
      cross_backend_max_ratio: 5.0,
      cross_backend_min_native_ms: 0.5,
      memory_max_mib: 24,
      scaling: { add: [2.8, 6.5], matmul: [4.0, 12.5], softmax: [3.0, 7.5] },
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
    console.log(JSON.stringify({ schema: 'perf-commit@1', ok: false, error: 'baseline-unreadable' }, null, 2));
    process.exit(2);
  }

  const result = evaluate({ wasmText: wasm.texts, nativeText: native.texts, memText, baseline, profile });
  const report = {
    schema: 'perf-commit@1',
    profile,
    baseline: { path: baselinePath, generated: baseline.generated, env: baseline.env?.cpu },
    ok: result.ok,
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
  const baseline = {
    scaling: { add: [2.5, 6.5], matmul: [4.0, 12.5], softmax: [2.5, 6.5] },
    cross_backend_max_ratio: 5.0,
    regression_max_ratio: 1.35,
    memory_max_mib: 24,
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
  const pass = okRun.ok && !badRun.ok && !slowRun.ok && !memBad.ok && minPass.ok && !allSlow.ok;
  console.log(JSON.stringify({
    schema: 'perf-commit-selftest@1',
    cleanPass: okRun.ok,
    quadraticCaught: !badRun.ok,
    regressionCaught: !slowRun.ok,
    memoryCaught: !memBad.ok,
    minOfNPasses: minPass.ok,
    allSlowCaught: !allSlow.ok,
    ok: pass,
  }, null, 2));
  return pass;
};

if (process.argv.includes('--self-test')) {
  process.exit(SELF_TEST() ? 0 : 1);
} else {
  await main();
}
