#!/usr/bin/env node
// check_bench.mjs — 基准输出的结构与完备性门槛。
//
// 用法：
//   moon run --release cmd/bench > bench-wasm.txt 2>&1
//   node scripts/check_bench.mjs bench-wasm.txt [--min-metrics=15]
//
// 只看“基准是否真的跑全了”：失败的条目、缺失的度量数、缺失的关键场景都会失败。
// 不断言耗时阈值（不同 runner 抖动很大），耗时只进 step summary 供人看。
//
// 输出：一行 JSON（schema=bench-gate@1）+ 可选 markdown 表（--summary=path）。

import { readFile, writeFile } from 'node:fs/promises';

// 基准打印的是 `name: 3.74 ms/iter`；wasm 运行时的 stdout 偶发把相邻两行合并成
// 一行，所以按 `ms/iter` 切块再从块尾取 `label: value`，不做整行匹配。
export const parseMetrics = (text) => {
  const chunks = text.split('ms/iter');
  const metrics = [];
  for (const chunk of chunks.slice(0, -1)) {
    const m = chunk.match(/([^\n]*?):\s*([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)\s*$/);
    if (!m) continue;
    metrics.push({ name: m[1].trim(), ms: Number(m[2]) });
  }
  const failed = [...text.matchAll(/^([^\n]*?):\s*failed\s*$/gm)].map((m) => m[1].trim());
  return { metrics, failed };
};

const REQUIRED = ['matmul', 'MLP 784-128-10 train step', 'conv2d', 'softmax', 'IR execute', 'epoch, batch 64'];

async function main() {
  const args = process.argv.slice(2);
  const file = args.find((a) => !a.startsWith('--')) ?? 'bench-wasm.txt';
  const minArg = args.find((a) => a.startsWith('--min-metrics='));
  const minMetrics = minArg ? Number(minArg.split('=')[1]) : 15;
  const summaryArg = args.find((a) => a.startsWith('--summary='));

  const text = await readFile(file, 'utf8');
  const { metrics, failed } = parseMetrics(text);

  const problems = [];
  if (failed.length > 0) problems.push(`基准条目失败：${failed.join(', ')}`);
  if (metrics.length < minMetrics) problems.push(`只解析到 ${metrics.length} 条度量，期望至少 ${minMetrics} 条`);
  for (const key of REQUIRED) {
    if (!metrics.some((m) => m.name.includes(key))) problems.push(`缺少关键度量：${key}`);
  }

  const ok = problems.length === 0;
  console.log(JSON.stringify({ schema: 'bench-gate@1', file, metrics: metrics.length, failed, problems, ok }, null, 2));

  if (summaryArg) {
    const lines = ['| 场景 | ms/iter |', '| --- | --- |'];
    for (const m of metrics) lines.push(`| ${m.name} | ${m.ms} |`);
    await writeFile(summaryArg.split('=')[1], lines.join('\n') + '\n', 'utf8');
  }

  if (!ok) {
    console.error(`bench gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

if (process.argv.includes('--self-test')) {
  const merged = 'elementwise add [256, 1024]: 3.74 ms/itermatmul 128x784 @ 784x128: 13.89 ms/iter\nIR execute 6 nodes (bs=32): 0.3561 ms/iter\n';
  const { metrics } = parseMetrics(merged);
  const ok = metrics.length === 3 && metrics[1].name === 'matmul 128x784 @ 784x128' && metrics[1].ms === 13.89;
  console.log(JSON.stringify({ schema: 'bench-gate-selftest@1', metrics, ok }, null, 2));
  if (!ok) process.exit(1);
} else {
  await main();
}