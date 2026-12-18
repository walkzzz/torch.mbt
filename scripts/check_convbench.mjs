#!/usr/bin/env node
// check_convbench.mjs — 模型包推理基准的结构门槛。
//
// 用法：node scripts/check_convbench.mjs convbench-wasm.txt convbench-native.txt
//
// 只看“基准是否真的跑完了三条路径、比率是否是有限正数”，不断言耗时阈值：
// 同一台机器上两次运行的抖动足以让阈值变成噪声源（见 docs/benchmarks.md）。

import { readFile } from 'node:fs/promises';

const REQUIRED = [
  'eager conv forward',
  'plain ops, served weights',
  'bundle conv forward',
  'bundle/eager ratio',
  'bundle/plain ratio',
];

export const parseReport = (text) => {
  const out = { ms: {}, ratio: {}, problems: [] };
  for (const line of text.split('\n')) {
    const m = line.match(/^([^:]+):\s*([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)(x?)\s*ms\/iter\s*$/);
    if (m) {
      out.ms[m[1].trim()] = Number(m[2]);
      continue;
    }
    const r = line.match(/^([^:]+):\s*([0-9]+(?:\.[0-9]+)?)x\s*$/);
    if (r) out.ratio[r[1].trim()] = Number(r[2]);
  }
  return out;
};

async function main() {
  const files = process.argv.slice(2).filter((a) => !a.startsWith('--'));
  const problems = [];
  if (files.length < 2) problems.push('需要 wasm 与 native 两份输出');
  const summary = {};
  for (const file of files) {
    const text = await readFile(file, 'utf8');
    const parsed = parseReport(text);
    summary[file] = parsed;
    if (text.includes('benchmark failed')) problems.push(`${file}: 基准报告失败`);
    for (const key of REQUIRED) {
      const value = parsed.ms[key] ?? parsed.ratio[key];
      if (value === undefined) {
        problems.push(`${file}: 缺少 ${key}`);
      } else if (!Number.isFinite(value) || value < 0) {
        problems.push(`${file}: ${key} 不是有限非负数（${value}）`);
      }
    }
    for (const [key, value] of Object.entries(parsed.ratio)) {
      if (!(value > 0 && value < 100)) problems.push(`${file}: ${key} 越界（${value}）`);
    }
  }
  const ok = problems.length === 0;
  console.log(JSON.stringify({ schema: 'convbench-gate@1', files, summary, problems, ok }, null, 2));
  if (!ok) {
    console.error(`convbench gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();