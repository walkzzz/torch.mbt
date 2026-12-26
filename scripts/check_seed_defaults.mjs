#!/usr/bin/env node
// check_seed_defaults.mjs — 「默认种子」不许写成一个常数。
//
// 背景（S199 / S200，两轮抓到四处）：
//
//   let base = if seed < 0 { 211 } else { seed }   // MultiheadAttention
//   let base = if seed < 0 { 307 } else { seed }   // TransformerBlock
//   let base = if seed < 0 { 401 } else { seed }   // GRUCell
//   let base = if seed < 0 { 407 } else { seed }   // LSTMCell
//
// 这个写法看着像「给个默认值」，实际做了两件没说的事：
//   1. 把 `-1`（每实例一条新流）换成了「全世界同一个初始化」——两次默认构造逐位相同；
//   2. 让那个常数成了默认值的隐藏别名（`seed = 211` 与不传 seed 同一个模型）。
// 而且它对「顶端」也不安全：`base + 2` 在 `Int32::max` 附近回绕成负数，
// 子层掉进同一条无种子固定流。
//
// 正当写法只有一个：`nn/seed.mbt` 的 `sub_layer_anchor` + `sub_layer_seed`。
// 这条门禁只抓最明显的形态（花括号里只有一个整数字面量），因为那是四次里四次的写法。
//
// 用法：node scripts/check_seed_defaults.mjs [--self-test]

import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs, rejectArgs } from './lib/argv.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIRS = ['core', 'tensor', 'ops', 'nn', 'optim', 'train', 'ir', 'gradcheck', 'numerics'];

// 形态一：单行 `if seed < 0 { 211 }`
const INLINE = /if\s+seed\s*<\s*0\s*\{\s*(-?\d+)\s*\}/;
// 形态二：`if seed < 0 {` 之后紧跟一行纯整数（`}` 在下一行）
const OPEN = /if\s+seed\s*<\s*0\s*\{\s*$/;
const BARE_INT = /^\s*(-?\d+)\s*$/;

export function constantDefaults(text) {
  const out = [];
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (/^\s*\/\//.test(line)) continue;
    const inline = line.match(INLINE);
    if (inline) {
      out.push({ line: i + 1, literal: inline[1] });
      continue;
    }
    if (OPEN.test(line)) {
      const next = lines[i + 1] ?? '';
      if (/^\s*\/\//.test(next)) continue;
      const bare = next.match(BARE_INT);
      if (bare) out.push({ line: i + 2, literal: bare[1] });
    }
  }
  return out;
}

function walk(dir, acc) {
  for (const name of readdirSync(dir)) {
    const full = path.join(dir, name);
    if (statSync(full).isDirectory()) walk(full, acc);
    else if (name.endsWith('.mbt')) acc.push(full);
  }
  return acc;
}

function main() {
  const args = parseArgs(process.argv.slice(2), { flags: ['self-test'] });
  if (!args.ok) rejectArgs('check_seed_defaults', args.detail);

  if (args.flags.has('self-test')) {
    const probe = [
      'let base = if seed < 0 { 211 } else { seed }',
      '// let old = if seed < 0 { 307 } else { seed }',
      'let anchor = if seed < 0 {',
      '  401',
      '} else { seed }',
      'let key = if seed >= 0 { seed } else { -1 - @core.fresh_id() }',
    ].join('\n');
    const found = constantDefaults(probe);
    const ok = found.length === 2 && found[0].literal === '211' && found[1].literal === '401';
    console.log(
      JSON.stringify(
        { schema: 'seed-defaults-gate@1', selfTest: true, mixingProbes: [], found, ok },
        null,
        2,
      ),
    );
    if (!ok) process.exit(1);
    return;
  }

  const files = DIRS.flatMap((d) => {
    const dir = path.join(ROOT, d);
    try {
      return walk(dir, []);
    } catch {
      return [];
    }
  });

  const problems = [];
  let checked = 0;
  for (const file of files) {
    checked++;
    const hits = constantDefaults(readFileSync(file, 'utf8'));
    for (const hit of hits) {
      const rel = path.relative(ROOT, file).replace(/\\/g, '/');
      problems.push(
        `${rel}:${hit.line} 默认种子写成了常数 ${hit.literal}（用 nn/seed.mbt 的 sub_layer_anchor / sub_layer_seed）`,
      );
    }
  }

  const ok = problems.length === 0;
  console.log(
    JSON.stringify({ schema: 'seed-defaults-gate@1', files: checked, problems, ok }, null, 2),
  );
  if (!ok) {
    console.error(`seed defaults gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();
