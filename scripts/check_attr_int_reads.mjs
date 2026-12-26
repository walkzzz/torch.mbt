#!/usr/bin/env node
// check_attr_int_reads.mjs — `ir/` 下读整数属性必须先判整数，判据只有一份。
//
// 背景（S205）：0.1.324 把执行路径（`ir/exec.mbt`）二十余处 `attr(...).to_int()`
// 收进 `int_attr_value`：先判整数、再判 Int32 范围、最后才转。当时的验收是
// 「测试绿、CHANGELOG 写了、门禁跑了」——全是**在那一处**成立的证据，没有一条
// 回答「还有谁在读同一个属性」。形状推断那一侧（`ir/shape_infer.mbt`）于是留着
// 九处裸 `to_int()`，同一张手搭的图两条路两个结论：
//
//   max_pool2d kernel = 2.5
//     infer_shapes  -> 接受，按 k = 2 推出 [1, 1, 2, 2]
//     execute       -> 拒：max_pool2d kernel must be an integer, got 2.5
//
// 而且拒绝的理由会被截断改写：`reshape` 目标 `2.5` 在推断侧先截成 `2`，
// 用户看到的是「你的元素数不对」。
//
// 这一轮把判据移进 `ir/attr.mbt`（`attr` / `int_attr_value` / `attr_int`），
// 执行与推断共用一份。但「共用」若只写进 CHANGELOG，第十处裸 `to_int()` 迟早出现——
// 上一轮就是第十处之前的那九处。所以判据要机器守：
//
//   R1 `ir/` 的生产代码里，不许出现 `attr(...).to_int()` 或 `attrs[...].to_int()`
//   R2 共享家必须还在：`ir/attr.mbt` 里三个函数一个都不能少（搬走就等于判据又分家）
//
// 为什么只判这两个形态而不是「所有 .to_int()」：`to_int` 本身合法，`keepdim`（`!= 0.0`）
// 与 `topk` 的 `largest`（`> 0.5`）读的是布尔语义，不走整数判据；判宽了会逼人为了过门
// 去改语义。判据是「属性的整数值必须先判整数」，不是「不许用 to_int」。
//
// 用法：node scripts/check_attr_int_reads.mjs [--self-test]

import { readdirSync, readFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs, rejectArgs } from './lib/argv.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const IR = 'ir';
const SHARED = 'ir/attr.mbt';

// 两个形态都判：`attr(attrs, 0, 2.0).to_int()` 与 `attrs[i * 2 + 1].to_int()`
// （`n.attrs[i]` 被第二个形态覆盖）。括号与下标里出现嵌套调用时 `[^()]*` 会漏，
// 所以留了 `(?:[^()]|\([^()]*\))*` 一层——实测 shape_infer 里有 `attrs[i * 2 + 1]`。
const CAST_ATTR = /\battr\s*\((?:[^()]|\([^()]*\))*\)\s*\.to_int\s*\(\s*\)/g;
const CAST_INDEX = /\battrs\s*\[[^\]]*\]\s*\.to_int\s*\(\s*\)/g;

const REQUIRED_FNS = ['fn attr(', 'fn int_attr_value(', 'fn attr_int('];

/** 去掉行注释与 doc 注释，避免文档里复述旧写法被判红。 */
export const stripLineComments = (text) =>
  (text ?? '')
    .split(/\r?\n/)
    .map((l) => l.replace(/\/\/.*$/, ''))
    .join('\n');

/** 返回 `[{ line, text }]`：所有直接把属性转成 Int32 的位置。 */
export function bareCasts(text) {
  const code = stripLineComments(text);
  const lines = code.split(/\r?\n/);
  const out = [];
  lines.forEach((line, i) => {
    for (const rx of [CAST_ATTR, CAST_INDEX]) {
      rx.lastIndex = 0;
      for (const m of line.matchAll(rx)) {
        out.push({ line: i + 1, text: m[0].trim() });
      }
    }
  });
  return out;
}

/** R2：共享家里三个函数齐不齐。 */
export const missingSharedFns = (text) => REQUIRED_FNS.filter((fn) => !(text ?? '').includes(fn));

const isTestFile = (name) => /_test\.mbt$|_wbtest\.mbt$|_wtest\.mbt$/.test(name);

const readIrSources = () => {
  const dir = path.join(ROOT, IR);
  if (!existsSync(dir)) return [];
  return readdirSync(dir)
    .filter((n) => n.endsWith('.mbt') && !isTestFile(n))
    .sort()
    .map((n) => ({ rel: `${IR}/${n}`, text: readFileSync(path.join(dir, n), 'utf8') }));
};

const selfTest = () => {
  const bad = [
    'let k = attr(attrs, 0, 2.0).to_int()',
    'let left = attrs[i * 2 + 1].to_int()',
    'dims.push(n.attrs[0].to_int())',
  ].join('\n');
  const good = [
    'let k = attr_int(attrs, 0, 2.0, "max_pool2d kernel")',
    'let keepdim = attr(attrs, 1, 0.0) != 0.0',
    '/// 旧写法 attr(attrs, 0, 2.0).to_int() 已废弃（S205）',
    'let largest = attr(n.attrs, 1, 1.0) > 0.5',
  ].join('\n');

  const badHits = bareCasts(bad);
  const goodHits = bareCasts(good);
  const sharedOk = missingSharedFns(
    'fn attr(attrs : Array[Double], index : Int32, fallback : Double) -> Double {\n}\n'
    + 'fn int_attr_value(v : Double, what : String) -> Int32 {\n}\n'
    + 'fn attr_int(\n  attrs : Array[Double],\n) -> Int32 {\n}\n',
  ).length === 0;
  const sharedMissing = missingSharedFns('fn attr(attrs : Array[Double]) -> Double {\n}\n').join(',');

  const caught = badHits.length === 3
    && badHits[0].line === 1
    && badHits[1].line === 2
    && badHits[2].line === 3;
  const cleanOk = goodHits.length === 0;
  const sharedCaught = sharedMissing === 'fn int_attr_value(,fn attr_int(';

  const ok = caught && cleanOk && sharedOk && sharedCaught;
  console.log(
    JSON.stringify(
      {
        schema: 'attr-int-reads-gate@1',
        selfTest: true,
        mixingProbes: [],
        caught,
        cleanOk,
        sharedOk,
        sharedCaught,
        badHits,
        goodHits,
        ok,
      },
      null,
      2,
    ),
  );
  return ok;
};

const main = () => {
  const args = parseArgs(process.argv.slice(2), { flags: ['self-test'] });
  if (!args.ok) rejectArgs('check_attr_int_reads', args.detail);

  if (args.flags.has('self-test')) {
    process.exit(selfTest() ? 0 : 1);
  }

  const problems = [];
  const sources = readIrSources();
  let casts = 0;
  for (const { rel, text } of sources) {
    for (const hit of bareCasts(text)) {
      casts++;
      problems.push(
        `${rel}:${hit.line} 属性被直接转成整数（${hit.text}）：先判整数再转，用 attr_int / int_attr_value`,
      );
    }
  }

  const sharedPath = path.join(ROOT, SHARED);
  const shared = existsSync(sharedPath) ? readFileSync(sharedPath, 'utf8') : null;
  if (shared === null) {
    problems.push(`${SHARED} 不存在：整数属性的判据必须有一个共享的家`);
  } else {
    for (const fn of missingSharedFns(shared)) {
      problems.push(`${SHARED} 里缺 ${fn}）：判据被搬回去就等于又分成了两份`);
    }
  }

  const ok = problems.length === 0;
  console.log(
    JSON.stringify(
      {
        schema: 'attr-int-reads-gate@1',
        files: sources.length,
        bareCasts: casts,
        shared: shared === null ? null : SHARED,
        problems,
        ok,
      },
      null,
      2,
    ),
  );
  if (!ok) {
    console.error(`attr-int-reads gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
};

main();
