#!/usr/bin/env node
// check_probe_tests.mjs — 测试里不许留下「只打印、不断言」的探针。
//
// 背景（S201）：`train/probe_s188_control_wbtest.mbt` 在仓库里躺了十三个版本。
// 它是一个 S188 时期的对照探针：跑一次 `fit`，`println` 出 before/after/grad0，
// 一个断言都没有。它永远绿，于是它既不报警也不提供信息，只把测试总数抬高 1。
//
// 这类文件为什么会被留下：探针写的时候是**为了看数**，看完数手抄进正式用例，
// 探针就"没用了但也没坏"，于是留在原地。删它没有任何成本，只是没人记得。
//
// 判据只能是「打印了、且一个断言都没有」——只判「没有断言」会误伤三类正当写法，
// 本轮实测共 14 处：`check_grad` 一类把断言藏在辅助函数里、`fail("...")` 挂在
// `if !cond` 上、以及「构造不 raise 就算通过」的冒烟用例（raise 本身就是红灯）。
// 三者都不打印，所以「打印 + 无断言」把它们全放过。
//
// 用法：node scripts/check_probe_tests.mjs [--self-test]

import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs, rejectArgs } from './lib/argv.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
// `testing/` 是嵌套模块（mtest 外部套件），同样不许留只打印不断言的探针（S264 补）。
const DIRS = ['core', 'tensor', 'ops', 'nn', 'optim', 'train', 'ir', 'gradcheck', 'numerics', 'testing'];

// 断言的各种形态：`assert_eq` / `assert_true` / `inspect(`（快照）/ `snapshot` /
// `fail(`（挂在 `if !cond` 上）/ `check_` 与 `expect_`（把断言藏在辅助函数里）。
const ASSERTION = /assert|inspect\(|snapshot|\bfail\(|\bcheck_|\bexpect_/;
const PRINTS = /\b(?:print|println)\(/;
const TEST_HEAD = /^test\s+"([^"]*)"\s*\{/;

// 取一段源码里的所有 `test "..." { ... }` 块。括号配对时要跳过字符串字面量与
// 行注释，否则消息里的 `}` 会把块提前截断——`nan_best_wbtest` 里就有一条
// `"NaN at window position \{nan_at} pooled to \{...}"`。
export function probeTests(text) {
  const out = [];
  const lines = text.split(/\r?\n/);
  let offset = 0;
  const starts = [];
  for (const line of lines) {
    const head = line.match(TEST_HEAD);
    if (head) starts.push({ title: head[1], at: offset + line.indexOf('{') + 1, lineOf: line });
    offset += line.length + 1;
  }
  for (const start of starts) {
    let depth = 1;
    let i = start.at;
    while (i < text.length && depth > 0) {
      const ch = text[i];
      if (ch === '"') {
        i++;
        while (i < text.length && text[i] !== '"') {
          if (text[i] === '\\') i++;
          i++;
        }
      } else if (ch === '/' && text[i + 1] === '/') {
        while (i < text.length && text[i] !== '\n') i++;
      } else if (ch === '{') {
        depth++;
      } else if (ch === '}') {
        depth--;
      }
      i++;
    }
    const body = text.slice(start.at, i > start.at ? i - 1 : i);
    if (PRINTS.test(body) && !ASSERTION.test(body)) {
      const line = text.slice(0, start.at).split('\n').length;
      out.push({ line, title: start.title });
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
  if (!args.ok) rejectArgs('check_probe_tests', args.detail);

  if (args.flags.has('self-test')) {
    const probe = [
      'test "leftover probe" {',
      '  println("before=\\{x}")',
      '}',
      'test "assert then print" {',
      '  assert_eq(1, 1)',
      '  println("ok")',
      '}',
      'test "helper asserts" {',
      '  check_grad(f, x)',
      '}',
      'test "fail on !cond" {',
      '  if !y {',
      '    fail("bad \\{y}")',
      '  }',
      '}',
      'test "snapshot" {',
      '  inspect(x, content="1")',
      '}',
    ].join('\n');
    const found = probeTests(probe);
    const ok = found.length === 1 && found[0].title === 'leftover probe';
    console.log(
      JSON.stringify(
        { schema: 'probe-tests-gate@1', selfTest: true, mixingProbes: [], found, ok },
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
  let blocks = 0;
  for (const file of files) {
    checked++;
    const text = readFileSync(file, 'utf8');
    blocks += (text.match(/^test\s+"/gm) ?? []).length;
    for (const hit of probeTests(text)) {
      const rel = path.relative(ROOT, file).replace(/\\/g, '/');
      problems.push(`${rel}:${hit.line} 「${hit.title}」只打印不断言：它是探针，不是用例`);
    }
  }

  const ok = problems.length === 0;
  console.log(
    JSON.stringify(
      { schema: 'probe-tests-gate@1', files: checked, tests: blocks, problems, ok },
      null,
      2,
    ),
  );
  if (!ok) {
    console.error(`probe tests gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();
