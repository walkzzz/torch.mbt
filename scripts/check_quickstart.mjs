#!/usr/bin/env node
// check_quickstart.mjs — README 的最小前向必须与编译进测试的版本逐字一致。
//
// 用法：node scripts/check_quickstart.mjs [--self-test]
//
// README 里的示例最容易被时间冲刷：接口改了、文档没改，读者复制后报错，而仓库里
// 的测试全绿。这里把 README 的 fenced 块与 examples/minimal.mbt 的 marker 区间做
// 归一化比较（去注释、去空行、去行尾空白），不一致即失败。

import { readFile } from 'node:fs/promises';
import { parseArgs, rejectArgs } from './lib/argv.mjs';

export const normalize = (lines) =>
  lines
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('//'));

export const extractReadmeSnippet = (text) => {
  const marker = '<!-- quickstart -->';
  const at = text.indexOf(marker);
  if (at < 0) return null;
  const rest = text.slice(at);
  const open = rest.indexOf('```moonbit');
  if (open < 0) return null;
  const bodyStart = rest.indexOf('\n', open) + 1;
  const close = rest.indexOf('```', bodyStart);
  if (close < 0) return null;
  return normalize(rest.slice(bodyStart, close).split('\n'));
};

export const extractCodeBlock = (text) => {
  const begin = text.indexOf('// BEGIN quickstart');
  const end = text.indexOf('// END quickstart');
  if (begin < 0 || end < begin) return null;
  const body = text.slice(text.indexOf('\n', begin) + 1, end);
  return normalize(body.split('\n'));
};

async function main() {
  const args = parseArgs(process.argv.slice(2), { flags: ['self-test'] });
  if (!args.ok) rejectArgs('check_quickstart', args.detail);
  const selfTest = args.flags.has('self-test');
  if (selfTest) {
    const snippet = extractReadmeSnippet('x\n<!-- quickstart -->\n```moonbit\nlet a = 1\n\n// note\nlet b = 2\n```\n');
    const block = extractCodeBlock('fn f() {\n  // BEGIN quickstart\n  let a = 1\n  let b = 2\n  // END quickstart\n}\n');
    const same = JSON.stringify(snippet) === JSON.stringify(block);
    console.log(
      JSON.stringify({ schema: 'quickstart-gate@1', selfTest: true, mixingProbes: [], same, ok: same }, null, 2),
    );
    if (!same) process.exit(1);
    return;
  }

  const readme = await readFile('README.mbt.md', 'utf8');
  const source = await readFile('examples/minimal.mbt', 'utf8');
  const snippet = extractReadmeSnippet(readme);
  const block = extractCodeBlock(source);
  const problems = [];
  if (!snippet) problems.push('README 缺少 <!-- quickstart --> 之后的第一段 ```moonbit 代码块');
  if (!block) problems.push('examples/minimal.mbt 缺少 BEGIN/END quickstart 标记');
  if (snippet && block && JSON.stringify(snippet) !== JSON.stringify(block)) {
    problems.push(`README 与 examples/minimal.mbt 不一致：README=${JSON.stringify(snippet)} 源码=${JSON.stringify(block)}`);
  }
  if (snippet && snippet.length > 5) {
    problems.push(`示例有 ${snippet.length} 行有效代码，超过 5 行`);
  }
  const ok = problems.length === 0;
  console.log(JSON.stringify({ schema: 'quickstart-gate@1', lines: snippet?.length ?? 0, problems, ok }, null, 2));
  if (!ok) {
    console.error(`quickstart gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();