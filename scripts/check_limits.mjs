#!/usr/bin/env node
// check_limits.mjs — 「使用边界」页里的每条证据都必须真的存在。
//
// 用法：node scripts/check_limits.mjs [--self-test]
//
// 这一页的价值全在「可核对」：如果某条边界指向的证据文件被改名或删除，读者就失去了唯一
// 的验证入口。这里只做两件事——每个反引号里的路径存在、README 链接到这一页。

import { readFile, access } from 'node:fs/promises';
import { parseArgs, rejectArgs } from './lib/argv.mjs';

export const evidencePaths = (text) =>
  [...text.matchAll(/`([A-Za-z0-9_./-]+\.(?:mbt|mjs))`/g)].map((m) => m[1]);

export const docPaths = (text) =>
  [...text.matchAll(/`(docs\/[A-Za-z0-9_-]+\.md)`/g)].map((m) => m[1]);

// 「（已消除）」是一个承诺：这条边界曾经存在、现在不在源码里了。没有版本号，这个标记就只是
// 「我听说了」——下一个人既无法核对删除是否真的发生过，也不知道该去哪个 release 里找。
// 0.1.353（S197）量过：8 条已消除全部带版本号，所以这条规则没有迁移成本；
// 它拦的是下一次「顺手标个已消除」。
export const removedRows = (text) =>
  text
    .split(/\r?\n/)
    .filter((line) => line.startsWith('|') && line.includes('（已消除）'));

export const unversionedRemoved = (text) =>
  removedRows(text).filter((line) => !/0\.1\.\d{3}/.test(line));

async function exists(path) {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2), { flags: ['self-test'] });
  if (!args.ok) rejectArgs('check_limits', args.detail);
  const selfTest = args.flags.has('self-test');
  if (selfTest) {
    const paths = evidencePaths('见 `ops/reduce.mbt` 与 `examples/minimal.mbt`，以及 `docs/limits.md`。');
    const ok = paths.length === 2 && paths[0] === 'ops/reduce.mbt';
    const removed = removedRows('| x（已消除） | 0.1.345 删的 |\n| y（已消除） | 没说哪版 |\n| z | 还在 |');
    const unversioned = unversionedRemoved(
      '| x（已消除） | 0.1.345 删的 |\n| y（已消除） | 没说哪版 |\n| z | 还在 |',
    );
    const selfOk =
      ok &&
      removed.length === 2 &&
      unversioned.length === 1 &&
      unversioned[0].startsWith('| y');
    console.log(
      JSON.stringify(
        {
          schema: 'limits-gate@2',
          selfTest: true,
          mixingProbes: [],
          paths,
          removedRows: removed.length,
          unversionedRemoved: unversioned.length,
          ok: selfOk,
        },
        null,
        2,
      ),
    );
    if (!selfOk) process.exit(1);
    return;
  }

  const doc = await readFile('docs/limits.md', 'utf8');
  const readme = await readFile('README.mbt.md', 'utf8');
  const paths = [...new Set([...evidencePaths(doc), ...docPaths(doc)])];
  const problems = [];
  for (const path of paths) {
    if (!(await exists(path))) problems.push(`证据文件不存在：${path}`);
  }
  if (!readme.includes('docs/limits.md')) problems.push('README 未链接 docs/limits.md');
  if (!doc.includes('## 6. 明确不做')) problems.push('docs/limits.md 缺少「明确不做」一节');
  if (paths.length < 10) problems.push(`只解析到 ${paths.length} 条证据路径，期望至少 10 条`);
  const unversioned = unversionedRemoved(doc);
  for (const line of unversioned) {
    const subject = line.split('|')[1].trim();
    problems.push(`「已消除」没写清是哪个版本删的：${subject}`);
  }
  const ok = problems.length === 0;
  console.log(
    JSON.stringify(
      {
        schema: 'limits-gate@2',
        paths: paths.length,
        removedRows: removedRows(doc).length,
        problems,
        ok,
      },
      null,
      2,
    ),
  );
  if (!ok) {
    console.error(`limits gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();