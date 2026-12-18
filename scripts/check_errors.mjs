#!/usr/bin/env node
// check_errors.mjs — 「错误信息速查」里的每条消息都必须还能在源码里逐字找到。
//
// 用法：node scripts/check_errors.mjs [--self-test]
//
// 读者按报错搜索时，文档必须是可信的入口。消息被改写而文档没跟着改，这一页就从「速查」
// 变成「误导」，而且不会有任何测试失败——所以这里把两者绑在一起。

import { readFile, access } from 'node:fs/promises';

// 每行形如：| `消息` | 条件 | 处理 | `path/to/file.mbt` |
export const rows = (text) =>
  text
    .split('\n')
    .filter((line) => line.startsWith('| `'))
    .map((line) => {
      const cells = line.split('|').map((c) => c.trim());
      const message = (cells[1].match(/^`(.+)`$/) || [])[1];
      const path = (cells[4].match(/^`([A-Za-z0-9_./-]+\.mbt)`$/) || [])[1];
      return { message, path, line };
    })
    .filter((r) => r.message && r.path);

async function exists(path) {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

async function main() {
  const selfTest = process.argv.includes('--self-test');
  if (selfTest) {
    const sample =
      '| `needs at least one axis` | 条件 | 处理 | `ops/topk.mbt` |\n| 普通行 | x | y | z |\n';
    const parsed = rows(sample);
    const ok = parsed.length === 1 && parsed[0].message === 'needs at least one axis'
      && parsed[0].path === 'ops/topk.mbt';
    console.log(JSON.stringify({ schema: 'errors-gate@1', selfTest: true, parsed, ok }, null, 2));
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
  for (const { message, path } of parsed) {
    if (!(await exists(path))) {
      problems.push(`实现位置不存在：${path}（消息「${message}」）`);
      continue;
    }
    const source = await readFile(path, 'utf8');
    if (!source.includes(message)) {
      problems.push(`${path} 里找不到消息「${message}」`);
    }
  }
  if (!readme.includes('docs/errors.md')) problems.push('README 未链接 docs/errors.md');
  if (!doc.includes('## 排查顺序')) problems.push('docs/errors.md 缺少「排查顺序」一节');
  const ok = problems.length === 0;
  console.log(
    JSON.stringify({ schema: 'errors-gate@1', messages: parsed.length, problems, ok }, null, 2),
  );
  if (!ok) {
    console.error(`errors gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();