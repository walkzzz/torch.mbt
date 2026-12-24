#!/usr/bin/env node
// check_readme_sync.mjs — GitHub 与 moon 各认一个 README，两者必须是同一份文本。
//
// 背景（0.1.241 之后的初审反馈）：
//   moon 的约定是 `README.mbt.md`（`moon.mod` 的 `readme` 字段指向它，`moon check` 会校验其中
//   `moonbit` 代码块）。但 GitHub **不**把 `README.mbt.md` 当作仓库 README：
//   `GET /repos/{owner}/{repo}/readme` 返回 404，仓库首页因此不渲染任何说明文字——
//   评审打开链接看到的是文件列表，性能承诺、门禁与快速开始全都看不到。
//   所以在仓库根保留一份逐字镜像 `README.md` 给 GitHub，本脚本负责两者不漂移。
//
// 用法：
//   node scripts/check_readme_sync.mjs         # 校验（不一致 exit 1）
//   node scripts/check_readme_sync.mjs --fix   # 从 README.mbt.md 重新生成 README.md
//
// 退出码：0 一致（或已修复）；1 不一致；2 源文件缺失。

import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const SRC = 'README.mbt.md';
const DST = 'README.md';

const read = async (rel) => {
  try {
    return await readFile(path.join(ROOT, rel), 'utf8');
  } catch {
    return null;
  }
};

const src = await read(SRC);
if (src === null) {
  console.log(JSON.stringify({ schema: 'readme-sync@1', ok: false, problem: `missing ${SRC}` }, null, 2));
  process.exit(2);
}

const dst = await read(DST);
const normalize = (s) => s.replace(/\r\n/g, '\n');

if (dst !== null && normalize(dst) === normalize(src) && dst === src) {
  console.log(JSON.stringify({ schema: 'readme-sync@1', ok: true, bytes: src.length, note: 'README.md is a byte-identical mirror of README.mbt.md' }, null, 2));
  process.exit(0);
}

if (process.argv.includes('--fix')) {
  await writeFile(path.join(ROOT, DST), src, 'utf8');
  console.log(JSON.stringify({ schema: 'readme-sync@1', ok: true, fixed: true, bytes: src.length }, null, 2));
  process.exit(0);
}

console.log(JSON.stringify({
  schema: 'readme-sync@1',
  ok: false,
  problem: dst === null
    ? `${DST} is missing: GitHub does not treat ${SRC} as the repository README (GET /repos/.../readme returns 404), so the repo landing page renders nothing`
    : `${DST} has drifted from ${SRC}`,
  fix: 'node scripts/check_readme_sync.mjs --fix',
}, null, 2));
process.exit(1);
