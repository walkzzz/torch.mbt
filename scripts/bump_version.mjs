#!/usr/bin/env node
// bump_version.mjs — 一次性把版本号对齐到 moon.mod / README / 文档引用。
//
// 用法：
//   node scripts/bump_version.mjs 0.1.2          # 改 moon.mod + README 安装命令
//   node scripts/bump_version.mjs 0.1.2 --dry-run
//
// 只改“当前版本”这一类引用：`moon add walkzzz/torch@x.y.z` 与 README 里
// “已发布到 mooncakes.io（`walkzzz/torch@x.y.z`）”。历史版本的句子保持不动。

import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const MOD = path.join(ROOT, 'moon.mod');
const README = path.join(ROOT, 'README.mbt.md');

const semver = (v) => /^\d+\.\d+\.\d+$/.test(v);

async function main() {
  const args = process.argv.slice(2);
  const next = args.find((a) => !a.startsWith('--'));
  const dry = args.includes('--dry-run');
  if (!next || !semver(next)) {
    console.error('用法: node scripts/bump_version.mjs <MAJOR.MINOR.PATCH> [--dry-run]');
    process.exit(2);
  }

  const modText = await readFile(MOD, 'utf8');
  const cur = modText.match(/^version\s*=\s*"(\d+\.\d+\.\d+)"/m)?.[1];
  if (!cur) {
    console.error('moon.mod 里找不到 version');
    process.exit(1);
  }
  if (cur === next) {
    console.log(JSON.stringify({ schema: 'bump-version@1', from: cur, to: next, changed: [] }, null, 2));
    return;
  }

  const modNext = modText.replace(/^(version\s*=\s*")\d+\.\d+\.\d+(")/m, `$1${next}$2`);
  const readmeText = await readFile(README, 'utf8');
  const readmeNext = readmeText
    .replaceAll(`moon add walkzzz/torch@${cur}`, `moon add walkzzz/torch@${next}`)
    .replaceAll(`\`walkzzz/torch@${cur}\``, `\`walkzzz/torch@${next}\``)
    // README 头部的「版本：`x.y.z`」，release-ready 会校验它与 moon.mod 一致。
    .replaceAll(`版本：\`${cur}\``, `版本：\`${next}\``);

  const changed = [];
  if (modNext !== modText) changed.push('moon.mod');
  if (readmeNext !== readmeText) changed.push('README.mbt.md');
  if (!dry) {
    if (modNext !== modText) await writeFile(MOD, modNext, 'utf8');
    if (readmeNext !== readmeText) await writeFile(README, readmeNext, 'utf8');
  }
  console.log(JSON.stringify({ schema: 'bump-version@1', from: cur, to: next, dryRun: dry, changed }, null, 2));
}

await main();