#!/usr/bin/env node
// check_release_ready.mjs — 发布前元数据与仓库卫生检查。
//
// 用法：
//   node scripts/check_release_ready.mjs            # 检查工作区
//   node scripts/check_release_ready.mjs --tag v0.1.1   # 额外校验 git tag 与 moon.mod 版本一致
//   node scripts/check_release_ready.mjs --version 0.1.1  # 校验 moon.mod 版本等于给定值
//   node scripts/check_release_ready.mjs --self-test    # 解析器与命令行契约自检
//
// 未知参数（含 `--tag` 拼错、缺值）一律拒绝并退出 1：门禁不能因为一个拼写错误就少做一道检查。
//
// 退出码：全部通过 0；任一检查失败 1。输出为一行 JSON（schema=release-ready@1）。

import { readFile, stat } from 'node:fs/promises';
import { readdir } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import path from 'node:path';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');

const read = (rel) => readFile(path.join(ROOT, rel), 'utf8');
const exists = async (rel) => {
  try {
    await stat(path.join(ROOT, rel));
    return true;
  } catch {
    return false;
  }
};

/// 去掉行内 `//` 注释，但不误伤字符串里的 `https://`。
const stripComment = (line) => {
  let inQuote = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') inQuote = !inQuote;
    else if (!inQuote && ch === '/' && line[i + 1] === '/') return line.slice(0, i);
  }
  return line;
};

/// 极简 moon.mod 解析：只取本仓库用到的 `key = value` 与字符串数组，避免引入依赖。
/// 支持跨行数组（`keywords = [` … `]`）与行内 `//` 注释。
export function parseMoonMod(text) {
  const out = {};
  const lines = text.split(/\r?\n/).map((l) => stripComment(l).trim());

  for (let i = 0; i < lines.length; i += 1) {
    const m = lines[i].match(/^([A-Za-z_][\w-]*)\s*=\s*(.*)$/);
    if (!m) continue;
    const [, key, head] = m;

    if (head.startsWith('"') && head.endsWith('"') && head.length >= 2) {
      out[key] = head.slice(1, -1);
      continue;
    }

    if (head.startsWith('[')) {
      // 把跨行数组拼成一行再切逗号；未闭合则一路吞到 `]`。
      let joined = head;
      while (!joined.includes(']') && i + 1 < lines.length) {
        i += 1;
        joined += ` ${lines[i]}`;
      }
      const inner = joined.slice(joined.indexOf('[') + 1, joined.lastIndexOf(']'));
      out[key] = inner
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
        .map((s) => s.replace(/^"|"$/g, ''));
      continue;
    }

    if (head !== '') out[key] = head;
  }
  return out;
}

const MEDIA = /\.(png|jpe?g|gif|webp|bmp|tiff?|mp4|mov|pdf|zip|7z|tar|gz)$/i;

// 本地缓存目录（编辑器附件、会话产物等）常被 .gitignore / .git/info/exclude 排除，
// 永远不会进仓库；把它们算作「仓库含二进制素材」是假红（真实案例：.openseek/ 下的
// 附件缓存把一个 zip 报成违规）。这里用 git 自己的忽略规则判定，git 不可用时退回原行为。
const ignoredDirs = async (dirs) => {
  if (dirs.length === 0) return new Set();
  try {
    const { execFileSync } = await import('node:child_process');
    const out = execFileSync('git', ['check-ignore', '--stdin'], {
      cwd: ROOT,
      input: dirs.join('\n'),
      encoding: 'utf8',
      stdio: ['pipe', 'pipe', 'ignore'],
    });
    return new Set(out.split('\n').map((s) => s.trim()).filter(Boolean));
  } catch (e) {
    // git check-ignore 在「没有任何路径被忽略」时以 1 退出，属正常情况。
    if (e?.stdout) return new Set(String(e.stdout).split('\n').map((s) => s.trim()).filter(Boolean));
    return new Set();
  }
};

const PRUNE = new Set(['.git', '_build', '.mooncakes', 'node_modules']);

async function listDirs(dir, acc = []) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    if (!entry.isDirectory() || PRUNE.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    acc.push(full);
    await listDirs(full, acc);
  }
  return acc;
}

async function walk(dir, acc = [], ignored = new Set()) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    if (PRUNE.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (ignored.has(path.relative(ROOT, full).split(path.sep).join('/'))) continue;
      await walk(full, acc, ignored);
    } else {
      acc.push(full);
    }
  }
  return acc;
}

/**
 * 解析命令行。只认 `--tag <值>` 与 `--version <值>`；未知参数与缺值都返回 `{ok:false}`。
 *
 * 为什么不「忽略不认识的东西」：`--tags`、`--tga`、`--version` 这三个拼写都会被旧实现静默吞掉，
 * 而 `--tag` 是 G4 里唯一核对 git tag 与 `moon.mod` 的一步——少做一道检查、报告仍是
 * `"ok": true, "tag": null`，没有人会去读那个 null。
 */
export function parseArgs(argv) {
  const out = { ok: true, tag: null, version: null };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--tag' || arg === '--version') {
      const value = argv[i + 1];
      if (value === undefined || value.startsWith('--')) {
        return { ok: false, detail: `${arg} 缺少取值（用法：${arg} <值>）` };
      }
      out[arg === '--tag' ? 'tag' : 'version'] = value;
      i += 1;
    } else if (arg.startsWith('--')) {
      return {
        ok: false,
        detail: `unknown argument ${arg}（只认 --tag <值> / --version <值> / --self-test）`,
      };
    } else {
      return { ok: false, detail: `unexpected positional argument ${arg}` };
    }
  }
  return out;
}

async function checkTag(tag) {
  const mod = parseMoonMod(await read('moon.mod'));
  const expected = `v${mod.version}`;
  return tag === expected
    ? { ok: true, tag, version: mod.version }
    : { ok: false, detail: `tag ${tag} != v${mod.version}` };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!args.ok) {
    console.log(
      JSON.stringify({ schema: 'release-ready@1', ok: false, problems: [args.detail] }, null, 2),
    );
    console.error(`release-ready 参数错误：${args.detail}`);
    process.exit(1);
  }
  const tag = args.tag;

  const problems = [];
  const facts = {};

  if ((await exists('moon.mod')) === false) {
    problems.push('moon.mod 不存在');
  }
  const mod = parseMoonMod(await read('moon.mod'));
  facts.name = mod.name;
  facts.version = mod.version;

  if (mod.name !== 'walkzzz/torch') problems.push(`moon.mod name=${mod.name}，期望 walkzzz/torch`);
  if (!/^\d+\.\d+\.\d+$/.test(mod.version ?? '')) problems.push(`moon.mod version=${mod.version} 不是 MAJOR.MINOR.PATCH`);
  if (args.version && args.version !== mod.version) {
    problems.push(`--version ${args.version} 与 moon.mod ${mod.version} 不一致`);
  }
  facts.expectedVersion = args.version ?? null;
  if (mod.license !== 'Apache-2.0') problems.push(`moon.mod license=${mod.license}，期望 Apache-2.0`);
  if (mod.preferred_target !== 'wasm') problems.push(`moon.mod preferred_target=${mod.preferred_target}，期望 wasm`);
  if (mod.repository !== 'https://github.com/walkzzz/torch.mbt') {
    problems.push(`moon.mod repository=${mod.repository}，与仓库地址不一致`);
  }
  if (!mod.readme) problems.push('moon.mod 缺少 readme');
  else if (!(await exists(mod.readme))) problems.push(`readme ${mod.readme} 不存在`);
  if (!Array.isArray(mod.keywords) || mod.keywords.length === 0) problems.push('moon.mod 缺少 keywords');
  if (!mod.description || mod.description.length < 10) problems.push('moon.mod description 过短');

  // LICENSE：GitHub/licensee 只认从第 0 字节开始的标准 Apache-2.0 文本。
  const license = await read('LICENSE').catch(() => '');
  if (!license.startsWith('                                 Apache License')) {
    problems.push('LICENSE 首行不是 Apache License（前导空行会让 GitHub 识别不到许可证）');
  }
  for (const marker of ['Version 2.0, January 2004', 'END OF TERMS AND CONDITIONS', 'APPENDIX']) {
    if (!license.includes(marker)) problems.push(`LICENSE 缺少 “${marker}”`);
  }

  const notice = await read('NOTICE').catch(() => '');
  if (!notice) problems.push('NOTICE 缺失');
  else {
    if (!notice.includes('Copyright')) problems.push('NOTICE 缺少 Copyright 行');
    if (!notice.includes(mod.name)) problems.push('NOTICE 未写明模块名');
    if (!notice.includes('Apache License, Version 2.0')) problems.push('NOTICE 未声明 Apache-2.0');
  }

  const readme = await read(mod.readme).catch(() => '');
  if (readme && !readme.includes(`moon add ${mod.name}@${mod.version}`)) {
    problems.push(`README 未出现安装命令 moon add ${mod.name}@${mod.version}`);
  }
  // README 头部的“版本：`x.y.z`”也必须跟着走，否则读者会被旧版本号误导。
  const readmeVersion = readme.match(/版本：`(\d+\.\d+\.\d+)`/)?.[1];
  if (readmeVersion && readmeVersion !== mod.version) {
    problems.push(`README 标注版本 ${readmeVersion} 与 moon.mod ${mod.version} 不一致`);
  }
  if (readme && !readme.includes('.github/workflows/ci.yml')) {
    problems.push('README 未提及 CI 工作流（docs/ci.md 与 ci.yml 应可被读者发现）');
  }
  // 变更日志必须已经记下本次版本，否则读者看到的最后一版永远是旧的。
  const changelog = await read('CHANGELOG.md').catch(() => '');
  if (!changelog) problems.push('CHANGELOG.md 缺失');
  else if (!changelog.includes('## [' + mod.version + ']')) {
    problems.push('CHANGELOG.md 未记录当前版本 ' + mod.version);
  }
  // 包根导出的 VERSION 常量是消费者唯一能在运行时读到的版本号；它曾经一路停在 0.1.0，
  // 而 moon.mod 已经走到 0.1.12x，调用方拿到的版本与实际发布的模块不是同一份。
  const rootModule = await read('torch.mbt').catch(() => '');
  const exportedVersion = rootModule.match(/pub const VERSION\s*:\s*String\s*=\s*"(\d+\.\d+\.\d+)"/)?.[1];
  if (!exportedVersion) {
    problems.push('torch.mbt 缺少 pub const VERSION');
  } else {
    facts.exportedVersion = exportedVersion;
    if (exportedVersion !== mod.version) {
      problems.push(`torch.mbt VERSION=${exportedVersion} 与 moon.mod ${mod.version} 不一致`);
    }
  }
  // `pkg.generated.mbti` 是 `moon info` 的产物，CI 的 quality gate 会跑 `moon info`
  // 再 `git diff --exit-code -- '*.mbti'`。版本号改动后若忘了重生成，本地一切检查都过、
  // 推上去才在 CI 挂掉（v0.1.140 就是这样挂的），因此在这里提前一比。
  const mbti = await read('pkg.generated.mbti').catch(() => '');
  const mbtiVersion = mbti.match(/pub const VERSION\s*:\s*String\s*=\s*"(\d+\.\d+\.\d+)"/)?.[1];
  if (mbti) {
    if (!mbtiVersion) {
      problems.push('pkg.generated.mbti 缺少 VERSION，请运行 moon info');
    } else {
      facts.mbtiVersion = mbtiVersion;
      if (mbtiVersion !== mod.version) {
        problems.push(
          `pkg.generated.mbti VERSION=${mbtiVersion} 与 moon.mod ${mod.version} 不一致，请运行 moon info 后提交`,
        );
      }
    }
  }
  const DOCS = ['docs/usage.md', 'docs/architecture.md', 'docs/benchmarks.md', 'docs/acceptance.md', 'docs/ci.md', 'docs/roadmap.md', 'docs/formal.md', 'docs/perf-commitment.md'];
  for (const rel of DOCS) {
    if (!(await exists(rel))) problems.push(`文档 ${rel} 缺失`);
  }
  // 文档里若写了「版本：`x.y.z`」，同样必须与 moon.mod 一致。usage.md 曾一路停在 0.1.43
  // 而 README 已经到 0.1.10x，读者按文档装到的版本和文档描述的 API 不是同一份。
  const docVersions = [];
  for (const rel of DOCS) {
    const text = await read(rel).catch(() => '');
    const m = text.match(/版本：`(\d+\.\d+\.\d+)`/);
    if (!m) continue;
    docVersions.push({ file: rel, version: m[1] });
    if (m[1] !== mod.version) {
      problems.push(`${rel} 标注版本 ${m[1]} 与 moon.mod ${mod.version} 不一致`);
    }
  }
  facts.docVersions = docVersions;

  // 仓库卫生：源码树里不允许带二进制素材（这类文件曾被误打进发布包）。
  // 先排除 git 忽略的本地缓存目录，再判定——只看会进仓库的东西。
  const dirRels = (await listDirs(ROOT)).map((d) => path.relative(ROOT, d).split(path.sep).join('/'));
  const ignored = await ignoredDirs(dirRels);
  const stray = [];
  for (const file of await walk(ROOT, [], ignored)) {
    const rel = path.relative(ROOT, file).split(path.sep).join('/');
    if (MEDIA.test(rel)) stray.push(rel);
  }
  if (stray.length > 0) problems.push(`仓库含二进制素材：${stray.join(', ')}`);
  facts.strayMedia = stray.length;
  facts.ignoredDirs = ignored.size;

  if (tag) {
    const r = await checkTag(tag);
    facts.tag = tag;
    if (!r.ok) problems.push(r.detail);
  }
  // 没传 `--tag` 时把「tag 这一步没做」写进报告，而不是留一个 `tag: null` 让人猜。
  facts.tagChecked = Boolean(tag);

  const result = { schema: 'release-ready@1', ok: problems.length === 0, module: mod.name, version: mod.version, tag, problems, ...facts };
  console.log(JSON.stringify(result, null, 2));
  if (problems.length > 0) {
    console.error(`release-ready 检查失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

if (process.argv.includes('--self-test')) {
  const good = parseMoonMod('name = "walkzzz/torch"\nversion = "0.1.1"\nlicense = "Apache-2.0"\n');
  const bad = parseMoonMod('version = "0.1"\nlicense = "MIT"\n');
  const multiline = parseMoonMod(
    [
      'name = "walkzzz/torch"',
      'repository = "https://github.com/walkzzz/torch.mbt" // 仓库地址',
      'keywords = [',
      '  "torch", // 主关键词',
      '  "wasm",',
      ']',
      'preferred_target = "wasm"',
      '',
    ].join('\n'),
  );
  // 命令行契约：`--tag` 拼错时门禁不能当没写过这个参数。
  // 只认 `--tag <v>` / `--version <v>`，其余参数与缺值都必须非 0，并指名是哪一个。
  const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
  const cli = (args) => spawnSync(process.execPath, [SELF, ...args], { encoding: 'utf8' });
  const typo = cli(['--tga', 'v0.0.1']);
  const missingValue = cli(['--tag']);
  const wrongVersion = cli(['--version', '0.0.1']);
  const typoText = `${typo.stdout}${typo.stderr}`;
  const missingText = `${missingValue.stdout}${missingValue.stderr}`;
  const wrongText = `${wrongVersion.stdout}${wrongVersion.stderr}`;
  const argsOk =
    typo.status !== 0 &&
    /unknown argument --tga/.test(typoText) &&
    missingValue.status !== 0 &&
    /--tag/.test(missingText) &&
    wrongVersion.status !== 0 &&
    /moon\.mod/.test(wrongText);
  const ok =
    good.version === '0.1.1' &&
    good.license === 'Apache-2.0' &&
    bad.license === 'MIT' &&
    Array.isArray(multiline.keywords) &&
    multiline.keywords.join(',') === 'torch,wasm' &&
    multiline.repository === 'https://github.com/walkzzz/torch.mbt' &&
    multiline.preferred_target === 'wasm' &&
    argsOk;
  console.log(
    JSON.stringify(
      {
        schema: 'release-ready-selftest@1',
        good,
        bad,
        multiline,
        args: {
          typo: { rc: typo.status, text: typoText.trim().split('\n').slice(-1)[0] ?? '' },
          missingValue: { rc: missingValue.status, text: missingText.trim().split('\n').slice(-1)[0] ?? '' },
          wrongVersion: { rc: wrongVersion.status, text: wrongText.trim().split('\n').slice(-1)[0] ?? '' },
        },
        argsOk,
        ok,
      },
      null,
      2,
    ),
  );
  if (!ok) process.exit(1);
} else {
  await main();
}