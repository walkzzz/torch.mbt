#!/usr/bin/env node
// check_errors.mjs — 「错误信息速查」与源码之间的双向绑定。
//
// 用法：node scripts/check_errors.mjs [--self-test] [--since=<ref>] [--no-reverse]
//
// 读者按报错搜索时，文档必须是可信的入口。两个方向各有一条失效路径：
//
//   1. 正向（文档 → 源码）：消息被改写而文档没跟着改，这一页就从「速查」变成「误导」，
//      而且不会有任何测试失败。
//   2. 反向（源码 → 文档）：新增一条错误消息、没人把它写进速查，读者搜不到——同样
//      不会有任何测试失败。
//
// 反向只校验**本次改动新增**的消息，不是全量覆盖：`docs/errors.md` 是「最常见文案」
// 的精选表，162 条消息里只收 20 条是有意的取舍。拿它当全量清单要求，会把速查变成
// 抄写工作，而不是让新消息被发现。历史文案不在 diff 里，因此不会被追溯。

import { readFile, access } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';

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

// 一条消息在文档里可能只写静态前缀（带插值的部分无法逐字匹配），所以太短的片段
// 不足以证明「文档记过这件事」，会误放行。
const MIN_PREFIX = 12;

// 包外写 `raise @core.InvalidArgument(...)`，`core/` 内部写不带限定的
// `raise InvalidArgument(...)`——两种都要认，否则换到 core 里加消息就漏检了。
const RAISE = /\braise\s+(?:@[A-Za-z0-9_/]+\.[A-Za-z0-9_]+|[A-Z][A-Za-z0-9_]*)\s*\(/;

/** 从 `git diff` 输出里取新增 `raise` 语句携带的消息字面量（去掉插值部分）。 */
export function messagesInAddedLines(diff) {
  const found = [];
  const lines = diff.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line.startsWith('+') || line.startsWith('+++')) continue;
    if (!RAISE.test(line.slice(1))) continue;
    // `raise` 常常换行写消息，所以把紧随其后的新增行也算进这条语句。
    let text = line.slice(1);
    for (let j = i + 1; j < Math.min(i + 5, lines.length); j++) {
      if (!lines[j].startsWith('+')) break;
      text += `\n${lines[j].slice(1)}`;
    }
    for (const m of text.matchAll(/"((?:[^"\\]|\\.)*)"/g)) {
      const prefix = m[1].split('\\{')[0].replace(/\\"/g, '"').trim();
      if (prefix.length >= MIN_PREFIX) found.push(prefix);
    }
  }
  return [...new Set(found)];
}

async function exists(path) {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

function git(args) {
  return execFileSync('git', args, {
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
}

/**
 * 比较基线：显式 `--since` > `ERRORS_GATE_BASE` > PR 目标分支 > `origin/main` > `main` > `HEAD`。
 * 全部不可用时返回 null，由调用方报错——门禁宁可红，也不能静默跳过。
 */
export function resolveBase(explicit) {
  if (explicit) return explicit;
  if (process.env.ERRORS_GATE_BASE) return process.env.ERRORS_GATE_BASE;
  const candidates = [];
  if (process.env.GITHUB_BASE_REF) {
    candidates.push(`origin/${process.env.GITHUB_BASE_REF}`, process.env.GITHUB_BASE_REF);
  }
  candidates.push('origin/main', 'main', 'HEAD');
  for (const candidate of candidates) {
    try {
      git(['rev-parse', '--verify', '--quiet', `${candidate}^{commit}`]);
      return candidate;
    } catch {
      // 换下一个候选。
    }
  }
  return null;
}

async function selfTest() {
  const sample =
    '| `needs at least one axis` | 条件 | 处理 | `ops/topk.mbt` |\n| 普通行 | x | y | z |\n';
  const parsed = rows(sample);
  const rowsOk =
    parsed.length === 1 &&
    parsed[0].message === 'needs at least one axis' &&
    parsed[0].path === 'ops/topk.mbt';
  // 单行 raise、多行 raise、插值、删除行、非 raise 行，各自只该产生预期结果。
  const diff = [
    '+      raise @core.InvalidArgument("layernorm needs a non-empty batch")',
    '+    raise @core.ShapeMismatch(',
    '+      "einsum label \\{name} is unknown to both operands",',
    '+    )',
    '+      raise InvalidArgument("bmm needs at least one batch entry")',
    '-      raise @core.InvalidArgument("this one was removed")',
    '+  let note = "not an error message at all, just a local string"',
  ].join('\n');
  const messages = messagesInAddedLines(diff);
  const reverseOk =
    messages.includes('layernorm needs a non-empty batch') &&
    messages.includes('einsum label') &&
    messages.includes('bmm needs at least one batch entry') &&
    !messages.includes('this one was removed') &&
    !messages.includes('not an error message at all, just a local string');
  const ok = rowsOk && reverseOk;
  console.log(
    JSON.stringify(
      { schema: 'errors-gate@2', selfTest: true, parsed, messages, ok },
      null,
      2,
    ),
  );
  return ok;
}

async function main() {
  const argv = process.argv.slice(2);
  if (argv.includes('--self-test')) {
    const ok = await selfTest();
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

  let reverse = { base: null, checked: 0, ok: true };
  const sinceArg = argv.find((a) => a.startsWith('--since='));
  if (!argv.includes('--no-reverse')) {
    const base = resolveBase(sinceArg ? sinceArg.slice('--since='.length) : '');
    if (!base) {
      problems.push(
        '无法解析 diff 基线（试过 --since、ERRORS_GATE_BASE、origin/main、main、HEAD）；' +
          '浅克隆下需要 fetch-depth: 0，或显式传 --since=<ref>',
      );
      reverse = { base: null, checked: 0, ok: false };
    } else {
      const diff = git(['diff', '--unified=0', base, '--', '*.mbt']);
      const messages = messagesInAddedLines(diff);
      for (const message of messages) {
        if (!doc.includes(message)) {
          problems.push(
            `新增的错误消息没有写进 docs/errors.md：「${message}」（基线 ${base}）`,
          );
        }
      }
      reverse = { base, checked: messages.length, ok: messages.every((m) => doc.includes(m)) };
    }
  } else {
    reverse = { base: null, checked: 0, ok: true, skipped: true };
  }

  const ok = problems.length === 0;
  console.log(
    JSON.stringify(
      {
        schema: 'errors-gate@2',
        messages: parsed.length,
        reverse,
        problems,
        ok,
      },
      null,
      2,
    ),
  );
  if (!ok) {
    console.error(`errors gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();
