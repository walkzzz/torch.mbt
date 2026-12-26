#!/usr/bin/env node
// check_deprecated_syntax.mjs — 编译警告里的 `deprecated_syntax` 必须是 0。
//
// 用法：node scripts/check_deprecated_syntax.mjs [--self-test]
//
// 为什么要有这一道：`deprecated_syntax` 的含义是「现在能编，将来不能」。
// `moon check` 退出码 0、`moon test` 全绿、`moon fmt --check` 干净——三条都过，
// 而这些警告一条不少地留在输出里，等编译器收紧语法那天一次性变成编译错误。
//
// 0.1.314 实测：13 条全部是「`fn` may raise error but is not annotated with `raise`」，
// 出在 S156/S157/S158 三轮新写的测试文件里——三轮都没人看警告，因为没人把警告当判据。
// 这正是这一道门要堵的：**警告不是错误，但会让下个版本变成错误。**

import { spawnSync } from 'node:child_process';
import { parseArgs, rejectArgs } from './lib/argv.mjs';

const MARKER = 'deprecated_syntax';

/** 从 `moon check` 的 stdout 里数 `deprecated_syntax` 警告条数。纯函数，self-test 直接用。 */
export function countDeprecated(stdout) {
  return String(stdout ?? '')
    .split(/\r?\n/)
    .filter((line) => line.includes(MARKER)).length;
}

/** 从输出里取出每个警告所在的 `文件:行:列`，用来在失败时点名。纯函数。 */
export function deprecatedSites(stdout) {
  const text = String(stdout ?? '');
  const sites = [];
  const re = /╭─\[\s*([^\]\s]+):(\d+):(\d+)\s*\]/g;
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    if (!lines[i].includes(MARKER)) continue;
    // 往前找最近的 `╭─[ path:line:col ]`
    for (let j = i; j >= 0 && j > i - 20; j -= 1) {
      const m = re.exec(lines[j]);
      if (m) {
        sites.push({ file: m[1], line: Number(m[2]), col: Number(m[3]) });
        break;
      }
      re.lastIndex = 0;
    }
  }
  return sites;
}

async function main() {
  const args = parseArgs(process.argv.slice(2), { flags: ['self-test'] });
  if (!args.ok) rejectArgs('check_deprecated_syntax', args.detail);

  if (args.flags.has('self-test')) {
    const sample = [
      'Warning: [0027]',
      '╭─[ /repo/ops/a.mbt:29:26 ]',
      '│  ╰── Warning (deprecated_syntax): This `fn` may raise error ...',
      '╭─[ /repo/ops/b.mbt:41:26 ]',
      '│  ╰── Warning (deprecated_syntax): This `fn` may raise error ...',
      'Failed with 0 warnings, 0 errors.',
    ].join('\n');
    const clean = ['Warning: [0027]', 'Some other warning', 'Finished.'].join('\n');
    const sites = deprecatedSites(sample);
    const ok =
      countDeprecated(sample) === 2 &&
      countDeprecated(clean) === 0 &&
      sites.length === 2 &&
      sites[0].file.endsWith('ops/a.mbt') &&
      sites[0].line === 29 &&
      sites[1].line === 41;
    console.log(
      JSON.stringify(
        {
          schema: 'deprecated-syntax-gate@1',
          selfTest: true,
          // 这道门只认 `--self-test` 一项，没有第二组能力参数，也就没有混用面。
          // 空数组是**明确声明**「我没有混用面」；字段缺失会被 `check_release_ready`
          // 判成 `mixingUndeclared`——0.1.315–0.1.317 连续三轮 CI 就红在这一处。
          mixingProbes: [],
          count: countDeprecated(sample),
          sites,
          ok,
        },
        null,
        2,
      ),
    );
    if (!ok) process.exit(1);
    return;
  }

  const run = spawnSync('moon', ['check', '--target', 'native'], {
    encoding: 'utf8',
    timeout: 600000,
    maxBuffer: 32 * 1024 * 1024,
  });
  // `moon check` 本身红了是别一道门的事；这里只关心警告，但基础设施失败不能装作零警告。
  const out = `${run.stdout ?? ''}\n${run.stderr ?? ''}`;
  if (run.error || run.status === null) {
    console.log(
      JSON.stringify(
        { schema: 'deprecated-syntax-gate@1', ran: false, problems: ['moon check 未能运行'], ok: false },
        null,
        2,
      ),
    );
    console.error('deprecated-syntax gate 失败：moon check 未能运行');
    process.exit(1);
  }
  const count = countDeprecated(out);
  const sites = deprecatedSites(out);
  const problems = count === 0
    ? []
    : [`${count} 条 deprecated_syntax 警告（现在能编，将来不能）：${sites.map((s) => `${s.file}:${s.line}`).join(', ')}`];
  const ok = problems.length === 0;
  console.log(JSON.stringify({ schema: 'deprecated-syntax-gate@1', count, sites, problems, ok }, null, 2));
  if (!ok) {
    console.error(`deprecated-syntax gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();
