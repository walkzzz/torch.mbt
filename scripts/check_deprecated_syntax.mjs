#!/usr/bin/env node
// check_deprecated_syntax.mjs — `moon check --deny-warn` 的警告必须是 0。
//
// 用法：node scripts/check_deprecated_syntax.mjs [--self-test]
//
// 为什么要有这一道：警告的含义是「现在能编，将来不能」。`moon check` 退出码 0、
// `moon test` 全绿、`moon fmt --check` 干净——三条都过，而这些警告一条不少地留在
// 输出里，等编译器收紧那天一次性变成编译错误。CI 跑的是
// `moon check --deny-warn --target <t>`：警告在 CI 就是错误，在本地不是。
//
// 0.1.314 实测：13 条全部是「`fn` may raise error but is not annotated with `raise`」，
// 出在 S156/S157/S158 三轮新写的测试文件里——三轮都没人看警告，因为没人把警告当判据。
//
// 0.1.322 修正：这道门原本只数 `deprecated_syntax` 这一个**类别名**，而 S166 新写的
// 测试文件里有 `deprecated`（`not(expr)` → `!expr`）和 `unused_value`（循环变量没用），
// 门全绿、`--deny-warn` 四个目标全红。**门名承诺的是「警告」，实现兑现的是一类警告的
// 名字**——判据小于承诺，就等于没有判据。现在改成数全部 `Warning (<kind>)`，
// 与 CI 的 `--deny-warn` 用同一把尺。

import { spawnSync } from 'node:child_process';
import { parseArgs, rejectArgs } from './lib/argv.mjs';

const WARNING_RE = /Warning \(([a-z_]+)\)/g;
const WARNING_KIND_RE = /Warning \(([a-z_]+)\)/;

/** 从 `moon check --deny-warn` 的输出里数全部警告。纯函数，self-test 直接用。 */
export function countWarnings(stdout) {
  const text = String(stdout ?? '');
  const seen = new Set();
  let count = 0;
  for (const line of text.split(/\r?\n/)) {
    WARNING_RE.lastIndex = 0;
    if (WARNING_RE.test(line)) {
      count += 1;
      seen.add(line.match(WARNING_KIND_RE)[1]);
    }
  }
  return { count, kinds: [...seen].sort() };
}

/** 兼容旧名：只数 `deprecated_syntax` 一类。保留是因为 self-test 仍要钉住这一类。 */
export function countDeprecated(stdout) {
  return String(stdout ?? '')
    .split(/\r?\n/)
    .filter((line) => line.includes('deprecated_syntax')).length;
}

/** 从输出里取出每个警告所在的 `文件:行:列`，用来在失败时点名。纯函数。 */
export function deprecatedSites(stdout) {
  const text = String(stdout ?? '');
  const sites = [];
  const re = /╭─\[\s*([^\]\s]+):(\d+):(\d+)\s*\]/g;
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    WARNING_RE.lastIndex = 0;
    if (!WARNING_RE.test(lines[i])) continue;
    // 往前找最近的 `╭─[ path:line:col ]`
    for (let j = i; j >= 0 && j > i - 20; j -= 1) {
      re.lastIndex = 0;
      const m = re.exec(lines[j]);
      if (m) {
        sites.push({ file: m[1], line: Number(m[2]), col: Number(m[3]) });
        break;
      }
    }
  }
  return sites;
}

async function main() {
  const args = parseArgs(process.argv.slice(2), { flags: ['self-test'] });
  if (!args.ok) rejectArgs('check_deprecated_syntax', args.detail);

  if (args.flags.has('self-test')) {
    const sample = [
      'Error: [0020]',
      '╭─[ /repo/ops/a.mbt:29:26 ]',
      '│  ╰── Error Warning (deprecated): Use !expr instead',
      'Error: [0027]',
      '╭─[ /repo/ops/b.mbt:41:26 ]',
      '│  ╰── Warning (deprecated_syntax): This `fn` may raise error ...',
      'Error: [0002]',
      '╭─[ /repo/ops/c.mbt:12:11 ]',
      '│  ╰── Error Warning (unused_value): Unused variable \'i\'',
      'Failed with 0 warnings, 3 errors.',
    ].join('\n');
    const clean = ['Warning: [0027]', 'Some other output', 'Finished.'].join('\n');
    const tally = countWarnings(sample);
    const sites = deprecatedSites(sample);
    const ok =
      tally.count === 3 &&
      tally.kinds.join(',') === 'deprecated,deprecated_syntax,unused_value' &&
      countWarnings(clean).count === 0 &&
      countDeprecated(sample) === 1 &&
      sites.length === 3 &&
      sites[0].file.endsWith('ops/a.mbt') &&
      sites[0].line === 29 &&
      sites[2].line === 12;
    console.log(
      JSON.stringify(
        {
          schema: 'no-compile-warnings-gate@2',
          selfTest: true,
          // 这道门只认 `--self-test` 一项，没有第二组能力参数，也就没有混用面。
          // 空数组是**明确声明**「我没有混用面」；字段缺失会被 `check_release_ready`
          // 判成 `mixingUndeclared`——0.1.315–0.1.317 连续三轮 CI 就红在这一处。
          mixingProbes: [],
          count: tally.count,
          kinds: tally.kinds,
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

  // 与 CI 完全一致的判据：CI 就是 `moon check --deny-warn --target <t>`。
  const run = spawnSync('moon', ['check', '--deny-warn', '--target', 'native'], {
    encoding: 'utf8',
    timeout: 600000,
    maxBuffer: 32 * 1024 * 1024,
  });
  // `moon check` 本身红了是别一道门的事；这里只关心警告，但基础设施失败不能装作零警告。
  const out = `${run.stdout ?? ''}\n${run.stderr ?? ''}`;
  if (run.error || run.status === null) {
    console.log(
      JSON.stringify(
        { schema: 'no-compile-warnings-gate@2', ran: false, problems: ['moon check 未能运行'], ok: false },
        null,
        2,
      ),
    );
    console.error('compile-warning gate 失败：moon check 未能运行');
    process.exit(1);
  }
  const tally = countWarnings(out);
  const sites = deprecatedSites(out);
  const problems = [];
  if (tally.count > 0) {
    const where = sites.map((s) => `${s.file}:${s.line}`).join(', ');
    problems.push(
      `${tally.count} 条编译警告（类别 ${tally.kinds.join('/')}；CI 的 --deny-warn 会把它们当错误）：${where}`,
    );
  }
  // 零警告但 `moon check` 仍然非零退出：那说明有编译错误，也不能算通过。
  if (tally.count === 0 && run.status !== 0) {
    problems.push(`moon check --deny-warn 退出码 ${run.status}`);
  }
  const ok = problems.length === 0;
  console.log(
    JSON.stringify({ schema: 'no-compile-warnings-gate@2', count: tally.count, kinds: tally.kinds, sites, problems, ok }, null, 2),
  );
  if (!ok) {
    console.error(`compile-warning gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();
