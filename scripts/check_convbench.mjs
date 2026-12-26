#!/usr/bin/env node
// check_convbench.mjs — 模型包推理基准的结构门槛。
//
// 用法：node scripts/check_convbench.mjs convbench-wasm.txt convbench-native.txt
//       node scripts/check_convbench.mjs --self-test
//
// 只看“基准是否真的跑完了三条路径、比率是否是有限正数”，不断言耗时阈值：
// 同一台机器上两次运行的抖动足以让阈值变成噪声源（见 docs/benchmarks.md）。
//
// 为什么改成显式两份：`process.argv.slice(2).filter((a) => !a.startsWith('--'))`
// 既吞掉一切未知命令行开关，也把以 `--` 开头的文件名吞掉，还能收下三份以上输入；
// 而 `readFile` 抛错时进程直接甩 Node 堆栈——**门崩溃了，报告却不存在**，
// CI 里拿 `jq .ok` 的一方读到的是空输出，不是 `ok:false`。

import { readFile } from 'node:fs/promises';
import { mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

const TOOL = 'check_convbench';

export const REQUIRED = [
  'eager conv forward',
  'plain ops, served weights',
  'bundle conv forward',
  'bundle/eager ratio',
  'bundle/plain ratio',
];

export const parseReport = (text) => {
  const out = { ms: {}, ratio: {}, problems: [] };
  for (const line of text.split('\n')) {
    const m = line.match(/^([^:]+):\s*([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)(x?)\s*ms\/iter\s*$/);
    if (m) {
      out.ms[m[1].trim()] = Number(m[2]);
      continue;
    }
    const r = line.match(/^([^:]+):\s*([0-9]+(?:\.[0-9]+)?)x\s*$/);
    if (r) out.ratio[r[1].trim()] = Number(r[2]);
  }
  return out;
};

// 单份报告的检查：读不到也只是一个 problem，不是一次崩溃。
const inspect = (file, label, text, problems) => {
  const parsed = parseReport(text);
  if (text.includes('benchmark failed')) problems.push(`${file}: 基准报告失败`);
  for (const key of REQUIRED) {
    const value = parsed.ms[key] ?? parsed.ratio[key];
    if (value === undefined) {
      problems.push(`${file}: 缺少 ${key}`);
    } else if (!Number.isFinite(value)) {
      problems.push(`${file}: ${key} 不是有限数（${value}）`);
    }
  }
  for (const [key, value] of Object.entries(parsed.ratio)) {
    if (!(value > 0 && value < 100)) problems.push(`${file}: ${key} 越界（${value}）`);
  }
  return { label, ...parsed };
};

/**
 * 纯判定函数（self-test 直接调用，不经命令行）。
 * 返回的对象无论输入多坏都长一个样：总能被 `jq .ok` 读出结论。
 */
export const checkConvbench = async ({ wasmPath, nativePath }) => {
  const problems = [];
  const files = [wasmPath, nativePath];
  const summary = {};

  for (const [i, file] of files.entries()) {
    const label = i === 0 ? 'wasm' : 'native';
    let text;
    try {
      text = await readFile(file, 'utf8');
    } catch (err) {
      const code = err && err.code ? err.code : 'UNKNOWN';
      problems.push(`${file}: 读不到（${code}）`);
      summary[file] = { label, ms: {}, ratio: {}, problems: [`读不到（${code}）`] };
      continue;
    }
    summary[file] = inspect(file, label, text, problems);
  }

  return { schema: 'convbench-gate@1', files, summary, problems, ok: problems.length === 0 };
};

const REPORT = (r) => JSON.stringify(r, null, 2);

const GOOD = (ms) => [
  `eager conv forward: ${ms} ms/iter`,
  `plain ops, served weights: ${ms} ms/iter`,
  `bundle conv forward: ${ms} ms/iter`,
  'bundle/eager ratio: 2.5x',
  'bundle/plain ratio: 2.4x',
  '',
].join('\n');

const SELF_TEST = async () => {
  const dir = await mkdtemp(join(tmpdir(), 'convbench-selftest-'));
  const wasm = join(dir, 'wasm.txt');
  const native = join(dir, 'native.txt');
  const broken = join(dir, 'native-broken.txt');
  const failed = join(dir, 'native-failed.txt');
  const zero = join(dir, 'native-zero.txt');

  await writeFile(wasm, GOOD('1.20'), 'utf8');
  await writeFile(native, GOOD('0.48'), 'utf8');
  await writeFile(broken, GOOD('0.48').replace(/^bundle\/plain ratio.*$/m, ''), 'utf8');
  await writeFile(failed, `${GOOD('0.48')}benchmark failed\n`, 'utf8');
  await writeFile(zero, GOOD('0.48').replace('bundle/eager ratio: 2.5x', 'bundle/eager ratio: 0x'), 'utf8');

  const clean = await checkConvbench({ wasmPath: wasm, nativePath: native });
  const missingKey = await checkConvbench({ wasmPath: wasm, nativePath: broken });
  const failedMark = await checkConvbench({ wasmPath: wasm, nativePath: failed });
  const zeroRatio = await checkConvbench({ wasmPath: wasm, nativePath: zero });

  // 读不到文件：必须仍然是一份报告，而不是一次抛出。
  let absentCaught = false;
  let absentThrew = false;
  let absentReport = null;
  try {
    absentReport = await checkConvbench({
      wasmPath: join(dir, 'nope-wasm.txt'),
      nativePath: join(dir, 'nope-native.txt'),
    });
    absentCaught =
      absentReport.ok === false &&
      absentReport.problems.filter((p) => p.includes('读不到（ENOENT）')).length === 2;
  } catch {
    absentThrew = true;
  }

  return {
    schema: 'convbench-gate-selftest@1',
    mixingProbes: [['probe.txt']],
    cleanPass: clean.ok === true,
    missingKeyCaught: missingKey.ok === false && missingKey.problems.some((p) => p.includes('缺少 bundle/plain ratio')),
    failedMarkCaught: failedMark.ok === false && failedMark.problems.some((p) => p.includes('基准报告失败')),
    zeroRatioCaught: zeroRatio.ok === false && zeroRatio.problems.some((p) => p.includes('越界')),
    absentCaught,
    absentNoThrow: absentThrew === false,
    absentOkField: absentReport ? absentReport.ok : null,
  };
};

// 子进程断言：只在非子进程时跑，避免 `--self-test` 无限递归 spawn。
const CHILD = process.env.CONVBENCH_SELFTEST_CHILD === '1';

const probeChild = async (args) => {
  const { spawnSync } = await import('node:child_process');
  const res = spawnSync(process.execPath, [fileURLToPath(import.meta.url), ...args], {
    encoding: 'utf8',
    env: { ...process.env, CONVBENCH_SELFTEST_CHILD: '1' },
  });
  return { rc: res.status, out: `${res.stdout ?? ''}${res.stderr ?? ''}` };
};

const main = async () => {
  const args = parseArgs(process.argv.slice(2), {
    flags: ['self-test'],
    positional: 2,
  });
  if (!args.ok) rejectArgs(TOOL, args.detail);

  // 注意顺序：`--self-test` 不带位置参数，必须先放过它再要求两份输入。
  if (!args.flags.has('self-test') && args.positional.length !== 2) {
    rejectArgs(
      TOOL,
      `需要恰好两个位置参数（wasm 输出、native 输出），收到 ${args.positional.length} 个`,
    );
  }

  if (args.flags.has('self-test')) {
    rejectSelfTestMixing(TOOL, args);
    const base = await SELF_TEST();
    const argv = {};
    if (!CHILD) {
      const tgas = await probeChild(['--tgas', 'a.txt', 'b.txt']);
      argv.unknown = tgas.rc;
      argv.unknownMsg = tgas.out.includes('unknown argument --tgas');
      argv.oneFile = (await probeChild(['a.txt'])).rc;
      argv.threeFiles = (await probeChild(['a.txt', 'b.txt', 'c.txt'])).rc;
      argv.help = (await probeChild(['--help'])).rc;
      // S141：`a.txt b.txt --self-test` 曾经 rc=0——两份输入一个都没被读，退出码却说通过。
      argv.mixedWithSelfTest = (await probeChild(['a.txt', 'b.txt', '--self-test'])).rc;
    }
    // 五条子进程断言：rc 必须是 1，且 --tgas 那条还得说对是哪个参数错了。
    const argvOk = CHILD
      ? true
      : argv.unknown === 1 &&
        argv.unknownMsg === true &&
        argv.oneFile === 1 &&
        argv.threeFiles === 1 &&
        argv.help === 1 &&
        argv.mixedWithSelfTest === 1;
    const ok =
      Object.entries(base)
        // `schema` 是字符串、`absentOkField` 是诊断值、`mixingProbes` 是声明数组——
        // 三者都不是「过/不过」的布尔，`every(v === true)` 会把它们判成失败。
        .filter(([k]) => k !== 'schema' && k !== 'absentOkField' && k !== 'mixingProbes')
        .every(([, v]) => v === true) && argvOk;
    console.log(REPORT({ ...base, argv, argvOk, ok }));
    process.exit(ok ? 0 : 1);
  }

  const result = await checkConvbench({
    wasmPath: args.positional[0],
    nativePath: args.positional[1],
  });
  console.log(REPORT(result));
  if (!result.ok) {
    console.error(`convbench gate 失败：\n - ${result.problems.join('\n - ')}`);
    process.exit(1);
  }
};

main();
