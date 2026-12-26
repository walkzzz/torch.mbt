#!/usr/bin/env node
// check_bench.mjs — 基准输出的结构与完备性门槛。
//
// 用法：
//   moon run --release cmd/bench > bench-wasm.txt 2>&1
//   node scripts/check_bench.mjs bench-wasm.txt [--min-metrics=15] [--summary=path]
//   node scripts/check_bench.mjs --self-test
//
// 只看“基准是否真的跑全了”：失败的条目、缺失的度量数、缺失的关键场景都会失败。
// 不断言耗时阈值（不同 runner 抖动很大），耗时只进 step summary 供人看。
//
// 输出：一行 JSON（schema=bench-gate@1）+ 可选 markdown 表（--summary=path）。

import { readFile, writeFile } from 'node:fs/promises';
import { mkdtempSync, writeFileSync, existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

// 基准打印的是 `name: 3.74 ms/iter`；wasm 运行时的 stdout 偶发把相邻两行合并成
// 一行，所以按 `ms/iter` 切块再从块尾取 `label: value`，不做整行匹配。
export const parseMetrics = (text) => {
  const chunks = text.split('ms/iter');
  const metrics = [];
  for (const chunk of chunks.slice(0, -1)) {
    const m = chunk.match(/([^\n]*?):\s*([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)\s*$/);
    if (!m) continue;
    metrics.push({ name: m[1].trim(), ms: Number(m[2]) });
  }
  const failed = [...text.matchAll(/^([^\n]*?):\s*failed\s*$/gm)].map((m) => m[1].trim());
  return { metrics, failed };
};

export const REQUIRED = ['matmul', 'MLP 784-128-10 train step', 'conv2d', 'softmax', 'IR execute', 'epoch, batch 64'];

const SPEC = { flags: ['self-test'], values: ['min-metrics', 'summary'], positional: 1 };

/**
 * 判定本体，抽成纯函数好让 self-test 在临时目录里跑。
 *
 * `summaryPath` 必须是调用方给的完整字符串。旧实现用 `summaryArg.split('=')[1]`，
 * 路径里只要再出现一个 `=`（`--summary=out/a=b.md`）就会被截到 `out/a`：表写到了别处，
 * 报告照绿，而人去 `a=b.md` 找不到表。
 */
export const checkBench = async ({ file, minMetrics, summaryPath }) => {
  const text = await readFile(file, 'utf8');
  const { metrics, failed } = parseMetrics(text);

  const problems = [];
  if (failed.length > 0) problems.push(`基准条目失败：${failed.join(', ')}`);
  if (metrics.length < minMetrics) {
    problems.push(`只解析到 ${metrics.length} 条度量，期望至少 ${minMetrics} 条`);
  }
  for (const key of REQUIRED) {
    if (!metrics.some((m) => m.name.includes(key))) problems.push(`缺少关键度量：${key}`);
  }

  const ok = problems.length === 0;
  if (summaryPath) {
    const lines = ['| 场景 | ms/iter |', '| --- | --- |'];
    for (const m of metrics) lines.push(`| ${m.name} | ${m.ms} |`);
    await writeFile(summaryPath, lines.join('\n') + '\n', 'utf8');
  }
  return { schema: 'bench-gate@1', file, metrics: metrics.length, failed, problems, ok };
};

const SELF_TEST = async () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'bench-gate-'));
  const full = path.join(dir, 'full.txt');
  const body = [
    'matmul 128x784 @ 784x128: 13.89 ms/iter',
    'MLP 784-128-10 train step (bs=32): 11.0 ms/iter',
    'conv2d 3x32x32 -> 8x32x32 k3: 1.10 ms/iter',
    'softmax [256, 1024] dim=1: 7.00 ms/iter',
    'IR execute 6 nodes (bs=32): 0.3561 ms/iter',
    'MLP 784-128-10 epoch, batch 64: 16.0 ms/iter',
    'exp [256, 1024]: 5.20 ms/iter',
    'log [256, 1024]: 5.10 ms/iter',
    'tanh [256, 1024]: 4.40 ms/iter',
    'pow^2 [256, 1024]: 3.30 ms/iter',
    'pow^1.5 [256, 1024]: 3.10 ms/iter',
    'randn [256, 1024] (setup cost): 21.0 ms/iter',
    'elementwise add [256, 1024]: 2.00 ms/iter',
    'Linear 32x784 -> 128 (fwd): 3.80 ms/iter',
    'log_softmax [256, 1024] dim=1: 6.80 ms/iter',
    'MLP 784-128-10 epoch, batch 64 in 4 slices: 25.0 ms/iter',
  ].join('\n') + '\n';
  writeFileSync(full, body);
  const failing = path.join(dir, 'failed.txt');
  writeFileSync(failing, body + 'some op: failed\n');

  const clean = await checkBench({ file: full, minMetrics: 15 });
  const tooFew = await checkBench({ file: full, minMetrics: 40 });
  const withFailed = await checkBench({ file: failing, minMetrics: 15 });

  // `=` 出现在路径里时，表必须写到原名，不能被截断。
  const eqPath = path.join(dir, 'a=b.md');
  const withEq = await checkBench({ file: full, minMetrics: 15, summaryPath: eqPath });
  const eqOk = withEq.ok === true && existsSync(eqPath);

  // 子进程探针：参数写错必须让流水线停下。子进程带护栏，否则 `--self-test` 会递归。
  let argvOk = true;
  let argvStatus = { unknown: null, typoMin: null, twoFiles: null, noFile: null };
  if (!process.env.BENCH_SELFTEST_CHILD) {
    const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
    const cli = (args) =>
      spawnSync(process.execPath, [SELF, ...args], {
        encoding: 'utf8',
        env: { ...process.env, BENCH_SELFTEST_CHILD: '1' },
      });
    const text = (x) => `${x.stdout ?? ''}${x.stderr ?? ''}`;
    const unknown = cli(['--tgas', full]);
    const typoMin = cli(['--min-metric=20', full]);
    const twoFiles = cli([full, 'extra.txt']);
    const noFile = cli([]);
    // S141：`--self-test <file>` 曾经 rc=0——那份 bench 输出一个字节都没读。
    const mixed = cli([full, '--self-test']);
    argvStatus = {
      unknown: unknown.status,
      typoMin: typoMin.status,
      twoFiles: twoFiles.status,
      noFile: noFile.status,
      mixed: mixed.status,
    };
    argvOk =
      unknown.status !== 0 &&
      /unknown argument --tgas/.test(text(unknown)) &&
      typoMin.status !== 0 &&
      /unknown argument --min-metric/.test(text(typoMin)) &&
      twoFiles.status !== 0 &&
      /unexpected positional argument extra.txt/.test(text(twoFiles)) &&
      noFile.status !== 0 &&
      /需要一份 bench 输出路径/.test(text(noFile)) &&
      mixed.status !== 0 &&
      /--self-test 不接受/.test(text(mixed));
  }

  const pass =
    clean.ok === true &&
    tooFew.ok === false &&
    withFailed.ok === false &&
    eqOk &&
    argvOk;

  console.log(
    JSON.stringify(
      {
        schema: 'bench-gate-selftest@1',
        mixingProbes: [['--min-metrics=20']],
        cleanPass: clean.ok,
        tooFewCaught: !tooFew.ok,
        failedCaught: !withFailed.ok,
        summaryEqPathOk: eqOk,
        argv: argvStatus,
        argvOk,
        ok: pass,
      },
      null,
      2,
    ),
  );
  return pass;
};

const args = parseArgs(process.argv.slice(2), SPEC);
if (!args.ok) rejectArgs('check_bench', args.detail);

if (args.flags.has('self-test')) {
  // S141：`--self-test a` 曾经 rc=0，那份 bench 输出一个字节都没读。
  rejectSelfTestMixing('check_bench', args, ['min-metrics', 'summary']);
  process.exit((await SELF_TEST()) ? 0 : 1);
}

// 位置参数必须恰好一个：旧实现缺省时去读 `bench-wasm.txt`，一旦工作区里残留一份旧输出，
// 门就会拿上一次的结果判绿——「这一次没跑」被读成「这一次通过了」。
if (args.positional.length !== 1) {
  rejectArgs('check_bench', '需要一份 bench 输出路径（不提供默认值：默认值会让残留的旧输出冒充本次结果）');
}

const rawMin = args.values['min-metrics'];
let minMetrics = 15;
if (rawMin !== undefined) {
  const n = Number(rawMin);
  if (!Number.isInteger(n) || n < 1) {
    rejectArgs('check_bench', `--min-metrics 必须是 ≥ 1 的整数（收到 ${rawMin}）`);
  }
  minMetrics = n;
}

const r = await checkBench({
  file: args.positional[0],
  minMetrics,
  summaryPath: args.values.summary,
});
console.log(JSON.stringify(r, null, 2));
if (!r.ok) {
  console.error(`bench gate 失败：\n - ${r.problems.join('\n - ')}`);
  process.exit(1);
}
