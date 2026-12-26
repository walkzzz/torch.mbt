#!/usr/bin/env node
// check_release_evidence.mjs — 发布证据必须长得像它自称的那件事。
//
// 背景（0.1.266）：
//   0.1.265 把 `|| true` 从 release.yml 的证据命令上摘掉了，并加了一步
//   `Assert evidence is real`——但这一步只做两件事：
//
//     test -s bench-wasm.txt
//     test "$(wc -l < "$f")" -ge 5
//
//   实测这两条挡不住任何东西：
//
//     $ printf "line1\nline2\nline3\nline4\nline5\n" > fake_evidence.txt
//     $ test -s fake_evidence.txt && test "$(wc -l < fake_evidence.txt)" -ge 5
//     → rc=0（通过）
//     $ grep -l "MTorch benchmark" fake_evidence.txt
//     → rc=1（它根本不是基准输出）
//
//   五行的错误堆栈、五行的 `Aborted`、五行被 `head -5` 截断的日志，全部合格。
//   **「文件不是空的」不是「文件是证据」。** 判据必须说出它期待的形貌。
//
// 判据（每份证据都要过）：
//   E1 文件名必须能对上已登记的形貌（`bench*` / `memcheck*`）——没登记的类型直接红：
//      新证据必须先在 EVIDENCE_KINDS 里写清「它该长什么样」，不能先挂上去再说
//   E2 标题行必须是该证据自己的标题（`MTorch benchmark` / `MTorch memory probe`）
//   E3 必须出现该形貌的**计量单位**：bench 至少 8 行 `ms/iter` + 至少 1 个 `ratio: N.NNx`；
//      memcheck 至少 6 个 `MiB`
//   E4 不许出现失败标记（`panicked` / `Traceback` / `error[E…]` / 行首 `Error:` / `unreachable executed`）
//
// 用法：
//   node scripts/check_release_evidence.mjs bench-wasm.txt bench-native.txt memcheck.txt
//   node scripts/check_release_evidence.mjs --self-test
//
// 退出码：0 全部成立；1 任一不成立 / 参数错误。

import { readFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

const ROOT = path.resolve(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
  '..',
);
const SPEC = { flags: ['self-test'], values: [], positional: 8 };

/**
 * 已登记的证据形貌。
 *
 * `minLines` 只是下限，真正的判据是 `must`——它要求的是**计量单位**，不是行数。
 * 数字都留了很大余量：真实 bench 输出 57 行里有 30+ 行 `ms/iter`，memcheck 22 行里有
 * 15 处 `MiB`。门槛定在 8 / 6，是为了不因版本迭代加删一行行就假红。
 */
export const EVIDENCE_KINDS = {
  bench: {
    title: /^MTorch benchmark\b/m,
    minLines: 8,
    must: [
      { re: /ms\/iter/g, min: 8, why: '每行基准都必须报 ms/iter' },
      { re: /ratio:\s*[\d.]+x/g, min: 1, why: '至少要有一行倍率（ratio: N.NNx）' },
    ],
  },
  memcheck: {
    title: /^MTorch memory probe\b/m,
    minLines: 6,
    must: [{ re: /\bMiB\b/g, min: 6, why: '内存探针必须以 MiB 报数' }],
  },
};

/** 失败标记：出现任一即判红——证据里躺着报错，比没有证据更糟。 */
export const FAILURE_MARKERS = [
  { re: /panicked/i, why: '出现 panicked' },
  { re: /Traceback \(most recent call last\)/, why: '出现 Python traceback' },
  { re: /error\[E\d+\]/, why: '出现编译器错误码' },
  { re: /^Error:/m, why: '出现行首 Error:' },
  { re: /unreachable executed/, why: '出现 unreachable executed' },
];

/** 按文件名认形貌；认不出返回 null（= 没登记过，必须红）。 */
export const classify = (file) => {
  const base = path.basename(file ?? '').toLowerCase();
  if (base.includes('memcheck')) return 'memcheck';
  if (base.includes('bench')) return 'bench';
  return null;
};

/**
 * 纯函数：给定一份证据的文本，判断它是否真的是它自称的那件事。
 *
 * 不读文件，好让 self-test 用假样本覆盖每条判据——尤其是「五行垃圾」那种
 * 上一版断言会放行的输入。
 */
export const judgeEvidence = (file, text) => {
  const kind = classify(file);
  const body = text ?? '';
  if (kind === null) {
    return {
      file,
      kind: null,
      ok: false,
      lines: 0,
      problems: ['没登记过形貌的证据类型：新证据必须先在 EVIDENCE_KINDS 里写清它该长什么样'],
    };
  }
  const spec = EVIDENCE_KINDS[kind];
  const problems = [];
  const lines = body.split(/\r?\n/).filter((l) => l.trim() !== '').length;
  if (lines < spec.minLines) {
    problems.push(`只有 ${lines} 行，${kind} 至少要 ${spec.minLines} 行`);
  }
  if (!spec.title.test(body)) {
    problems.push(`第一行不是 ${kind} 自己的标题（缺 ${spec.title.source}）`);
  }
  for (const m of spec.must) {
    const hit = body.match(m.re)?.length ?? 0;
    if (hit < m.min) problems.push(`${m.why}——只找到 ${hit} 处，至少 ${m.min} 处`);
  }
  for (const f of FAILURE_MARKERS) {
    if (f.re.test(body)) problems.push(`${f.why}：证据里躺着报错，比没有证据更糟`);
  }
  return { file, kind, ok: problems.length === 0, lines, problems };
};

const SELF_TEST = async () => {
  const benchClean = [
    'MTorch benchmark (phase-1 baseline: MLP 784-128-10, CIFAR-sized CNN)',
    'reps=5 rounds per row, each sized to at least 20000 us and reported as the fastest round;',
    'throughput (fastest of 5 rounds per row)',
    'elementwise add [256, 1024]: 1.34 ms/iter',
    'matmul 128x784 @ 784x128: 5.41 ms/iter',
    'Linear 32x784 -> 128 (fwd): 2.78 ms/iter',
    'MLP 784-128-10 train step (bs=32): 7.96 ms/iter',
    'MLP 784-128-10 epoch, batch 64: 13.11 ms/iter',
    'conv2d 3x32x32 -> 8x32x32 k3: 0.8265 ms/iter',
    'max_pool2d 8x32x32 k2: 0.0228 ms/iter',
    'softmax [256, 1024] dim=1: 4.25 ms/iter',
    'MLP first inference (cold): 7.95 ms, steady state: 3.11 ms, ratio: 2.55x',
  ].join('\n');
  const memcheckClean = [
    'MTorch memory probe',
    '  phase 1: IR compile + planned execution (200 nodes, tensors 16x16)',
    '  [ir] baseline (before graph): 7.81 MiB',
    '  [ir] after verify + plan    : 7.96 MiB (+152 KiB)',
    '  [ir] OS peak working set    : 8.52 MiB',
    '  baseline (before model)  : 8.17 MiB',
    '  sampled max over 30 steps : 10.77 MiB',
    '  peak - baseline          : 5.61 MiB',
  ].join('\n');
  // 上一版断言（test -s + 行数 ≥ 5）会放行的东西。
  const garbage = 'line1\nline2\nline3\nline4\nline5';

  const cleanBench = judgeEvidence('bench-wasm.txt', benchClean);
  const cleanMem = judgeEvidence('memcheck.txt', memcheckClean);
  const garbageCaught = judgeEvidence('bench-wasm.txt', garbage);
  const panicCaught = judgeEvidence('bench-wasm.txt', `${benchClean}\nthread panicked at src/ops.mbt:12`);
  const noUnitCaught = judgeEvidence('memcheck.txt', 'MTorch memory probe\nbaseline: 8.17\npeak: 13.77');
  const unknownCaught = judgeEvidence('coverage.txt', benchClean);
  const truncatedCaught = judgeEvidence(
    'bench-native.txt',
    benchClean.split('\n').slice(0, 3).join('\n'),
  );

  const cleanBenchOk = cleanBench.ok === true && cleanBench.lines === 12;
  const cleanMemOk = cleanMem.ok === true && cleanMem.kind === 'memcheck';
  const garbageRejected = garbageCaught.ok === false && garbageCaught.lines === 5;
  const panicRejected = panicCaught.ok === false && panicCaught.problems.some((p) => p.includes('panicked'));
  const noUnitRejected = noUnitCaught.ok === false && noUnitCaught.problems.some((p) => p.includes('MiB'));
  const unknownRejected = unknownCaught.ok === false && unknownCaught.kind === null;
  const truncatedRejected = truncatedCaught.ok === false;

  // 子进程探针：未知参数必须让流水线停下。带护栏，否则 --self-test 会递归。
  let argvOk = true;
  let argvStatus = { unknown: null, mixed: null };
  if (!process.env.RELEASE_EVIDENCE_SELFTEST_CHILD) {
    const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
    const cli = (args) =>
      spawnSync(process.execPath, [SELF, ...args], {
        encoding: 'utf8',
        env: { ...process.env, RELEASE_EVIDENCE_SELFTEST_CHILD: '1' },
      });
    const r = cli(['--kind=bench']);
    // S141：`--self-test a` 曾经 rc=0——那个证据文件一个字节都没读。
    const mixed = cli(['a.txt', '--self-test']);
    argvStatus = { unknown: r.status, mixed: mixed.status };
    argvOk =
      r.status !== 0 &&
      /unknown argument --kind/.test(`${r.stdout}${r.stderr}`) &&
      mixed.status !== 0 &&
      /--self-test 不接受/.test(`${mixed.stdout}${mixed.stderr}`);
  }

  const pass =
    cleanBenchOk &&
    cleanMemOk &&
    garbageRejected &&
    panicRejected &&
    noUnitRejected &&
    unknownRejected &&
    truncatedRejected &&
    argvOk;

  console.log(
    JSON.stringify(
      {
        schema: 'release-evidence-selftest@1',
        mixingProbes: [['probe.txt']],
        cleanBenchOk,
        cleanMemOk,
        garbageRejected,
        panicRejected,
        noUnitRejected,
        unknownRejected,
        truncatedRejected,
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

const SELF_PATH = path.resolve(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const isMain = () => {
  try {
    return path.resolve(process.argv[1] ?? '') === SELF_PATH;
  } catch {
    return false;
  }
};

const main = async () => {
  const args = parseArgs(process.argv.slice(2), SPEC);
  if (!args.ok) rejectArgs('check_release_evidence', args.detail);

  if (args.flags.has('self-test')) {
    // S141：`--self-test a` 曾经 rc=0，那个证据文件一个字节都没读。
    rejectSelfTestMixing('check_release_evidence', args);
    process.exit((await SELF_TEST()) ? 0 : 1);
  }

  if (args.positional.length === 0) {
    // 零个证据也报「通过」，就是把「什么都没查」写成了「全部成立」。
    rejectArgs('check_release_evidence', '至少要给一个证据文件（零个文件不算通过）');
  }

  const rows = [];
  for (const rel of args.positional) {
    let text = null;
    try {
      text = await readFile(path.resolve(ROOT, rel), 'utf8');
    } catch {
      rows.push({
        file: rel,
        kind: classify(rel),
        ok: false,
        lines: 0,
        problems: ['读不到这个文件（ENOENT）——门崩溃不算结论，缺文件也不算'],
      });
      continue;
    }
    rows.push(judgeEvidence(rel, text));
  }

  const ok = rows.every((r) => r.ok);
  console.log(
    JSON.stringify(
      { schema: 'release-evidence@1', ok, count: rows.length, evidence: rows },
      null,
      2,
    ),
  );
  if (!ok) {
    for (const r of rows) {
      for (const p of r.problems) console.error(`${r.file}：${p}`);
    }
  }
  process.exit(ok ? 0 : 1);
};

if (isMain()) await main();
