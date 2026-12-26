#!/usr/bin/env node
// check_formal.mjs — 形式化证明工程的静态核验（可选真编译）。
//
// 用法：
//   node scripts/check_formal.mjs            # 静态：文件齐、工具链钉住、无 sorry/axiom
//   node scripts/check_formal.mjs --build    # 额外在 formal/ 里跑 lake build（需要本机 Lean）
//   node scripts/check_formal.mjs --self-test
//
// 退出码：通过 0，失败 1。输出一行 JSON（schema=formal-proofs@1）。
//
// 为什么静态核验也有意义：`sorry` 会让一个「已证明」的定理在编译期静默通过，
// 而 `axiom` 会把结论变成假设。这两个词出现在 formal/ 里就应当让门禁失败，
// 不需要 Lean 工具链在场；真正的编译由 --build 或开发者本地执行。

import { readFile, readdir, stat } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const ARGS = parseArgs(process.argv.slice(2), { flags: ['self-test', 'build'] });
if (!ARGS.ok) rejectArgs('check_formal', ARGS.detail);

const exists = async (rel) => {
  try {
    await stat(path.join(ROOT, rel));
    return true;
  } catch {
    return false;
  }
};

const read = (rel) => readFile(path.join(ROOT, rel), 'utf8');

export const REQUIRED = [
  'formal/lean-toolchain',
  'formal/lakefile.toml',
  'formal/MTorch.lean',
  'formal/MTorch/Shape.lean',
  'formal/MTorch/Clip.lean',
  'formal/MTorch/Accum.lean',
  'formal/MTorch/Softmax.lean',
];

/// 一行里真正在声明 `sorry` / `admit` / `axiom` 才算数；注释与文档里的提法不算。
/// 只认两种形态：以 `axiom` 起头的声明，以及 `:= sorry` / `by sorry`（含 `admit`）
/// 这类把目标留空的证明体，单独一行的 `sorry` 也算。
export function offendingLines(text) {
  const out = [];
  text.split(/\r?\n/).forEach((line, i) => {
    const code = line.replace(/--.*$/, '').trim();
    if (code === '') return;
    const isAxiom = /^axiom\s/.test(code);
    const isHole = /(:=|\bby)\s*(sorry|admit)\b/.test(code) || /^(sorry|admit)$/.test(code);
    if (isAxiom || isHole) out.push({ line: i + 1, text: line.trim() });
  });
  return out;
}

export function theoremNames(text) {
  const names = [];
  for (const line of text.split(/\r?\n/)) {
    const m = line.match(/^theorem\s+([A-Za-z_][\w'.]*)/);
    if (m) names.push(m[1]);
  }
  return names;
}

async function leanFiles() {
  const dir = path.join(ROOT, 'formal');
  const out = [path.join(dir, 'MTorch.lean')];
  try {
    for (const f of await readdir(path.join(dir, 'MTorch'))) {
      if (f.endsWith('.lean')) out.push(path.join(dir, 'MTorch', f));
    }
  } catch {
    /* 目录缺失由 REQUIRED 报告 */
  }
  return out;
}

async function audit() {
  const problems = [];
  const facts = {};

  const missing = [];
  for (const rel of REQUIRED) if (!(await exists(rel))) missing.push(rel);
  facts.files = { required: REQUIRED.length, missing };
  if (missing.length) problems.push('formal 工程文件缺失');

  const toolchain = (await exists('formal/lean-toolchain')) ? (await read('formal/lean-toolchain')).trim() : '';
  const pinned = /^leanprover\/lean4:v\d+\.\d+\.\d+$/.test(toolchain);
  facts.toolchain = { value: toolchain, pinned };
  if (!pinned) problems.push('formal/lean-toolchain 未钉到具体版本');

  const files = await leanFiles();
  const theorems = [];
  const offences = [];
  for (const abs of files) {
    const rel = path.relative(ROOT, abs).split(path.sep).join('/');
    let text = '';
    try {
      text = await readFile(abs, 'utf8');
    } catch {
      continue;
    }
    theorems.push(...theoremNames(text).map((n) => `${rel}:${n}`));
    for (const o of offendingLines(text)) offences.push(`${rel}:${o.line}: ${o.text}`);
  }
  facts.proofs = { files: files.length, theorems: theorems.length, names: theorems };
  facts.soundness = { offences };
  if (offences.length) problems.push('formal 里出现 sorry / admit / axiom');

  facts.lakeBuild = { ran: false };
  if (ARGS.flags.has('build')) {
    const r = spawnSync('lake', ['build'], { cwd: path.join(ROOT, 'formal'), encoding: 'utf8' });
    const ok = r.status === 0;
    facts.lakeBuild = { ran: true, ok, tail: (r.stdout || r.stderr || '').trim().split(/\r?\n/).slice(-3) };
    if (!ok) problems.push('lake build 失败');
  }

  return {
    schema: 'formal-proofs@1',
    ok: problems.length === 0,
    problems,
    facts,
  };
}

if (ARGS.flags.has('self-test')) {
  // S144：`--build --self-test` 曾经 rc=0——「顺带编一次 Lean」这个要求被自检吃掉，
  // 而报告照样说自检通过。门能吃掉的参数不止位置参数，旗标一样会。
  rejectSelfTestMixing('check_formal', ARGS, ['build']);
  const failures = [];
  const bad = offendingLines('theorem a : True := by\n  sorry\ndef b := 1 -- sorry 出现在注释里\ntheorem c : True := by\n  trivial\naxiom d : False\nlemma e : True := by admit\n');
  const lines = bad.map((o) => o.line);
  for (const want of [2, 6, 7]) if (!lines.includes(want)) failures.push(`offendingLines missed line ${want}`);
  if (lines.includes(3)) failures.push('offendingLines flagged a comment');
  const names = theoremNames('theorem foo_bar (n : Nat) : n = n := rfl\ntheorem baz : True := trivial\n');
  if (names.join(',') !== 'foo_bar,baz') failures.push(`theoremNames gave ${names.join(',')}`);
  // S144：混用必须被拒，且这条要被断言钉住——否则下次有人简化 self-test 分支时
  // 它会安静地退回去。子进程带护栏，否则 `--self-test` 会递归。
  let argvOk = true;
  if (!process.env.FORMAL_SELFTEST_CHILD) {
    const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
    const r = spawnSync(process.execPath, [SELF, '--build', '--self-test'], {
      encoding: 'utf8',
      env: { ...process.env, FORMAL_SELFTEST_CHILD: '1' },
    });
    argvOk = r.status !== 0 && /--self-test 不接受 --build/.test(`${r.stdout}${r.stderr}`);
  }
  const allOk = failures.length === 0 && argvOk;
  console.log(
    JSON.stringify(
      { schema: 'formal-proofs-selftest@1', ok: allOk, argvOk, mixingProbes: [['--build']], failures },
      null,
      2,
    ),
  );
  process.exit(allOk ? 0 : 1);
}

const result = await audit();
console.log(JSON.stringify(result, null, 2));
process.exit(result.ok ? 0 : 1);