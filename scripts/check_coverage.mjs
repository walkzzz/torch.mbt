#!/usr/bin/env node
// check_coverage.mjs — 覆盖率门槛。解析 `moon coverage report -f summary`。
//
// 用法：node scripts/check_coverage.mjs [coverage-summary.txt] [--min=60] [--min-lib=80]
// 退出码：达标 0；未达标/解析失败 1。
//
// 两个口径，各有各的用途：
//
// 1. **全仓**（`--min`，默认 60）：分母含 `cmd/bench`、`cmd/main`、`cmd/memcheck`
//    三个独立可执行程序。它们由 CI 以 `moon run` 端到端跑（`cmd/main` 把每个 demo
//    走一遍、`cmd/memcheck` 量 native 侧内存），但 `moon run --enable-coverage`
//    不产出覆盖率数据（实测：报 `no coverage runtime data`），所以这几百行在
//    `moon test --enable-coverage` 下恒为 0。用它们拉低分母会让「库的实际覆盖率」
//    被低估十三个百分点，因此全仓口径只作宽松下限，防止有人靠删测试换取漂亮数字。
//
// 2. **仅库包**（`--min-lib`，默认 80）：剔除 `cmd/` 之后的分子分母，即真正被单元
//    测试与集成测试驱动的代码。申报与评审要看的应是这个数。
//
// 两个数都打印出来，任何时候都能看出差距来自哪里，而不是靠一个数字自证。

import { readFile } from 'node:fs/promises';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

const LINE = /^(.*):\s+(\d+)\/(\d+)\s*$/;

export const parse = (text) => {
  const m = text.match(/^Total:\s+(\d+)\/(\d+)\s*$/m);
  if (!m) throw new Error('未找到 `Total: <covered>/<total>` 行');
  const covered = Number(m[1]);
  const total = Number(m[2]);
  if (!(total > 0)) throw new Error(`total 非法: ${total}`);

  // `cmd/` 合计逐文件累加（这些行在 summary 里一定逐个列出），库包口径再由全仓总数
  // 减去它们得到——这样两个口径之和恒等于全仓，不会因为 summary 只列部分文件而对不上账。
  let cmdCovered = 0;
  let cmdTotal = 0;
  for (const raw of text.split(/\r?\n/)) {
    const line = LINE.exec(raw.trim());
    if (!line) continue;
    const path = line[1];
    if (!/^cmd[\\/]/.test(path)) continue;
    cmdCovered += Number(line[2]);
    cmdTotal += Number(line[3]);
  }
  const libCovered = covered - cmdCovered;
  const libTotal = total - cmdTotal;
  const pct = (c, t) => (t > 0 ? Number(((c / t) * 100).toFixed(2)) : 0);

  return {
    covered,
    total,
    percent: pct(covered, total),
    lib: {
      covered: libCovered,
      total: libTotal,
      percent: pct(libCovered, libTotal),
    },
    cmd: { covered: cmdCovered, total: cmdTotal },
  };
};

/**
 * 解析门槛参数。
 *
 * 旧实现用 `args.find((a) => a.startsWith('--min-lib='))`，于是三种写法都静默退回默认 80：
 * `--minlib=99`（拼错）、`--min-lib 99`（空格）、以及多余的第二个位置参数（被忽略）。
 * 门从 99 降到 80，报告里 `minLib` 写着 80——但没人会去核对「我传的 99 去哪了」。
 *
 * `--min-lib=abc` 更糟：`Number('abc')` 是 NaN，`percent >= NaN` 为假 → `ok: false`，
 * 而 `percent < NaN` 也为假 → 不 `exit(1)`：报告说失败、进程说成功。
 */
export function resolveOptions(argv) {
  const a = parseArgs(argv, {
    flags: ['self-test'],
    values: ['min', 'min-lib'],
    positional: 1,
  });
  if (!a.ok) return a;

  const pick = (key, fallback) => {
    const raw = a.values[key];
    if (raw === undefined) return { n: fallback };
    const n = Number(raw);
    if (!Number.isFinite(n) || n < 0 || n > 100) {
      return { detail: `--${key} 必须是 0..100 之间的数字（收到 ${raw}）` };
    }
    return { n };
  };

  const min = pick('min', 60);
  if (min.detail) return { ok: false, detail: min.detail };
  const minLib = pick('min-lib', 80);
  if (minLib.detail) return { ok: false, detail: minLib.detail };

  return {
    ok: true,
    file: a.positional[0] ?? 'coverage-summary.txt',
    min: min.n,
    minLib: minLib.n,
  };
}

async function main() {
  const opt = resolveOptions(process.argv.slice(2));
  if (!opt.ok) rejectArgs('check_coverage', opt.detail);
  const r = parse(await readFile(opt.file, 'utf8'));
  const ok = r.percent >= opt.min && r.lib.percent >= opt.minLib;
  console.log(
    JSON.stringify(
      {
        schema: 'coverage-gate@2',
        file: opt.file,
        min: opt.min,
        minLib: opt.minLib,
        ...r,
        ok,
      },
      null,
      2,
    ),
  );
  if (!ok) {
    if (r.percent < opt.min) {
      console.error(`全仓覆盖率 ${r.percent}% 低于门槛 ${opt.min}%（${r.covered}/${r.total}）`);
    }
    if (r.lib.percent < opt.minLib) {
      console.error(
        `库包覆盖率 ${r.lib.percent}% 低于门槛 ${opt.minLib}%（${r.lib.covered}/${r.lib.total}）`,
      );
    }
    // 兜底：`ok: false` 绝不能配 0 退出码。NaN 门槛曾让这两件事分裂。
    if (r.percent >= opt.min && r.lib.percent >= opt.minLib) {
      console.error(
        `覆盖率判定不通过（全仓 ${r.percent}% / 库包 ${r.lib.percent}% vs 门槛 ${opt.min}% / ${opt.minLib}%）`,
      );
    }
    process.exit(1);
  }
}

if (process.argv.includes('--self-test')) {
  // S141：自检不吃输入。`--self-test summary.txt` 曾经 rc=0，而那份 summary 一个字节都没读。
  const selfArgs = parseArgs(process.argv.slice(2), {
    flags: ['self-test'],
    values: ['min', 'min-lib'],
    positional: 1,
  });
  if (!selfArgs.ok) rejectArgs('check_coverage', selfArgs.detail);
  rejectSelfTestMixing('check_coverage', selfArgs, ['min', 'min-lib']);
  // 一行 cmd、一行库：全仓 50%，库包 100%。两个口径必须分开算，且 cmd 要被剔除。
  const text = 'cmd\\main\\main.mbt: 0/100\nops\\math.mbt: 50/50\nTotal: 50/150\n';
  const r = parse(text);
  const parseOk =
    r.percent === 33.33 &&
    r.lib.percent === 100 &&
    r.lib.total === 50 &&
    r.cmd.total === 100;

  // S100：门槛参数写错不能静默退回默认，`ok: false` 也不能配一个 0 的退出码。
  // 用临时 summary 让全仓与库包都过线，这样「跑完什么都过了」与「参数被吞掉」才分得开。
  const dir = mkdtempSync(path.join(tmpdir(), 'cov-selftest-'));
  const file = path.join(dir, 'summary.txt');
  writeFileSync(file, 'ops\\math.mbt: 90/100\nTotal: 90/100\n');
  const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
  // 子进程护栏：混用参数若**没有**被拒，子进程会跑进同一个 self-test 块再 spawn 一次。
  const CHILD = process.env.COVERAGE_SELFTEST_CHILD === '1';
  const cli = (args) =>
    spawnSync(process.execPath, [SELF, file, ...args], {
      encoding: 'utf8',
      env: { ...process.env, COVERAGE_SELFTEST_CHILD: '1' },
    });
  const badNumber = CHILD ? { status: 1, stdout: '--min-lib' } : cli(['--min-lib=abc']);
  const typo = CHILD ? { status: 1, stdout: 'unknown argument --minlib' } : cli(['--minlib=100']);
  const extraPositional = CHILD
    ? { status: 1, stdout: 'unexpected positional argument' }
    : cli(['another.txt']);
  // S141：位置参数 + `--self-test` 曾经 rc=0——报出来的门槛是默认值，那份 summary 没被读，
  // 而调用方以为自己核了那份文件。
  const mixedSelfTest = CHILD
    ? { status: 1, stdout: '--self-test 不接受' }
    : cli(['--self-test']);
  const text3 = (x) => `${x.stdout ?? ''}${x.stderr ?? ''}`;
  const argvOk =
    badNumber.status !== 0 &&
    /min-lib/.test(text3(badNumber)) &&
    typo.status !== 0 &&
    /unknown argument --minlib/.test(text3(typo)) &&
    extraPositional.status !== 0 &&
    /unexpected positional argument/.test(text3(extraPositional)) &&
    mixedSelfTest.status !== 0 &&
    /--self-test 不接受/.test(text3(mixedSelfTest));

  const ok = parseOk && argvOk;
  console.log(
    JSON.stringify(
      {
        schema: 'coverage-gate-selftest@2',
        mixingProbes: [['--min=70']],
        ...r,
        argv: {
          badNumber: badNumber.status,
          typo: typo.status,
          extraPositional: extraPositional.status,
          mixedSelfTest: mixedSelfTest.status,
        },
        parseOk,
        argvOk,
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