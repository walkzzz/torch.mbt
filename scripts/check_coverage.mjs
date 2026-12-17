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

async function main() {
  const args = process.argv.slice(2);
  const file = args.find((a) => !a.startsWith('--')) ?? 'coverage-summary.txt';
  const num = (flag, fallback) => {
    const hit = args.find((a) => a.startsWith(`--${flag}=`));
    return hit ? Number(hit.split('=')[1]) : fallback;
  };
  const min = num('min', 60);
  const minLib = num('min-lib', 80);
  const r = parse(await readFile(file, 'utf8'));
  const ok = r.percent >= min && r.lib.percent >= minLib;
  console.log(
    JSON.stringify(
      { schema: 'coverage-gate@2', file, min, minLib, ...r, ok },
      null,
      2,
    ),
  );
  if (r.percent < min) {
    console.error(`全仓覆盖率 ${r.percent}% 低于门槛 ${min}%（${r.covered}/${r.total}）`);
    process.exit(1);
  }
  if (r.lib.percent < minLib) {
    console.error(
      `库包覆盖率 ${r.lib.percent}% 低于门槛 ${minLib}%（${r.lib.covered}/${r.lib.total}）`,
    );
    process.exit(1);
  }
}

if (process.argv.includes('--self-test')) {
  // 一行 cmd、一行库：全仓 50%，库包 100%。两个口径必须分开算，且 cmd 要被剔除。
  const text = 'cmd\\main\\main.mbt: 0/100\nops\\math.mbt: 50/50\nTotal: 50/150\n';
  const r = parse(text);
  const ok =
    r.percent === 33.33 &&
    r.lib.percent === 100 &&
    r.lib.total === 50 &&
    r.cmd.total === 100;
  console.log(JSON.stringify({ schema: 'coverage-gate-selftest@2', ...r, ok }, null, 2));
  if (!ok) process.exit(1);
} else {
  await main();
}