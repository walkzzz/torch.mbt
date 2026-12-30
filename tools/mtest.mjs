#!/usr/bin/env node
// tools/mtest.mjs — 运行 MTorch 的 mtest 外部测试套件（testing/ 独立模块）。
//
// 用法：
//   node tools/mtest.mjs            # 跑一遍，退出码 = moon test 的退出码
//   node tools/mtest.mjs --keep     # 保留临时 moon.work（调试用）
//
// 为什么不在主模块里直接 `moon add walkzzz/mtest`：
//   * walkzzz/mtest 只能 native 编译（模块级依赖 hongweifei/lua，自测包又用到
//     fs/process）。主模块 walkzzz/torch 要覆盖 wasm / wasm-gc / js 三个目标，
//     并进 moon.mod 会让那三个目标直接失效，CI 的 `moon check --target all` 变红。
//   * 所以 mtest 套件放在独立模块 testing/（walkzzz/torch.testing），主模块
//     moon.mod 零改动；脚本生成一个临时 moon.work 把「主模块 + testing」联起来
//     （testing 的 walkzzz/mtest@0.1.91 仍从 registry 解析，不注入本地源码），
//     跑完（无论成败）都删掉 moon.work —— moon.work 留在仓库里会把整个 workspace
//     拉进主目录的 moon check/test，与 CI 口径不一致。
//
// 前置条件：工具链与 CI 同档（moon 0.1.20261218 / moonc v1.0.0-rc3+59b6157b9 实测）。
// 更早的 moonc（2026-11-26 rc1）会把 mtest 0.1.90 里的旧式 `fn f(self : T)` 方法
// 定义当成未注册（4 处 Error 4021）——那是工具链差异，不是本套件的问题；
// CI 的 setup-moonbit 装 latest，与这里实测的版本一致。

import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

// 当前 mtest 钉（S271）：必须与 testing/moon.mod 的依赖钉、docs/mtest.md 的
// 「当前 mtest 钉：`walkzzz/mtest@x.y.z`」行三方一致（check_release_ready.mjs 的
// mtestPinProblem 在发布门里核对；本脚本启动时先核自己与 testing/moon.mod 这一对）。
const MTEST_PIN = 'walkzzz/mtest@0.1.91';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TESTING = path.join(ROOT, 'testing');
const WORK = path.join(ROOT, 'moon.work');
const KEEP = process.argv.includes('--keep');

const fail = (msg) => {
  console.error(`[mtest] ${msg}`);
  process.exit(1);
};

if (!existsSync(path.join(TESTING, 'moon.mod'))) {
  fail('找不到 testing/moon.mod，请在 torch.mbt 仓库内运行本脚本');
}

const testingMod = readFileSync(path.join(TESTING, 'moon.mod'), 'utf8');
if (!testingMod.includes(`"${MTEST_PIN}"`)) {
  fail(`tools/mtest.mjs 的 MTEST_PIN=${MTEST_PIN} 与 testing/moon.mod 的依赖钉不一致`);
}

// 临时 workspace：主模块 + testing（mtest 从 registry 解析）。跑完必删。
const members = ['.', './testing'];
writeFileSync(
  WORK,
  `members = [\n${members.map((m) => `  "${m}",`).join('\n')}\n]\n`,
  { encoding: 'utf8' },
);
console.log('[mtest] workspace 成员：');
for (const m of members) console.log(`  ${m}`);

let code = 1;
try {
  // 只跑 testing 这个包：不加过滤会把 workspace 里 mtest 自己的 465 例自测一起跑。
  const r = spawnSync('moon', ['test', '.', '--target', 'native'], {
    cwd: TESTING,
    stdio: 'inherit',
  });
  if (r.error) throw r.error;
  code = r.status ?? 1;
} finally {
  if (!KEEP) rmSync(WORK, { force: true });
  else console.log(`[mtest] --keep：保留 ${WORK}`);
}
process.exit(code);
