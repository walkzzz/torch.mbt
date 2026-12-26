#!/usr/bin/env node
// check_readme_sync.mjs — GitHub 与 moon 各认一个 README，两者必须是同一份文本。
//
// 背景（0.1.241 之后的初审反馈）：
//   moon 的约定是 `README.mbt.md`（`moon.mod` 的 `readme` 字段指向它，`moon check` 会校验其中
//   `moonbit` 代码块）。但 GitHub **不**把 `README.mbt.md` 当作仓库 README：
//   `GET /repos/{owner}/{repo}/readme` 返回 404，仓库首页因此不渲染任何说明文字——
//   评审打开链接看到的是文件列表，性能承诺、门禁与快速开始全都看不到。
//   所以在仓库根保留一份逐字镜像 `README.md` 给 GitHub，本脚本负责两者不漂移。
//
// 用法：
//   node scripts/check_readme_sync.mjs           # 校验（不一致 exit 1）
//   node scripts/check_readme_sync.mjs --fix     # 从 README.mbt.md 重新生成 README.md
//   node scripts/check_readme_sync.mjs --self-test
//
// 退出码：0 一致（或已修复）；1 不一致 / 参数错误；2 源文件缺失。

import { readFile, writeFile } from 'node:fs/promises';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

const ROOT = path.resolve(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
  '..',
);
const SRC = 'README.mbt.md';
const DST = 'README.md';
const SPEC = { flags: ['fix', 'self-test'], values: [], positional: 0 };

/**
 * 把「源 → 镜像」这件事做成纯函数，好让 self-test 在临时目录里跑，不碰真实仓库。
 *
 * `fix: true` 时如果两者本来就逐字一致，返回 `fixed: false`：**没有写文件就说没写**。
 * 旧实现无条件报 `fixed: true`，于是「我修好了」与「它本来就是对的」在报告里长得一样，
 * 调用方无法据此决定要不要提交。
 */
export const syncReadme = async ({ root, fix }) => {
  const read = async (rel) => {
    try {
      return await readFile(path.join(root, rel), 'utf8');
    } catch {
      return null;
    }
  };

  const src = await read(SRC);
  if (src === null) {
    return { ok: false, code: 2, problem: `missing ${SRC}` };
  }

  const dst = await read(DST);
  if (dst !== null && dst === src) {
    return {
      ok: true,
      fixed: false,
      bytes: src.length,
      note: 'README.md is a byte-identical mirror of README.mbt.md',
    };
  }

  if (!fix) {
    return {
      ok: false,
      code: 1,
      problem: dst === null
        ? `${DST} is missing: GitHub does not treat ${SRC} as the repository README (GET /repos/.../readme returns 404), so the repo landing page renders nothing`
        : `${DST} has drifted from ${SRC}`,
      fix: 'node scripts/check_readme_sync.mjs --fix',
    };
  }

  await writeFile(path.join(root, DST), src, 'utf8');
  // 写完再读一遍：写成功不等于写对了。
  const after = await read(DST);
  if (after !== src) {
    return { ok: false, code: 1, problem: `${DST} 写入后仍与 ${SRC} 不一致` };
  }
  return { ok: true, fixed: true, bytes: src.length };
};

const SELF_TEST = async () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'readme-sync-'));
  const put = (name, body) => writeFileSync(path.join(dir, name), body);

  put(SRC, '# a\n');
  put(DST, '# a\n');
  const alreadySame = await syncReadme({ root: dir, fix: true });

  put(DST, '# b\n');
  const driftCheck = await syncReadme({ root: dir, fix: false });
  const driftFix = await syncReadme({ root: dir, fix: true });
  const afterFix = await syncReadme({ root: dir, fix: false });

  rmSync(path.join(dir, DST));
  const missingCheck = await syncReadme({ root: dir, fix: false });
  rmSync(path.join(dir, SRC));
  const missingSrc = await syncReadme({ root: dir, fix: false });

  // 子进程探针：参数写错必须让流水线停下。子进程带护栏，否则 `--self-test` 会递归。
  let argvOk = true;
  let argvStatus = { typoFix: null, unknown: null };
  if (!process.env.README_SYNC_SELFTEST_CHILD) {
    const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
    const cli = (args) =>
      spawnSync(process.execPath, [SELF, ...args], {
        encoding: 'utf8',
        env: { ...process.env, README_SYNC_SELFTEST_CHILD: '1' },
      });
    const text = (x) => `${x.stdout ?? ''}${x.stderr ?? ''}`;
    const typoFix = cli(['--fixx']);
    const unknown = cli(['--tgas']);
    // S141：`--fix --self-test` 曾经 rc=0——「修」被自检吃掉，用户以为已经写过盘。
    const mixedFix = cli(['--fix', '--self-test']);
    argvStatus = { typoFix: typoFix.status, unknown: unknown.status, mixedFix: mixedFix.status };
    argvOk =
      typoFix.status !== 0 &&
      /unknown argument --fixx/.test(text(typoFix)) &&
      unknown.status !== 0 &&
      /unknown argument --tgas/.test(text(unknown)) &&
      mixedFix.status !== 0 &&
      /--self-test 不接受/.test(text(mixedFix));
  }

  const alreadySameQuiet = alreadySame.ok === true && alreadySame.fixed === false;
  const driftCheckCaught = driftCheck.ok === false && /drifted/.test(driftCheck.problem ?? '');
  const driftFixWrote = driftFix.ok === true && driftFix.fixed === true;
  const afterFixClean = afterFix.ok === true && afterFix.fixed === false;
  const missingCaught = missingCheck.ok === false && /missing/.test(missingCheck.problem ?? '');
  const missingSrcCaught = missingSrc.ok === false && missingSrc.code === 2;

  const pass =
    alreadySameQuiet &&
    driftCheckCaught &&
    driftFixWrote &&
    afterFixClean &&
    missingCaught &&
    missingSrcCaught &&
    argvOk;

  console.log(
    JSON.stringify(
      {
        schema: 'readme-sync-selftest@1',
        mixingProbes: [['--fix']],
        alreadySameFixed: alreadySame.fixed,
        alreadySameQuiet,
        driftCheckCaught,
        driftFixWrote,
        afterFixClean,
        missingCaught,
        missingSrcCaught,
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
if (!args.ok) rejectArgs('check_readme_sync', args.detail);

if (args.flags.has('self-test')) {
  rejectSelfTestMixing('check_readme_sync', args, ['fix']);
  process.exit((await SELF_TEST()) ? 0 : 1);
}

const r = await syncReadme({ root: ROOT, fix: args.flags.has('fix') });
const { code, ...report } = r;
console.log(JSON.stringify({ schema: 'readme-sync@1', ...report }, null, 2));
process.exit(code ?? (r.ok ? 0 : 1));
