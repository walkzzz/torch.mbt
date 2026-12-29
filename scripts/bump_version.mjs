#!/usr/bin/env node
// bump_version.mjs — 一次性把版本号对齐到所有「当前版本」引用。
//
// 用法：
//   node scripts/bump_version.mjs 0.1.2          # 改 moon.mod + README + torch.mbt + docs/usage.md + testing/moon.mod
//   node scripts/bump_version.mjs 0.1.2 --dry-run
//   node scripts/bump_version.mjs --self-test
//
// 只改“当前版本”这一类引用：`moon add walkzzz/torch@x.y.z`、README/usage 里的
// “版本：`x.y.z`”、`torch.mbt` 的 `pub const VERSION`。历史版本的句子保持不动。
//
// 第五处是嵌套模块 `testing/moon.mod` 的依赖钉 `walkzzz/torch@x.y.z`（S264）：mtest 外部
// 套件跑的是本地主模块源码，但钉子停在旧版本会让读的人以为套件对准的是旧版——它和
// README 的安装命令是同一类引用，漏了就等于「工具说成功、文件没改完」。
//
// 为什么从两处扩到四处（S110）：本脚本原来只改 `moon.mod` 与 `README.mbt.md`，
// 却在 `changed` 里报成功、rc=0；`torch.mbt` 的 `pub const VERSION` 与 `docs/usage.md`
// 仍停在旧版本，直到 `release_ready` 报「不一致」才发现。**「工具说成功」与「改完了」
// 是两个词**——搬一半就退出 0，等于把收尾工作外包给下一个人。
//
// 因此这里加了两条硬规矩：
//   1. 四处锚点必须都命中；任一没命中就进 `unmoved`，并 rc=1（不再静默成功）。
//   2. `pkg.generated.mbti` 由 `moon info` 生成，本脚本不代跑，只在 `pending` 里点名。

import { readFile, writeFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const MOD = path.join(ROOT, 'moon.mod');
const README = path.join(ROOT, 'README.mbt.md');
const TORCH = path.join(ROOT, 'torch.mbt');
const USAGE = path.join(ROOT, 'docs', 'usage.md');
const TESTING_MOD = path.join(ROOT, 'testing', 'moon.mod');

const semver = (v) => /^\d+\.\d+\.\d+$/.test(v);

// README 与 usage 共用的两种「当前版本」写法。
const docBump = (text, cur, next) => text
  .replaceAll(`moon add walkzzz/torch@${cur}`, `moon add walkzzz/torch@${next}`)
  .replaceAll(`\`walkzzz/torch@${cur}\``, `\`walkzzz/torch@${next}\``)
  .replaceAll(`版本：\`${cur}\``, `版本：\`${next}\``);

// 每个文件里「当前版本」的那一处锚点。取不到就是 `null`，不许猜。
const docCurrent = (text) => text.match(/版本：`(\d+\.\d+\.\d+)`/)?.[1]
  ?? text.match(/walkzzz\/torch@(\d+\.\d+\.\d+)/)?.[1]
  ?? null;

const TARGETS = [
  {
    file: 'moon.mod',
    current: (t) => t.match(/^version\s*=\s*"(\d+\.\d+\.\d+)"/m)?.[1] ?? null,
    bump: (t, cur, next) => t.replace(/^(version\s*=\s*")\d+\.\d+\.\d+(")/m, `$1${next}$2`),
  },
  { file: 'README.mbt.md', current: docCurrent, bump: docBump },
  {
    file: 'torch.mbt',
    current: (t) => t.match(/pub const VERSION\s*:\s*String\s*=\s*"(\d+\.\d+\.\d+)"/)?.[1] ?? null,
    bump: (t, cur, next) => t.replace(
      /(pub const VERSION\s*:\s*String\s*=\s*")\d+\.\d+\.\d+(")/,
      `$1${next}$2`,
    ),
  },
  { file: 'docs/usage.md', current: docCurrent, bump: docBump },
  {
    file: 'testing/moon.mod',
    current: (t) => t.match(/walkzzz\/torch@(\d+\.\d+\.\d+)/)?.[1] ?? null,
    bump: (t, cur, next) => t.replace(`walkzzz/torch@${cur}`, `walkzzz/torch@${next}`),
  },
];

/**
 * 纯函数：给定五份原文与目标版本，返回每份改后文本、实际变更的文件名、
 * 锚点没命中的文件（`unmoved`）、以及**本来就已经是目标版本**的文件（`aligned`）。
 *
 * `aligned` 与 `unmoved` 必须分开：前者是「不用改」，后者是「想改但改不了」。
 * 混成一个列表就会出现「README 已经是新版本，却被报成锚点缺失」的假失败（S110 实测踩到）。
 */
export function planBump(texts, cur, next) {
  const out = {};
  const changed = [];
  const unmoved = [];
  const aligned = [];
  for (const t of TARGETS) {
    const src = texts[t.file];
    if (typeof src !== 'string') {
      unmoved.push(t.file);
      continue;
    }
    const seen = t.current(src);
    if (seen === next) {
      out[t.file] = src;
      aligned.push(t.file);
      continue;
    }
    if (seen !== cur) {
      // 既不是当前版本也不是目标版本（或干脆没有锚点）——不许当「无需修改」放过。
      out[t.file] = src;
      unmoved.push(t.file);
      continue;
    }
    const dst = t.bump(src, cur, next);
    out[t.file] = dst;
    if (dst === src) unmoved.push(t.file);
    else changed.push(t.file);
  }
  return { next: out, changed, unmoved, aligned };
}

const SELF_TEST = () => {
  const cur = '1.0.0';
  const nxt = '1.0.1';
  const base = {
    'moon.mod': 'name = "walkzzz/torch"\nversion = "1.0.0"\nlicense = "Apache-2.0"\n',
    'README.mbt.md': '版本：`1.0.0`。\n\n```\nmoon add walkzzz/torch@1.0.0\n```\n\n'
      + '已发布到 mooncakes.io（`walkzzz/torch@1.0.0`）。\n历史：`0.1.9` 与 `1.0.0` 之前的句子不动。\n',
    'torch.mbt': 'pub const VERSION : String = "1.0.0"\n\npub fn operator_groups() -> Array[String]\n',
    'docs/usage.md': '版本：`1.0.0`。模块名 `walkzzz/torch`。\n\n```\nmoon add walkzzz/torch@1.0.0\n```\n',
    'testing/moon.mod': 'name = "walkzzz/torch.testing"\n\nimport {\n  "walkzzz/torch@1.0.0",\n  "walkzzz/mtest@0.1.90",\n}\n',
  };
  const r = planBump(base, cur, nxt);
  const allFive = r.changed.length === 5 && r.unmoved.length === 0;
  // 嵌套模块的依赖钉跟着走；mtest 的版本钉子（0.1.90）不许被碰。
  const testingOk = r.next['testing/moon.mod'].includes('"walkzzz/torch@1.0.1"')
    && r.next['testing/moon.mod'].includes('"walkzzz/mtest@0.1.90"');
  const modOk = /^version = "1\.0\.1"$/m.test(r.next['moon.mod']);
  const verOk = r.next['torch.mbt'].includes('pub const VERSION : String = "1.0.1"');
  const usageOk = r.next['docs/usage.md'].includes('版本：`1.0.1`')
    && r.next['docs/usage.md'].includes('moon add walkzzz/torch@1.0.1');
  const readmeOk = r.next['README.mbt.md'].includes('moon add walkzzz/torch@1.0.1')
    && r.next['README.mbt.md'].includes('`walkzzz/torch@1.0.1`');
  // 历史版本句子（`0.1.9`）不许被碰。
  const historyKept = r.next['README.mbt.md'].includes('`0.1.9`');
  // 锚点缺失必须进 unmoved，而不是静默当成「不用改」。
  const broken = { ...base, 'torch.mbt': 'pub const VERSION: String = "n/a"\n' };
  const r2 = planBump(broken, cur, nxt);
  const unmovedCaught = r2.unmoved.includes('torch.mbt') && r2.changed.length === 4;
  // 已经是目标版本的文件必须进 `aligned`，不能报成 unmoved（S110 实测踩到的假失败）。
  const halfDone = { ...base, 'README.mbt.md': base['README.mbt.md'].replaceAll(cur, nxt) };
  const r3 = planBump(halfDone, cur, nxt);
  const alignedKept = r3.aligned.includes('README.mbt.md')
    && !r3.unmoved.includes('README.mbt.md')
    && r3.changed.length === 4;
  const ok = allFive && testingOk && modOk && verOk && usageOk && readmeOk && historyKept && unmovedCaught && alignedKept;

  // S143：命令行是本工具唯一的危险入口——它一次改写四个文件的版本号，而旧实现只取
  // 「第一个不以 -- 开头的参数」，其余一概不看。于是 `--dryrun`（少一个连字符）不是
  // 「试跑」，是**真的写盘**：一个拼写错误就触发了本该被拦住的动作。
  //
  // 子进程探针带护栏（BUMP_SELFTEST_CHILD），否则 `--self-test` 会再 spawn 一次。
  let argvOk = true;
  let argv = { unknown: null, mixed: null };
  if (!process.env.BUMP_SELFTEST_CHILD) {
    const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
    const cli = (a) => spawnSync(process.execPath, [SELF, ...a], {
      encoding: 'utf8',
      env: { ...process.env, BUMP_SELFTEST_CHILD: '1' },
    });
    const text = (x) => `${x.stdout ?? ''}${x.stderr ?? ''}`;
    const unknown = cli(['1.0.2', '--dryrun']);
    const mixed = cli(['1.0.2', '--self-test']);
    argv = { unknown: unknown.status, mixed: mixed.status };
    argvOk =
      unknown.status !== 0 &&
      /unknown argument --dryrun/.test(text(unknown)) &&
      mixed.status !== 0 &&
      /--self-test 不接受/.test(text(mixed));
  }

  return {
    schema: 'bump-version-selftest@1',
    mixingProbes: [['--dry-run']],
    allFive,
    testingOk,
    modOk,
    verOk,
    usageOk,
    readmeOk,
    historyKept,
    unmovedCaught,
    alignedKept,
    argv,
    argvOk,
    ok: ok && argvOk,
  };
};

async function main() {
  const args = parseArgs(process.argv.slice(2), {
    flags: ['dry-run', 'self-test'],
    values: [],
    positional: 1,
  });
  if (!args.ok) rejectArgs('bump_version', args.detail);

  if (args.flags.has('self-test')) {
    // S143：`bump_version 0.1.999 --self-test` 曾经 rc=0——那个版本号一个字节都没核过，
    // 而退出码 0 读起来像「这个号没问题」。自检不读仓库、不写文件，与版本号是两种模式。
    rejectSelfTestMixing('bump_version', args, ['dry-run']);
    const r = SELF_TEST();
    console.log(JSON.stringify(r, null, 2));
    if (!r.ok) process.exit(1);
    return;
  }
  const next = args.positional[0];
  const dry = args.flags.has('dry-run');
  if (!next || !semver(next)) {
    console.error('用法: node scripts/bump_version.mjs <MAJOR.MINOR.PATCH> [--dry-run] [--self-test]');
    process.exit(2);
  }

  const modText = await readFile(MOD, 'utf8');
  const cur = modText.match(/^version\s*=\s*"(\d+\.\d+\.\d+)"/m)?.[1];
  if (!cur) {
    console.error('moon.mod 里找不到 version');
    process.exit(1);
  }
  if (cur === next) {
    console.log(JSON.stringify({
      schema: 'bump-version@2', from: cur, to: next, changed: [], unmoved: [], aligned: [], pending: [],
    }, null, 2));
    return;
  }

  const texts = {
    'moon.mod': modText,
    'README.mbt.md': await readFile(README, 'utf8'),
    'torch.mbt': await readFile(TORCH, 'utf8'),
    'docs/usage.md': await readFile(USAGE, 'utf8'),
    'testing/moon.mod': await readFile(TESTING_MOD, 'utf8'),
  };
  const plan = planBump(texts, cur, next);
  const paths = {
    'moon.mod': MOD,
    'README.mbt.md': README,
    'torch.mbt': TORCH,
    'docs/usage.md': USAGE,
    'testing/moon.mod': TESTING_MOD,
  };
  if (!dry) {
    for (const f of plan.changed) await writeFile(paths[f], plan.next[f], 'utf8');
  }
  // `pkg.generated.mbti` 里也写着 VERSION 的值，但它必须由 `moon info` 重生成；
  // 这里只点名，让调用方知道还差一步（release_ready 也会盯它）。
  const pending = plan.changed.includes('torch.mbt') ? ['moon info（刷新 pkg.generated.mbti 的 VERSION）'] : [];
  console.log(JSON.stringify({
    schema: 'bump-version@2',
    from: cur,
    to: next,
    dryRun: dry,
    changed: plan.changed,
    unmoved: plan.unmoved,
    aligned: plan.aligned,
    pending,
  }, null, 2));
  if (plan.unmoved.length > 0) {
    console.error(`bump 未完成：这些文件里找不到 ${cur} 的「当前版本」锚点 → ${plan.unmoved.join(', ')}`);
    process.exit(1);
  }
}

await main();
