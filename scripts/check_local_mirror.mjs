#!/usr/bin/env node
// check_local_mirror.mjs — 本地镜像门禁必须真的长得像 CI，而不是像「几轮之前的 CI」。
//
// 背景（0.1.261）：
//   `scripts/quality_gate.ps1` 的文件头自称 "local Windows mirror of the CI quality gates"，
//   并被 `sync_s61.ps1` 当作「推送前一票否决」的关卡。但它镜像的是**第六轮之前的 CI**：
//
//   | 事实 | 结果 |
//   | --- | --- |
//   | `scripts/check_*.mjs` 实际 11 个 | 镜像的 `$gate` 循环只列了 6 个 |
//   | 镜像漏掉 | `check_bench`、`check_convbench`、`check_coverage`、`check_perf_commit`、`check_readme_sync` |
//   | `grep -rn quality_gate` 全仓（除 .ps1 自身） | **0 处** |
//
//   没有人引用它，所以没有人发现它停在 0.1.24x。**镜子照的是旧的我，而我说「本地全绿」。**
//
// 判据（不是「跑得对不对」，而是「清单还在不在」）：
//   R1 镜像里的门 ∪ 显式 `$skip` 表 == 磁盘上的 `scripts/check_*.mjs`（多一个少一个都红）
//   R2 `$skip` 的每一项必须带**非空理由**（豁免必须写出来，不能靠沉默）
//   R3 镜像必须跑 `--verify-gates`（第五、六道证据：逐门自检真的跑通、且认得出空转）
//   R4 镜像出现 `--min` / `--min-lib` 时必须与 CI 同值（本地不许比 CI 松）
//   R5 `docs/ci.md` 必须提到这个脚本（没人知道它存在 = 等于不存在）
//
// 用法：
//   node scripts/check_local_mirror.mjs
//   node scripts/check_local_mirror.mjs --self-test
//
// 退出码：0 一致；1 不一致 / 参数错误。

import { readFile, readdir } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { parseArgs, rejectArgs } from './lib/argv.mjs';

const ROOT = path.resolve(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
  '..',
);
const MIRROR = 'scripts/quality_gate.ps1';
const CI = '.github/workflows/ci.yml';
const DOCS = 'docs/ci.md';
const SPEC = { flags: ['self-test'], values: [], positional: 0 };

const GATE_RE = /scripts\/(check_[A-Za-z0-9_]+)\.mjs/g;
// 镜像把门名列在 `foreach ($gate in @("a", "b"))` 里，跑的时候用 "scripts/$gate.mjs"——
// 变量写法让字面正则可望而不可即。只看字面路径，等于认不出循环里的任何一门（S113 第一版实测）。
const LOOP_RE = /\$gate\s+in\s+@\(([\s\S]*?)\)/g;
const NAME_RE = /['"](check_[A-Za-z0-9_]+)['"]/g;

/** 从一段文本里收集它提到的所有门名：字面路径 + 循环清单。 */
export const gatesMentioned = (text) => {
  const out = new Set();
  for (const m of (text ?? '').matchAll(GATE_RE)) out.add(m[1]);
  for (const m of (text ?? '').matchAll(LOOP_RE)) {
    for (const n of m[1].matchAll(NAME_RE)) out.add(n[1]);
  }
  return out;
};

/**
 * 解析 `$skip = @{ 'check_x' = '理由' ... }`。
 *
 * 为什么要有这张表：`check_bench` / `check_convbench` / `check_perf_commit` 需要真实产物
 * （bench 输出、perf JSON），不能在本地镜像里裸跑。旧做法是**直接不写**——于是「跑不了」
 * 与「忘了」在文本上长得一模一样。现在必须写进来并给出理由，理由为空即红。
 */
export const parseSkipTable = (text) => {
  // 结束的 `}` 允许带缩进：PowerShell 里这张表通常写在 `try { }` 内部，右边多两个空格。
  const m = /\$skip\s*=\s*@\{([\s\S]*?)\n\s*\}/.exec(text ?? '');
  if (!m) return null;
  const body = m[1];
  const rows = [];
  const rowRe = /['"]([A-Za-z0-9_]+)['"]\s*=\s*['"]([^'"]*)['"]/g;
  for (const r of body.matchAll(rowRe)) rows.push({ gate: r[1], reason: r[2].trim() });
  return rows;
};

const thresholds = (text) => {
  const out = {};
  for (const key of ['min', 'min-lib']) {
    const m = new RegExp(`--${key}=(\\d+)`).exec(text ?? '');
    if (m) out[key] = Number(m[1]);
  }
  return out;
};

/**
 * 纯函数：给定四段文本 + 磁盘门名，判断镜像是否仍然「照得见现在的 CI」。
 *
 * 不读真实文件，好让 self-test 用假样本覆盖每条判据——否则这份检查器本身
 * 也只有「在当前仓库上碰巧通过」这一条证据。
 */
/**
 * 剥掉 YAML 注释。
 *
 * 为什么必须剥：S114 实测 `grep -c quality_gate .github/workflows/ci.yml` 得到 **1**，
 * 而真正调用是 **0** —— 那一行是上一轮我自己写的注释「`scripts/quality_gate.ps1` 自称…」。
 * **纸面上的引用比没有引用更危险**：它让 grep 有结果，人一看就以为 CI 里真的在跑。
 */
export const stripYamlComments = (text) =>
  (text ?? '')
    .split(/\r?\n/)
    .map((l) => l.replace(/(^|\s)#.*$/, ''))
    .join('\n');

/**
 * R7：**会执行 `moon publish` 的工作流，必须跑 `--verify-gates`。**
 *
 * R1–R6 全是对 `ci.yml` 说的，而 `ci.yml` 根本不发布。真正把包推上注册表的是
 * `release.yml`，它只跑一道 `check_release_ready.mjs --tag`——十二道门里另外十一道的
 * 自检，在发布链路上一次都没跑过。清单有两只眼睛，一只盯着 `quality_gate.ps1`、
 * 一只盯着 `ci.yml`，没有一只盯着**唯一会发布的那个文件**。
 *
 * 判据按「谁发布谁跑全套自检」写，不认文件名：新增一个会 `moon publish` 的工作流，
 * 同样被这条抓住。`--verify-gates` 一条就顶「十二道门逐个 spawn 一次 --self-test」，
 * 所以它既能补覆盖、又不必把十二道门的正式跑都搬进发布链路（`check_bench` 那三道要真实产物，
 * 发布链路上拿不到）。
 */
export const publishersWithoutVerifyGates = (workflows = {}) => {
  const out = [];
  for (const [file, text] of Object.entries(workflows)) {
    const code = stripYamlComments(text);
    if (!/moon\s+publish/.test(code)) continue;
    if (!/--verify-gates/.test(code)) out.push(file);
  }
  return out.sort();
};

export const inspectMirror = ({ mirrorText, gateNames, ciText, docsText, workflows = {} }) => {
  const mentioned = gatesMentioned(mirrorText);
  const skip = parseSkipTable(mirrorText);
  const skipKeys = new Set((skip ?? []).map((r) => r.gate));

  const disk = new Set(gateNames);
  const known = new Set([...mentioned, ...skipKeys]);

  const missing = [...disk].filter((g) => !known.has(g)).sort();
  const extra = [...known].filter((g) => !disk.has(g)).sort();
  const skipNoReason = (skip ?? [])
    .filter((r) => r.reason.length < 8)
    .map((r) => r.gate)
    .sort();
  const skipTableMissing = skip === null;

  const hasVerifyGates = /--verify-gates/.test(mirrorText ?? '');

  const selfTestRuns = (mirrorText ?? '').match(/--self-test/g)?.length ?? 0;
  // 只要求「至少出现过一次」：镜像把自检写在 `foreach ($gate in @(...))` 的循环体里，
  // 文本上只出现一次却覆盖所有门。真正的强度由 R3（`--verify-gates` 逐门真跑）提供——
  // 若在这里要求「次数 ≥ 门数」，正确写法反而会被判红（S113 第一版实测踩到）。
  const hasSelfTest = selfTestRuns > 0;

  // R6 用剥注释后的 CI 文本：注释里的引用不算「CI 在跑它」。
  const ciCode = stripYamlComments(ciText);
  const ciRunsMirror = /quality_gate\.ps1/.test(ciCode);

  const mir = thresholds(mirrorText);
  const ci = thresholds(ciCode);
  const thresholdDrift = Object.keys(ci)
    .filter((k) => k in mir && mir[k] !== ci[k])
    .map((k) => ({ key: k, mirror: mir[k], ci: ci[k] }));

  const documented = /quality_gate\.ps1/.test(docsText ?? '');

  // R7：唯一会发布的那个工作流有没有跑全套自检。
  const publishLackVerifyGates = publishersWithoutVerifyGates(workflows);

  const ok =
    missing.length === 0 &&
    extra.length === 0 &&
    !skipTableMissing &&
    skipNoReason.length === 0 &&
    hasVerifyGates &&
    hasSelfTest &&
    thresholdDrift.length === 0 &&
    documented &&
    ciRunsMirror &&
    publishLackVerifyGates.length === 0;

  return {
    ok,
    gates: {
      disk: disk.size,
      mirror: mentioned.size,
      skipped: skipKeys.size,
    },
    missing,
    extra,
    skipTableMissing,
    skipNoReason,
    hasVerifyGates,
    selfTestRuns,
    hasSelfTest,
    thresholdDrift,
    documented,
    ciRunsMirror,
    publishLackVerifyGates,
  };
};

const readOr = async (rel) => {
  try {
    return await readFile(path.join(ROOT, rel), 'utf8');
  } catch {
    return null;
  }
};

const diskGates = async () => {
  const files = await readdir(path.join(ROOT, 'scripts'));
  return files
    .filter((f) => /^check_[A-Za-z0-9_]+\.mjs$/.test(f))
    .map((f) => f.slice(0, -4))
    .sort();
};

const SELF_TEST = async () => {
  const names = ['check_alpha', 'check_beta', 'check_gamma'];
  const cleanMirror = [
    'foreach ($gate in @("check_alpha", "check_beta")) {',
    '  & node "scripts/$gate.mjs" --self-test',
    '  & node "scripts/$gate.mjs"',
    '}',
    '$skip = @{',
    '  "check_gamma" = "needs real benchmark artifacts"',
    '}',
    '& node scripts/check_alpha.mjs --verify-gates',
    '& node scripts/check_gamma.mjs --min=60 --min-lib=80',
  ].join('\n');
  const ciText = [
    '- name: Coverage',
    '  run: |',
    '    node scripts/check_gamma.mjs coverage.txt --min=60 --min-lib=80',
    '# 本地镜像门禁也是一张清单：`scripts/quality_gate.ps1` 自称「CI 的本地镜像」',
    '  run: |',
    '    pwsh -NoProfile -File scripts/quality_gate.ps1 -QualityOnly',
  ].join('\n');
  const docsText = '| `scripts/quality_gate.ps1` | 本地镜像 |';
  // R7 样本：会 publish 的工作流只有跑了 --verify-gates 才算合格。
  const publishWorkflows = {
    'release.yml': [
      'jobs:',
      '  verify:',
      '    steps:',
      '      - run: node scripts/check_release_ready.mjs --tag "$TAG" --verify-gates',
      '  publish:',
      '    steps:',
      '      - run: moon publish',
    ].join('\n'),
  };
  const publishLacking = {
    'release.yml': [
      'jobs:',
      '  verify:',
      '    steps:',
      '      - run: node scripts/check_release_ready.mjs --tag "$TAG"',
      '  publish:',
      '    steps:',
      '      - run: moon publish > publish.log 2>&1',
    ].join('\n'),
  };
  const nonPublisher = {
    'docs.yml': 'jobs:\n  x:\n    steps:\n      - run: node scripts/check_scope.mjs\n',
    'release.yml': '# moon publish 会在这里跑（只是注释）\njobs: {}\n',
  };

  const clean = inspectMirror({ mirrorText: cleanMirror, gateNames: names, ciText, docsText, workflows: publishWorkflows });
  const dropped = inspectMirror({
    mirrorText: cleanMirror.replace(/check_beta/g, 'check_other'),
    gateNames: names,
    ciText,
    docsText,
  });
  const ghost = inspectMirror({
    mirrorText: `${cleanMirror}\n# scripts/check_ghost.mjs\n`,
    gateNames: names,
    ciText,
    docsText,
  });
  const noVerify = inspectMirror({
    mirrorText: cleanMirror.replace(' --verify-gates', ''),
    gateNames: names,
    ciText,
    docsText,
  });
  const noReason = inspectMirror({
    mirrorText: cleanMirror.replace('needs real benchmark artifacts', ''),
    gateNames: names,
    ciText,
    docsText,
  });
  const looser = inspectMirror({
    mirrorText: cleanMirror.replace('--min-lib=80', '--min-lib=50'),
    gateNames: names,
    ciText,
    docsText,
  });
  const undocumented = inspectMirror({
    mirrorText: cleanMirror,
    gateNames: names,
    ciText,
    docsText: '| `scripts/other.mjs` | x |',
  });
  // 只出现在注释里的 CI 引用：`grep` 数得到 1，真调用是 0。
  const commentOnly = inspectMirror({
    mirrorText: cleanMirror,
    gateNames: names,
    ciText: '# 本地镜像门禁：`scripts/quality_gate.ps1` 自称「CI 的本地镜像」',
    docsText,
  });

  const cleanOk = clean.ok === true;
  const dropCaught = dropped.ok === false && dropped.missing.includes('check_beta');
  const ghostCaught = ghost.ok === false && ghost.extra.includes('check_ghost');
  const verifyCaught = noVerify.ok === false && noVerify.hasVerifyGates === false;
  const reasonCaught = noReason.ok === false && noReason.skipNoReason.includes('check_gamma');
  const looserCaught =
    looser.ok === false &&
    looser.thresholdDrift.some((d) => d.key === 'min-lib' && d.mirror === 50 && d.ci === 80);
  const docsCaught = undocumented.ok === false && undocumented.documented === false;
  const ciCallOk = clean.ciRunsMirror === true;
  const commentOnlyCaught = commentOnly.ok === false && commentOnly.ciRunsMirror === false;
  // R7：发布工作流缺 --verify-gates 必须点名；合规样本与非发布工作流不许报。
  const publishCaught = publishersWithoutVerifyGates(publishLacking).join(',') === 'release.yml';
  const publishClean = publishersWithoutVerifyGates(publishWorkflows).length === 0;
  // `moon publish` 只出现在注释里不算「会发布」——这条用例同时守住剥注释这一步。
  const nonPublisherIgnored = publishersWithoutVerifyGates(nonPublisher).length === 0;

  // 子进程探针：未知参数必须让流水线停下。带护栏，否则 `--self-test` 会递归。
  let argvOk = true;
  let argvStatus = { unknown: null };
  if (!process.env.LOCAL_MIRROR_SELFTEST_CHILD) {
    const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
    const r = spawnSync(process.execPath, [SELF, '--mirror=x'], {
      encoding: 'utf8',
      env: { ...process.env, LOCAL_MIRROR_SELFTEST_CHILD: '1' },
    });
    argvStatus = { unknown: r.status };
    argvOk = r.status !== 0 && /unknown argument --mirror/.test(`${r.stdout}${r.stderr}`);
  }

  const pass =
    cleanOk &&
    dropCaught &&
    ghostCaught &&
    verifyCaught &&
    reasonCaught &&
    looserCaught &&
    docsCaught &&
    ciCallOk &&
    commentOnlyCaught &&
    publishCaught &&
    publishClean &&
    nonPublisherIgnored &&
    argvOk;

  console.log(
    JSON.stringify(
      {
        schema: 'local-mirror-selftest@3',
        cleanOk,
        dropCaught,
        ghostCaught,
        verifyCaught,
        reasonCaught,
        looserCaught,
        docsCaught,
        ciCallOk,
        commentOnlyCaught,
        publishCaught,
        publishClean,
        nonPublisherIgnored,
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

/** 读 `.github/workflows/` 下所有 yml/yaml，作为 R7 的输入。 */
const workflowFiles = async () => {
  const dir = path.join(ROOT, '.github', 'workflows');
  const out = {};
  let files = [];
  try {
    files = await readdir(dir);
  } catch {
    return out;
  }
  for (const f of files.filter((x) => /\.ya?ml$/.test(x)).sort()) {
    out[f] = await readOr(path.posix.join('.github/workflows', f));
  }
  return out;
};

const main = async () => {
const args = parseArgs(process.argv.slice(2), SPEC);
if (!args.ok) rejectArgs('check_local_mirror', args.detail);

if (args.flags.has('self-test')) {
  process.exit((await SELF_TEST()) ? 0 : 1);
}

const mirrorText = await readOr(MIRROR);
if (mirrorText === null) {
  console.error(`失败：找不到 ${MIRROR}`);
  process.exit(1);
}

const report = inspectMirror({
  mirrorText,
  gateNames: await diskGates(),
  ciText: await readOr(CI),
  docsText: await readOr(DOCS),
  workflows: await workflowFiles(),
});

console.log(JSON.stringify({ schema: 'local-mirror@1', mirror: MIRROR, ...report }, null, 2));

if (!report.ok) {
  if (report.missing.length) {
    console.error(`镜像漏掉这些门（磁盘上有、镜子里既不跑也不豁免）：${report.missing.join('、')}`);
  }
  if (report.extra.length) {
    console.error(`镜像提到磁盘上不存在的门（改了名或已删除？）：${report.extra.join('、')}`);
  }
  if (report.skipTableMissing) {
    console.error('镜像缺少 $skip 表：跑不了的门必须写出来并给理由，不能靠不写');
  }
  if (report.skipNoReason.length) {
    console.error(`$skip 里这些门没有写理由：${report.skipNoReason.join('、')}`);
  }
  if (!report.hasVerifyGates) {
    console.error('镜像从不跑 --verify-gates：逐门自检是否真的跑通过，本地一次都没验证过');
  }
  if (!report.hasSelfTest) {
    console.error("镜像里一次都不跑 --self-test：门只是被调用，从没自证");
  }
  for (const d of report.thresholdDrift) {
    console.error(`阈值漂移 --${d.key}：镜像 ${d.mirror}，CI ${d.ci}（本地不许比 CI 松）`);
  }
  if (!report.documented) {
    console.error(`${DOCS} 没有提到 ${MIRROR}：没人知道它存在，等于不存在`);
  }
  if (report.publishLackVerifyGates.length) {
    console.error(
      `这些工作流会 moon publish、却不跑 --verify-gates（发布链路上十二道门的自检一次都没跑）：${report.publishLackVerifyGates.join('、')}`,
    );
  }
}

process.exit(report.ok ? 0 : 1);
};

if (isMain()) await main();
