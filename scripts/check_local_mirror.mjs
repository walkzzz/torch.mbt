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
//   R6 CI 里必须**真调用**这个脚本（剥掉 YAML 注释后再看，注释里的引用不算）
//   R7 会 `moon publish` 的工作流必须跑 `--verify-gates`（发布链路上要跑全套自检）
//   R8 被 `gh release create` 归档的发布证据：生产命令不许带 `|| true`，且必须被 `test -s` 断言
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

const EVIDENCE_FILE_RE = /(?:^|\s)>{1,2}\s*([A-Za-z0-9_./-]+\.(?:txt|log|json|csv|md))\b/;
const BARE_FILE_RE = /([A-Za-z0-9_./-]+\.(?:txt|log|json|csv|md))\b/g;

/**
 * R8：**发布证据不许由「不会失败」的命令生成。**
 *
 * `release` job 的三条证据命令全带着 `|| true`：
 *   moon run --release cmd/bench > bench-wasm.txt 2>&1 || true
 * 于是 bench 编译失败时，`bench-wasm.txt` 里躺着的是一段报错文本，而这一步照样是绿的；
 * 紧接着 `gh release create` 把这份「证据」原样传上 GitHub Release。
 *
 * **证据的价值在于它能不能不成立。** 用 `|| true` 兜住，等于把「基准跑了」降级成
 * 「基准被调用过」——和 R1 的「镜子里漏了 5 道门」、R6 的「CI 里只有一行注释」
 * 是同一族的缺陷，只是这次被兜住的不是门，是**门赖以判定的那份输入**。
 *
 * 判据两条：
 *   R8a 被 `gh release create` 归档的文件，其 `> file` 生产行不许带 `|| true`
 *   R8b 每个归档文件必须在工作流里被 `test -s` 断言过（非空）
 *
 * 只对「会归档发布证据的工作流」生效：`ci.yml` 里的重定向不是证据，不参与判定。
 * 边界：这里只认 `|| true`。`set +e` / `cmd; exit 0` 之类的等价写法仍是盲区
 * （`release.yml` 的 `moon publish > publish.log` 就在 `set +e` 下，但那不是证据，
 * 且 409 幂等的分支是有意为之）。
 */
export const evidenceNeverFails = (workflows = {}) => {
  const swallowed = [];
  const unasserted = [];
  for (const [workflow, text] of Object.entries(workflows)) {
    const code = stripYamlComments(text);
    const anchor = /gh\s+release\s+create/.exec(code);
    if (!anchor) continue;
    // 证据文件表就地取自 `gh release create` 之后的参数窗口——不另立一份清单，
    // 否则清单与命令会各自漂移（这正是 R1 的老毛病）。
    const win = code.slice(anchor.index, anchor.index + 600);
    const evidence = new Set();
    for (const m of win.matchAll(BARE_FILE_RE)) evidence.add(path.posix.basename(m[1]));
    if (evidence.size === 0) continue;

    for (const line of code.split('\n')) {
      const r = EVIDENCE_FILE_RE.exec(line);
      if (!r) continue;
      const file = path.posix.basename(r[1]);
      if (!evidence.has(file)) continue;
      if (/\|\|\s*true/.test(line)) swallowed.push({ workflow, file });
    }
    for (const file of [...evidence].sort()) {
      const esc = file.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      // 断言有两种合法写法：shell 的 `test -s <file>`，或交给第十三道门
      // `check_release_evidence.mjs` 做形貌判定（后者强度更高，见 0.1.266）。
      const shellAsserted = new RegExp(`test\\s+-s\\s+"?${esc}"?`).test(code);
      const gateAsserted = new RegExp(`check_release_evidence\\.mjs[^\\n]*\\b${esc}\\b`).test(code);
      if (!shellAsserted && !gateAsserted) unasserted.push({ workflow, file });
    }
  }
  return { swallowed, unasserted };
};

/**
 * R10：`$skip` 表承诺「本地跳过，别处跑」——那句话没有任何判据守着。
 *
 * R1 只保证「每个门要么在镜像清单里、要么在 `$skip` 表里」。把一门从镜像挪进 `$skip` 就合法了，
 * 而 `$skip` 的理由栏写的是「CI 里跑」。如果那一步后来被删掉（或从来没加），这道门就从**所有**
 * 执行路径上消失——R1 绿（它在 skip 表里）、R6 绿（镜像确实调了 quality_gate.ps1）、
 * `check_release_ready` 的六道证据也绿（它们核「门存在」「接了 argv」「有 --self-test」「写进 ci.md」），
 * 没有一条核「正式跑在哪」。
 *
 * 判据：`$skip` 的每道门，必须在某个工作流（剥注释后）里有一行包含 `scripts/<门>.mjs` 且**不含**
 * `--self-test` 的调用。只有 `--self-test` 不算——自检证明「门自己能红」，不证明「有人拿真实产物跑过它」。
 * 这条判据不查「跑出来对不对」，只查「有没有人跑」：**缺席和失败是两件事，前者更安静**。
 */
export const skippedRunsElsewhere = ({ skip, workflows = {} }) => {
  const codes = Object.entries(workflows).map(([name, text]) => [name, stripYamlComments(String(text ?? ''))]);
  const out = [];
  for (const row of skip ?? []) {
    const gate = row.gate;
    const esc = gate.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const callRx = new RegExp(`scripts/${esc}\\.mjs`);
    const hits = [];
    for (const [name, code] of codes) {
      for (const line of code.split('\n')) {
        if (callRx.test(line)) hits.push({ workflow: name, selfTestOnly: /--self-test/.test(line) });
      }
    }
    const real = hits.filter((h) => !h.selfTestOnly);
    if (real.length === 0) {
      out.push({ gate, selfTestOnlyIn: [...new Set(hits.map((h) => h.workflow))].sort() });
    }
  }
  return out;
};

/**
 * R9：镜像里每个 `Invoke-Step` 都得真的能红。
 *
 * `passed steps: 24` 曾经把 `moon version --all` 算进去——那条命令只打印工具链版本，
 * 退出码恒为 0，**一步什么都没验，却让分母多了一**。汇总行是个数字，而数字的含义
 * 由「什么算一步」决定；判据是「这一步有没有可能失败」，不是「它有没有被 Invoke-Step 包起来」。
 *
 * 判据取「块体里出现至少一个会红的命令」：`--check` / `--exit-code` / `--deny-warn` /
 * `node scripts/`（门脚本自己会红）/ `--verify-gates` / `--self-test` / `moon test` / `git diff`。
 */
const ASSERTING_RX = /--check\b|--exit-code|--deny-warn|node\s+"?scripts\/|--verify-gates|--self-test|moon test|coverage|git diff/;

/** 抽出所有 `Invoke-Step "NAME" { ... }` 的块体（按花括号配平，不做完整 PS 解析）。 */
export const stepBlocks = (text) => {
  const src = String(text ?? '');
  const out = [];
  const rx = /Invoke-Step\s+"([^"]+)"\s*\{/g;
  let m;
  while ((m = rx.exec(src)) !== null) {
    let i = rx.lastIndex;
    let depth = 1;
    while (i < src.length && depth > 0) {
      const ch = src[i];
      if (ch === '{') depth += 1;
      else if (ch === '}') depth -= 1;
      i += 1;
    }
    out.push({ name: m[1], body: src.slice(rx.lastIndex, i - 1) });
  }
  return out;
};

/** 返回「被包成一步、但块体里没有任何会红的命令」的步骤名。 */
export const nonAssertingSteps = (text) =>
  stepBlocks(text)
    .filter((s) => !ASSERTING_RX.test(s.body))
    .map((s) => s.name);

export const inspectMirror = ({ mirrorText, gateNames, ciText, docsText, workflows = {} }) => {  const mentioned = gatesMentioned(mirrorText);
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

  // R8：发布证据是不是被兜出来的。
  const { swallowed: swallowedEvidence, unasserted: unassertedEvidence } = evidenceNeverFails(workflows);

  // R9：被包成一步、却不可能变红的步骤（打印、echo、`moon version`）。
  const nonAsserting = nonAssertingSteps(mirrorText);

  // R10：被 `$skip` 豁免的门，必须在某个工作流里真跑过（只有 --self-test 不算）。
  const skippedNeverRuns = skippedRunsElsewhere({ skip, workflows });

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
    publishLackVerifyGates.length === 0 &&
    swallowedEvidence.length === 0 &&
    unassertedEvidence.length === 0 &&
    nonAsserting.length === 0 &&
    skippedNeverRuns.length === 0;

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
    swallowedEvidence,
    unassertedEvidence,
    nonAsserting,
    skippedNeverRuns,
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

  // R8 样本：证据命令带 `|| true`（兜住）vs 不带 `|| true` 且被 `test -s` 断言（成立）。
  const evidenceSwallowed = {
    'release.yml': [
      'jobs:',
      '  release:',
      '    steps:',
      '      - name: Bench snapshot',
      '        run: |',
      '          moon run --release cmd/bench > bench-wasm.txt 2>&1 || true',
      '      - name: Create release with evidence',
      '        run: gh release create "$TAG" bench-wasm.txt',
      '  publish:',
      '    steps:',
      '      - run: node scripts/check_release_ready.mjs --tag "$TAG" --verify-gates',
      '      - run: moon publish',
    ].join('\n'),
  };
  const evidenceAsserted = {
    'release.yml': [
      'jobs:',
      '  release:',
      '    steps:',
      '      - name: Bench snapshot',
      '        run: |',
      '          moon run --release cmd/bench > bench-wasm.txt 2>&1',
      '      - name: Assert evidence',
      '        run: test -s bench-wasm.txt',
      '      - name: Create release with evidence',
      '        run: gh release create "$TAG" bench-wasm.txt',
      '  publish:',
      '    steps:',
      '      - run: node scripts/check_release_ready.mjs --tag "$TAG" --verify-gates',
      '      - run: moon publish',
    ].join('\n'),
  };
  const evidenceUnasserted = {
    'release.yml': [
      'jobs:',
      '  release:',
      '    steps:',
      '      - name: Bench snapshot',
      '        run: moon run --release cmd/bench > bench-wasm.txt 2>&1',
      '      - name: Create release with evidence',
      '        run: gh release create "$TAG" bench-wasm.txt',
    ].join('\n'),
  };
  // 重定向了、带了 `|| true`，但这份文件从不归档——不是发布证据，不许报。
  const evidenceNotArchived = {
    'ci.yml': [
      'jobs:',
      '  quality:',
      '    steps:',
      '      - run: moon test > test.log 2>&1 || true',
    ].join('\n'),
  };
  // 断言交给第十三道门（形貌判定）也算断言过——只要它真的被点名。
  const evidenceGateAsserted = {
    'release.yml': [
      'jobs:',
      '  release:',
      '    steps:',
      '      - run: moon run --release cmd/bench > bench-wasm.txt 2>&1',
      '      - run: node scripts/check_release_evidence.mjs bench-wasm.txt memcheck.txt',
      '      - run: gh release create "$TAG" bench-wasm.txt memcheck.txt',
    ].join('\n'),
  };

  // R10 样本：`$skip` 里的门必须在某个工作流里真跑过一次（只有 --self-test 不够）。
  const gateWorkflows = {
    'ci.yml': [
      '- name: Bench structure',
      '  run: node scripts/check_gamma.mjs coverage.txt --min=60 --min-lib=80',
    ].join('\n'),
  };

  const clean = inspectMirror({ mirrorText: cleanMirror, gateNames: names, ciText, docsText, workflows: { ...publishWorkflows, ...gateWorkflows } });
  const dropped = inspectMirror({
    mirrorText: cleanMirror.replace(/check_beta/g, 'check_other'),
    gateNames: names,
    ciText,
    docsText,
    workflows: gateWorkflows,
  });
  const ghost = inspectMirror({
    mirrorText: `${cleanMirror}\n# scripts/check_ghost.mjs\n`,
    gateNames: names,
    ciText,
    docsText,
    workflows: gateWorkflows,
  });
  const noVerify = inspectMirror({
    mirrorText: cleanMirror.replace(' --verify-gates', ''),
    gateNames: names,
    ciText,
    docsText,
    workflows: gateWorkflows,
  });
  const noReason = inspectMirror({
    mirrorText: cleanMirror.replace('needs real benchmark artifacts', ''),
    gateNames: names,
    ciText,
    docsText,
    workflows: gateWorkflows,
  });
  const looser = inspectMirror({
    mirrorText: cleanMirror.replace('--min-lib=80', '--min-lib=50'),
    gateNames: names,
    ciText,
    docsText,
    workflows: gateWorkflows,
  });
  const undocumented = inspectMirror({
    mirrorText: cleanMirror,
    gateNames: names,
    ciText,
    docsText: '| `scripts/other.mjs` | x |',
    workflows: gateWorkflows,
  });
  // 只出现在注释里的 CI 引用：`grep` 数得到 1，真调用是 0。
  const commentOnly = inspectMirror({
    mirrorText: cleanMirror,
    gateNames: names,
    ciText: '# 本地镜像门禁：`scripts/quality_gate.ps1` 自称「CI 的本地镜像」',
    docsText,
    workflows: gateWorkflows,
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
  // R10：`$skip` 的门在别处真跑才合格；只有 --self-test 或哪儿都没有都必须点名。
  const skippedRunsOk = clean.ok === true && clean.skippedNeverRuns.length === 0;
  const skippedSelfTestOnlyCaught = (() => {
    const r = skippedRunsElsewhere({
      skip: [{ gate: 'check_gamma', reason: 'needs real artifacts' }],
      workflows: { 'ci.yml': '- run: node scripts/check_gamma.mjs --self-test' },
    });
    return r.length === 1 && r[0].gate === 'check_gamma' && r[0].selfTestOnlyIn.join(',') === 'ci.yml';
  })();
  const skippedNeverRunsCaught = (() => {
    const r = skippedRunsElsewhere({ skip: [{ gate: 'check_gamma', reason: 'x' }], workflows: {} });
    return r.length === 1 && r[0].gate === 'check_gamma' && r[0].selfTestOnlyIn.length === 0;
  })();
  // 注释里的调用不算真跑：`# node scripts/check_gamma.mjs …` 必须被判成缺席。
  const skippedCommentOnlyCaught = (() => {
    const r = skippedRunsElsewhere({
      skip: [{ gate: 'check_gamma', reason: 'x' }],
      workflows: { 'ci.yml': '# node scripts/check_gamma.mjs coverage.txt' },
    });
    return r.length === 1;
  })();
  // R7：发布工作流缺 --verify-gates 必须点名；合规样本与非发布工作流不许报。
  const publishCaught = publishersWithoutVerifyGates(publishLacking).join(',') === 'release.yml';
  const publishClean = publishersWithoutVerifyGates(publishWorkflows).length === 0;
  // `moon publish` 只出现在注释里不算「会发布」——这条用例同时守住剥注释这一步。
  const nonPublisherIgnored = publishersWithoutVerifyGates(nonPublisher).length === 0;
  // R8：证据被 `|| true` 兜住必须点名；`|| true` 但没归档的不许报；没断言的必须点名。
  const swallowedRaw = evidenceNeverFails(evidenceSwallowed);
  const evidenceSwallowCaught =
    swallowedRaw.swallowed.length === 1 &&
    swallowedRaw.swallowed[0].file === 'bench-wasm.txt' &&
    swallowedRaw.swallowed[0].workflow === 'release.yml';
  const evidenceClean = (() => {
    const r = evidenceNeverFails(evidenceAsserted);
    return r.swallowed.length === 0 && r.unasserted.length === 0;
  })();
  const evidenceUnassertedCaught = (() => {
    const r = evidenceNeverFails(evidenceUnasserted);
    return r.unasserted.length === 1 && r.unasserted[0].file === 'bench-wasm.txt';
  })();
  const nonEvidenceIgnored = (() => {
    const r = evidenceNeverFails(evidenceNotArchived);
    return r.swallowed.length === 0 && r.unasserted.length === 0;
  })();
  // 交给第十三道门断言也算断言过；但没被它点名的文件仍要报。
  const evidenceGateAccept = (() => {
    const r = evidenceNeverFails(evidenceGateAsserted);
    return r.unasserted.length === 0 && r.swallowed.length === 0;
  })();
  const evidenceGateMiss = (() => {
    const r = evidenceNeverFails({
      'release.yml': evidenceGateAsserted['release.yml'].replace(' memcheck.txt', ''),
    });
    return r.unasserted.length === 1 && r.unasserted[0].file === 'memcheck.txt';
  })();

  // R9：被包成一步却不可能会红的步骤，必须点名；真的能红的块不许误报。
  const fakeStep = [
    'Invoke-Step "moon version --all" {',
    '  & moon version --all',
    '}',
    'Invoke-Step "moon fmt --check" {',
    '  & moon fmt --check',
    '}',
  ].join('\n');
  const fakeReported = nonAssertingSteps(fakeStep);
  const nonAssertingCaught = fakeReported.length === 1 && fakeReported[0] === 'moon version --all';
  // 真实镜像必须一个都不报——这是这条门唯一不会自证的地方：它得看真文件。
  const liveMirrorText = (await readOr(MIRROR)) ?? '';
  const liveNonAsserting = nonAssertingSteps(liveMirrorText);
  const liveStepCount = stepBlocks(liveMirrorText).length;
  const liveNonAssertingClean = liveNonAsserting.length === 0 && liveStepCount >= 8;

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
    evidenceSwallowCaught &&
    evidenceClean &&
    evidenceUnassertedCaught &&
    nonEvidenceIgnored &&
    evidenceGateAccept &&
    evidenceGateMiss &&
    nonAssertingCaught &&
    liveNonAssertingClean &&
    skippedRunsOk &&
    skippedSelfTestOnlyCaught &&
    skippedNeverRunsCaught &&
    skippedCommentOnlyCaught &&
    argvOk;

  console.log(
    JSON.stringify(
      {
        schema: 'local-mirror-selftest@7',
        mixingProbes: [],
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
        evidenceSwallowCaught,
        evidenceClean,
        evidenceUnassertedCaught,
        nonEvidenceIgnored,
        evidenceGateAccept,
        evidenceGateMiss,
        nonAssertingCaught,
        liveNonAsserting,
        liveStepCount,
        liveNonAssertingClean,
        skippedRunsOk,
        skippedSelfTestOnlyCaught,
        skippedNeverRunsCaught,
        skippedCommentOnlyCaught,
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
  if (report.nonAsserting.length) {
    console.error(
      `这些步骤被包成了 Invoke-Step、块体里却没有一条会红的命令（打印也算一步的话，步数就是假的）：${report.nonAsserting.join('、')}`,
    );
  }
  if (report.publishLackVerifyGates.length) {
    console.error(
      `这些工作流会 moon publish、却不跑 --verify-gates（发布链路上十二道门的自检一次都没跑）：${report.publishLackVerifyGates.join('、')}`,
    );
  }
  for (const s of report.swallowedEvidence) {
    console.error(
      `${s.workflow} 里 ${s.file} 由带 || true 的命令生成：证据永远不会失败，等于没有证据`,
    );
  }
  for (const s of report.unassertedEvidence) {    console.error(
      `${s.workflow} 把 ${s.file} 归档成发布证据，却从没用 test -s 断言过它非空`,
    );
  }
  for (const s of report.skippedNeverRuns) {
    const where = s.selfTestOnlyIn.length ? `只在 ${s.selfTestOnlyIn.join('、')} 里跑过 --self-test` : '任何工作流里都没有调用';
    console.error(
      `${s.gate} 被本地镜像 $skip 豁免，理由写的是「CI 里跑」，但${where}——它从所有执行路径上消失了`,
    );
  }
}

process.exit(report.ok ? 0 : 1);
};

if (isMain()) await main();
