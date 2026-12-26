#!/usr/bin/env node
// claim_version.mjs — 发版号申报（占号 / 收号），`docs/release-tags.md` 的读写工具。
//
// 用法：
//   node scripts/claim_version.mjs claim 0.1.308 [--line perf/gate] [--offline]
//   node scripts/claim_version.mjs release 0.1.308 0.1.309 --row "| 0.1.308 | perf/gate | 一句话 |"
//   node scripts/claim_version.mjs --self-test
//
// 为什么要有这个文件（S152）：占号这件事一直靠一份**不入库的临时脚本**（`%TEMP%\tags.py`）。
// 它本轮救过一次命——`claim 0.1.306` 因为先 `git fetch` 读了 `origin/main` 而当场拒掉，
// 避免覆盖 src 线的占号。但「救过命」不等于「有保障」：换台机器、换个人、清一次临时目录，
// 这套四道远端校验就没了，撞号又只能靠 push 冲突暴露。**一个只在某个人的 %TEMP% 里存在的
// 保护，等于没有保护**——所以它要进仓库、要有 `--self-test`、要被 `check_release_ready` 审。
//
// 两条硬规矩：
//   1. `claim` 必须核远端。本地那份表只有一个 `claimed` 槽，两条线各自看到的都是 `—`，
//      结构上核不出撞号；能核的只有 `origin/main` 那份。拿不到远端（离线/浅克隆）时必须
//      显式传 `--offline`，结果里写明「本次未核远端」——不许静默降级成「核过了」。
//   2. `release` 按版本号排序插入。旧版硬编码 `| 0.1.298 |` 当锚点，每个新版本都落在表中间，
//      于是 RT-1（已用表严格降序）每轮都要人再拿一把脚本去重排。

import { readFile, writeFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

const ROOT = path.resolve(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
  '..',
);
const TAGS = path.join(ROOT, 'docs', 'release-tags.md');
const REL = 'docs/release-tags.md';

/** 允许的线名。写错线名等于占号记录指向一个不存在的执行者。 */
export const LINES = ['perf/gate', 'src'];

export const semver = (v) => /^\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(v);

/** `0.1.307` vs `0.1.31` —— 必须按数字比，不能按字符串比。 */
export function cmpVer(a, b) {
  const pa = a.split('.').map(Number);
  const pb = b.split('.').map(Number);
  for (let i = 0; i < 3; i += 1) {
    if (pa[i] !== pb[i]) return pa[i] < pb[i] ? -1 : 1;
  }
  return 0;
}

const cells = (line) => line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());

const sectionOf = (text, name) => {
  const m = text.match(new RegExp(`^##\\s*${name}\\s*$`, 'm'));
  if (!m) return null;
  const start = m.index + m[0].length;
  const rest = text.slice(start);
  const end = rest.search(/^##\s/m);
  return end < 0 ? rest : rest.slice(0, end);
};

/** 读出「当前」四键与「已用」表。缺段/缺键都进 `missing`，不猜默认值。 */
export function parseTags(text) {
  const missing = [];
  const curSec = sectionOf(text, '当前');
  const usedSec = sectionOf(text, '已用');
  if (curSec === null) missing.push('缺「## 当前」段');
  if (usedSec === null) missing.push('缺「## 已用」段');
  const current = { claimed: null, line: null, at: null, next: null };
  for (const raw of (curSec ?? '').split('\n')) {
    if (!raw.trim().startsWith('|')) continue;
    const [k, v] = cells(raw);
    if (k && v !== undefined && k in current) current[k] = v;
  }
  const used = [];
  for (const raw of (usedSec ?? '').split('\n')) {
    if (!raw.trim().startsWith('|')) continue;
    const [version] = cells(raw);
    if (!semver(version)) continue;
    used.push({ version, line: cells(raw)[1] ?? '', content: cells(raw)[2] ?? '' });
  }
  return { current, used, missing };
}

/**
 * 占号判据。全部是「能核的事实」，没有任何一条读时间、读人名或读网络状态。
 *
 * `remote` 为 `null` 表示本次没核远端（调用方已显式 `--offline`）——这时不假装核过，
 * 结果里会带 `remoteChecked: false`，由调用方写进输出。
 */
export function judgeClaim({ version, line, local, remote }) {
  const reasons = [];
  if (!semver(version)) reasons.push(`版本号不是 x.y.z 的形状：${version}`);
  if (!LINES.includes(line)) reasons.push(`线名只能是 ${LINES.join(' / ')}（收到「${line}」）`);

  const maxOf = (used) => used.map((r) => r.version).sort(cmpVer).at(-1) ?? null;
  const lmax = maxOf(local.used);
  if (lmax && cmpVer(version, lmax) <= 0) {
    reasons.push(`${version} 不高于本地已用表的最大版本 ${lmax}：这个号已经发过，不能再用`);
  }
  if (local.current.next && local.current.next !== version) {
    reasons.push(`本地 next 是 ${local.current.next}，与要占的 ${version} 不一致（先读 next 再占号）`);
  }
  const lc = local.current.claimed;
  if (lc && lc !== '—' && lc !== version) {
    reasons.push(`本地已占着 ${lc}：一条线同时只占一个号`);
  }
  if (lc === version && local.current.line && local.current.line !== '—' && local.current.line !== line) {
    reasons.push(`本地 ${version} 已被「${local.current.line}」线占着`);
  }

  if (remote) {
    const rc = remote.current.claimed;
    if (remote.current.next && remote.current.next !== version) {
      reasons.push(`远端 next 是 ${remote.current.next}：${version} 已经过期（远端已推进到更新的号）`);
    }
    if (rc && rc !== '—' && rc !== version) {
      reasons.push(`远端 ${rc} 还被「${remote.current.line}」线占着`);
    }
    if (rc === version && remote.current.line && remote.current.line !== '—' && remote.current.line !== line) {
      reasons.push(`远端 ${version} 已由「${remote.current.line}」线占着：这是撞号，不能覆盖别的线的占号`);
    }
    const rmax = maxOf(remote.used);
    if (rmax && cmpVer(version, rmax) <= 0) {
      reasons.push(`远端已用表最大版本是 ${rmax}：${version} 在远端已经发过`);
    }
  }

  const noop = lc === version && local.current.line === line;
  return { ok: reasons.length === 0, reasons, noop };
}

/**
 * 把一个「已用」行按版本降序插进去。旧版拿 `| 0.1.298 |` 当锚点，新版本总落在表中间，
 * RT-1 每轮都要人再跑一把脚本重排——工具自己该做的事不该交给下一道门去发现。
 */
export function insertUsedRow(text, version, row) {
  const lines = text.split('\n');
  const head = lines.findIndex((l) => l.trim() === '## 已用');
  if (head < 0) return { ok: false, detail: '找不到「## 已用」段' };
  let sep = -1;
  for (let k = head; k < Math.min(lines.length, head + 10); k += 1) {
    if (/^\|\s*-{3,}/.test(lines[k].trim())) { sep = k; break; }
  }
  if (sep < 0) return { ok: false, detail: '「## 已用」下找不到表头分隔线' };
  const rows = [];
  for (let k = sep + 1; k < lines.length && lines[k].trim().startsWith('|'); k += 1) {
    rows.push({ at: k, version: cells(lines[k])[0] });
  }
  if (rows.some((r) => r.version === version)) {
    return { ok: false, detail: `已用表里已经有 ${version}：不重复登记` };
  }
  const firstSmaller = rows.findIndex((r) => cmpVer(r.version, version) < 0);
  const insertAt = firstSmaller < 0 ? (rows.length > 0 ? rows.at(-1).at + 1 : sep + 1) : rows[firstSmaller].at;
  lines.splice(insertAt, 0, row);
  return { ok: true, text: lines.join('\n') };
}

/** 只改「当前」段的四键，其它字节原样保留。 */
export function setCurrent(text, { claimed, line, at, next: nextVer }) {
  const lines = text.split('\n');
  const head = lines.findIndex((l) => l.trim() === '## 当前');
  if (head < 0) return { ok: false, detail: '找不到「## 当前」段' };
  const want = { claimed, line, at, next: nextVer };
  let touched = 0;
  for (let k = head; k < lines.length; k += 1) {
    if (k > head && /^##\s/.test(lines[k])) break;
    const t = lines[k].trim();
    if (!t.startsWith('|')) continue;
    const key = cells(lines[k])[0];
    if (!(key in want) || want[key] === undefined) continue;
    lines[k] = `| ${key} | ${want[key]} |`;
    touched += 1;
  }
  if (touched === 0) return { ok: false, detail: '「## 当前」段里一个键都没改到' };
  return { ok: true, text: lines.join('\n') };
}

const run = (bin, args) => spawnSync(bin, args, { cwd: ROOT, encoding: 'utf8' });

function remoteTagsText() {
  const fetch = run('git', ['fetch', '-q', 'origin']);
  if (fetch.status !== 0) return { ok: false, detail: `git fetch 失败：${(fetch.stderr || '').trim().split('\n')[0]}` };
  const show = run('git', ['show', `origin/main:${REL}`]);
  if (show.status !== 0) return { ok: false, detail: `读 origin/main:${REL} 失败：${(show.stderr || '').trim().split('\n')[0]}` };
  return { ok: true, text: show.stdout };
}

const utc = () => new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');

// ---------------------------------------------------------------------------
// 自检：纯函数，不读文件、不碰 git。
// ---------------------------------------------------------------------------

const SAMPLE = [
  '# 发版号申报',
  '',
  '## 当前',
  '',
  '| 字段 | 值 |',
  '|---|---|',
  '| claimed | — |',
  '| line | — |',
  '| at | — |',
  '| next | 0.1.308 |',
  '',
  '## 已用',
  '',
  '| 版本 | 线 | 内容 |',
  '|---|---|---|',
  '| 0.1.307 | perf/gate | 空批语义钉成回归 |',
  '| 0.1.306 | src + perf/gate | 空维 log_softmax 反向 |',
  '| 0.1.305 | perf/gate | R10 |',
  '',
].join('\n');

export function selfTest() {
  const checks = [];
  const ok = (name) => checks.push({ name, ok: true });

  const p = parseTags(SAMPLE);
  checks.push({ name: 'parseCurrent', ok: p.current.next === '0.1.308' && p.current.claimed === '—' });
  checks.push({ name: 'parseUsed', ok: p.used.length === 3 && p.used[0].version === '0.1.307' });
  const broken = parseTags('## 已用\n| 版本 | 线 | 内容 |\n|---|---|---|\n');
  checks.push({ name: 'missingSectionCaught', ok: broken.missing.some((m) => m.includes('## 当前')) });

  const clean = judgeClaim({
    version: '0.1.308', line: 'perf/gate', local: p,
    remote: { current: { ...p.current }, used: p.used },
  });
  checks.push({ name: 'cleanOk', ok: clean.ok && clean.reasons.length === 0 });

  const stale = judgeClaim({
    version: '0.1.307', line: 'perf/gate', local: p,
    remote: { current: { ...p.current }, used: p.used },
  });
  checks.push({
    name: 'usedVersionCaught',
    ok: !stale.ok && stale.reasons.some((r) => r.includes('已经发过')),
  });

  const collide = judgeClaim({
    version: '0.1.308', line: 'perf/gate', local: p,
    remote: { current: { claimed: '0.1.308', line: 'src', at: 'x', next: '0.1.308' }, used: p.used },
  });
  checks.push({
    name: 'remoteCollisionCaught',
    ok: !collide.ok && collide.reasons.some((r) => r.includes('这是撞号')),
  });

  const moved = judgeClaim({
    version: '0.1.308', line: 'perf/gate', local: p,
    remote: { current: { claimed: '—', line: '—', at: '—', next: '0.1.309' }, used: p.used },
  });
  checks.push({ name: 'remoteNextMovedCaught', ok: !moved.ok && moved.reasons.some((r) => r.includes('已经过期')) });

  const doubleClaim = judgeClaim({
    version: '0.1.308', line: 'perf/gate', local: p,
    remote: { current: { claimed: '0.1.309', line: 'src', at: 'x', next: '0.1.308' }, used: p.used },
  });
  checks.push({ name: 'remoteHeldByOtherCaught', ok: !doubleClaim.ok && doubleClaim.reasons.some((r) => r.includes('还被')) });

  const localBusy = judgeClaim({
    version: '0.1.308', line: 'perf/gate',
    local: { current: { claimed: '0.1.309', line: 'perf/gate', at: 'x', next: '0.1.308' }, used: p.used },
    remote: null,
  });
  checks.push({ name: 'localOneSlotCaught', ok: !localBusy.ok && localBusy.reasons.some((r) => r.includes('只占一个号')) });

  const badLine = judgeClaim({ version: '0.1.308', line: 'perf', local: p, remote: null });
  checks.push({ name: 'badLineCaught', ok: !badLine.ok && badLine.reasons.some((r) => r.includes('线名只能是')) });

  const badVersion = judgeClaim({ version: '0.1', line: 'perf/gate', local: p, remote: null });
  checks.push({ name: 'badVersionCaught', ok: !badVersion.ok && badVersion.reasons.some((r) => r.includes('x.y.z')) });

  const noop = judgeClaim({
    version: '0.1.308', line: 'perf/gate',
    local: { current: { claimed: '0.1.308', line: 'perf/gate', at: 'x', next: '0.1.308' }, used: p.used },
    remote: null,
  });
  checks.push({ name: 'noopDetected', ok: noop.ok && noop.noop === true });

  const insTop = insertUsedRow(SAMPLE, '0.1.308', '| 0.1.308 | perf/gate | 新 |');
  const topLines = insTop.ok ? insTop.text.split('\n') : [];
  const i308 = topLines.findIndex((l) => l.startsWith('| 0.1.308'));
  const i307 = topLines.findIndex((l) => l.startsWith('| 0.1.307'));
  checks.push({ name: 'insertAtTop', ok: insTop.ok && i308 >= 0 && i308 < i307 });

  // 「中间插入」要用一段有真实间隔的表来测：相邻版本差 1 时，任何第三个数都只能落在表头或表尾。
  // 这里模拟补录历史号：表里有 0.1.307 / 0.1.300 / 0.1.299，补进来的 0.1.305 必须落在 307 与 300 之间。
  const GAPPED = [
    '## 已用', '', '| 版本 | 线 | 内容 |', '|---|---|---|',
    '| 0.1.307 | perf/gate | 顶 |', '| 0.1.300 | src | 中 |', '| 0.1.299 | src | 底 |', '',
  ].join('\n');
  const insMid = insertUsedRow(GAPPED, '0.1.305', '| 0.1.305 | perf/gate | 补 |');
  const midLines = insMid.ok ? insMid.text.split('\n') : [];
  const iMid = midLines.findIndex((l) => l.startsWith('| 0.1.305 '));
  const iTop = midLines.findIndex((l) => l.startsWith('| 0.1.307 '));
  const i300 = midLines.findIndex((l) => l.startsWith('| 0.1.300 '));
  checks.push({ name: 'insertInMiddle', ok: insMid.ok && iMid > iTop && iMid < i300 });

  const insDup = insertUsedRow(SAMPLE, '0.1.306', '| 0.1.306 | src | 重复 |');
  checks.push({ name: 'insertDuplicateRefused', ok: !insDup.ok && insDup.detail.includes('不重复登记') });

  const setCur = setCurrent(SAMPLE, { claimed: '0.1.308', line: 'perf/gate', at: 'T', next: '0.1.308' });
  const re = setCur.ok ? parseTags(setCur.text) : { current: {} };
  checks.push({
    name: 'setCurrentWritesFourKeys',
    ok: setCur.ok && re.current.claimed === '0.1.308' && re.current.line === 'perf/gate'
      && re.current.at === 'T' && re.current.next === '0.1.308',
  });

  const failed = checks.filter((c) => !c.ok);
  return {
    schema: 'claim-version-selftest@1',
    // 第七道证据：自检与「真跑」的混用面必须显式声明，否则 `claim 0.1.999 --self-test`
    // 会被读成「这个号核过了」。探针就是一个真会被拒的组合。
    mixingProbes: [['claim', '0.1.999']],
    ok: failed.length === 0,
    checks,
    failed: failed.map((c) => c.name),
  };
}

// ---------------------------------------------------------------------------

async function main() {
  const argv = process.argv.slice(2);
  const args = parseArgs(argv, {
    flags: ['self-test', 'offline', 'dry-run'],
    values: ['line', 'row'],
    positional: 3,
  });
  if (!args.ok) rejectArgs('claim_version', args.detail);
  rejectSelfTestMixing('claim_version', args, ['offline', 'dry-run', 'line', 'row']);

  if (args.flags.has('self-test')) {
    const st = selfTest();
    console.log(JSON.stringify(st, null, 2));
    process.exit(st.ok ? 0 : 1);
  }

  const [cmd, version, nextVer] = args.positional;
  const line = args.values.line ?? 'perf/gate';
  if (cmd !== 'claim' && cmd !== 'release') {
    rejectArgs('claim_version', `子命令只能是 claim 或 release（收到「${cmd ?? ''}」）`);
  }
  if (!semver(version)) rejectArgs('claim_version', `版本号必须是 x.y.z（收到「${version}」）`);

  const text = await readFile(TAGS, 'utf8');
  const local = parseTags(text);
  if (local.missing.length > 0) rejectArgs('claim_version', `发版号表结构不完整：${local.missing.join('；')}`);

  const offline = args.flags.has('offline');
  let remote = null;
  let remoteDetail = '本次未核远端（--offline）';
  if (!offline) {
    const r = remoteTagsText();
    if (!r.ok) {
      rejectArgs(
        'claim_version',
        `${r.detail}。拿不到远端就核不出撞号——确认是离线环境再显式加 --offline，` +
          '输出里会写明「本次未核远端」，不会当成核过了',
      );
    }
    remote = parseTags(r.text);
    remoteDetail = '已核 origin/main';
  }

  if (cmd === 'claim') {
    const verdict = judgeClaim({ version, line, local, remote });
    if (!verdict.ok) {
      console.log(JSON.stringify({
        schema: 'claim-version@1', action: 'claim', version, line, ok: false,
        remoteChecked: !offline, remoteDetail, reasons: verdict.reasons, changed: false,
      }, null, 2));
      process.exit(2);
    }
    if (verdict.noop) {
      console.log(JSON.stringify({
        schema: 'claim-version@1', action: 'claim', version, line, ok: true, noop: true,
        remoteChecked: !offline, remoteDetail, changed: false,
      }, null, 2));
      return;
    }
    const nextText = setCurrent(text, { claimed: version, line, at: utc(), next: local.current.next });
    if (!nextText.ok) rejectArgs('claim_version', nextText.detail);
    if (!args.flags.has('dry-run')) await writeFile(TAGS, nextText.text, 'utf8');
    console.log(JSON.stringify({
      schema: 'claim-version@1', action: 'claim', version, line, ok: true,
      remoteChecked: !offline, remoteDetail, changed: !args.flags.has('dry-run'),
      dryRun: args.flags.has('dry-run'),
      hint: '只改本文件，不动 moon.mod；单独提交并 push 之后再跑门禁',
    }, null, 2));
    return;
  }

  // release
  if (!semver(nextVer)) rejectArgs('claim_version', `release 的第二个位置参数是新的 next（x.y.z），收到「${nextVer ?? ''}」`);
  const row = args.values.row;
  if (!row || !/^\|\s*\d+\.\d+\.\d+\s*\|/.test(row)) {
    rejectArgs('claim_version', 'release 必须给 --row "| 版本 | 线 | 内容 |"，且第一格是版本号');
  }
  if (cmpVer(nextVer, version) <= 0) {
    rejectArgs('claim_version', `next（${nextVer}）必须大于本次发布的 ${version}`);
  }
  const verdict = judgeClaim({ version, line, local, remote });
  if (!verdict.ok) {
    console.log(JSON.stringify({
      schema: 'claim-version@1', action: 'release', version, line, ok: false,
      remoteChecked: !offline, remoteDetail, reasons: verdict.reasons, changed: false,
    }, null, 2));
    process.exit(2);
  }
  const withRow = insertUsedRow(text, version, row);
  if (!withRow.ok) rejectArgs('claim_version', withRow.detail);
  const cleared = setCurrent(withRow.text, { claimed: '—', line: '—', at: '—', next: nextVer });
  if (!cleared.ok) rejectArgs('claim_version', cleared.detail);
  if (!args.flags.has('dry-run')) await writeFile(TAGS, cleared.text, 'utf8');
  console.log(JSON.stringify({
    schema: 'claim-version@1', action: 'release', version, next: nextVer, line, ok: true,
    remoteChecked: !offline, remoteDetail, changed: !args.flags.has('dry-run'),
    dryRun: args.flags.has('dry-run'),
  }, null, 2));
}

// 只有在「被当脚本跑」时才执行 CLI。`import` 必须是安全的：台账里那条 major
// （「唯一不可 import 的门：顶层 await main() + 函数内 process.exit」）就是忘了这一点——
// 谁想复用它的判据函数，就必须顺带跑一次发布检查，`--self-test` 也因此只能靠 spawn 子进程。
const isMain = process.argv[1]
  && import.meta.url === pathToFileURL(process.argv[1]).href;

if (isMain) {
  main().catch((e) => {
    console.error(`claim_version 失败：${e?.message ?? e}`);
    process.exit(1);
  });
}
