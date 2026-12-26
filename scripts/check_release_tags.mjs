#!/usr/bin/env node
// check_release_tags.mjs — 发版号申报表（`docs/release-tags.md`）的自洽门。
//
// 用法：node scripts/check_release_tags.mjs [--self-test]
//
// 为什么这是一道门：
//   这张表是**两条执行线之间唯一的版本号契约**——谁占号、`next` 是多少、上一版发了什么，
//   全靠它。但直到 0.1.303 为止，没有任何一道门读过它（`grep -l release-tags scripts/*.mjs`
//   只命中 `check_eol.mjs` 的注释）。也就是说：表里写错、顺序乱、`next` 忘了推进、
//   `moon.mod` 与表不一致，全都不会让任何门变红。
//
//   这不是假想的风险。S148 实测过一次：`tags.py release` 因为锚点硬编码 `0.1.298`，
//   把 0.1.303 那行插到了表中间（表头仍是 0.1.302）；同一命令误跑两次又插进一条占位行。
//   两次都是人工肉眼发现、人工修——因为没有任何判据会看这张表。
//
// 六条判据：
//   RT-0  `## 当前` 与 `## 已用` 两个小节都在；`当前` 的四键齐全；`已用` 至少一行。
//   RT-1  `已用` 表按版本**严格降序**，且无重复版本。顺序不是排版：读表的人从上往下读，
//         第一个数据行就是「上一版」，中间插一行会让人读错上一版是什么。
//   RT-2  `next` == `已用` 最大版本 patch+1（0.x 期间 PATCH 递增口径）。
//         抓「发了版忘了推进 next」——另一条线会照着旧的 next 再发一次同一个号。
//   RT-3  `claimed` 为 `—` 时 `line`/`at` 必须也为空（半张占号等于没占，占号三字段是一份）；
//         `claimed` 非空时必须等于 `next`（占号只能占下一个号，不能占后面几号里的任意一个）。
//   RT-4  `已用` 每行的「线」与「内容」非空，内容 ≥ 8 字符（`| 0.1.9 | src | 改了点东西 |` 这种
//         写了等于没写；同 `check_local_mirror` 对 skip 理由的口径）。
//   RT-5  `已用` 最大版本 == `moon.mod` 的 version。
//         这是跨文件的一致性：`check_release_ready --tag` 核的是 tag 与 `moon.mod`，
//         这里核的是**表与 `moon.mod`**。两侧各有一个门，中间那一格（发了版忘了登记）才关得上。

import { readFile } from 'node:fs/promises';
import { parseArgs, rejectArgs } from './lib/argv.mjs';

const EMPTY = new Set(['—', '-', '–', '', 'n/a']);

/** 取出 `## <name>` 到下一个 `## ` 之间的正文行（不含标题行）。 */
export function sectionOf(text, name) {
  const src = String(text ?? '');
  const lines = src.split('\n');
  const start = lines.findIndex((l) => l.trim() === `## ${name}`);
  if (start === -1) return null;
  const out = [];
  for (let i = start + 1; i < lines.length; i += 1) {
    if (/^##\s/.test(lines[i].trim())) break;
    out.push(lines[i]);
  }
  return out;
}

/** 把 `| a | b | c |` 拆成 ['a','b','c']；不是表格行返回 null。 */
export function cellsOf(line) {
  const t = String(line ?? '').trim();
  if (!t.startsWith('|') || !t.endsWith('|')) return null;
  return t
    .slice(1, -1)
    .split('|')
    .map((c) => c.trim());
}

const isRuleRow = (cells) => cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c));

/** 解析整张表。缺小节时对应字段为 null，由 RT-0 报出来。 */
export function parseTagsDoc(text) {
  const cur = sectionOf(text, '当前');
  const used = sectionOf(text, '已用');

  let current = null;
  if (cur) {
    const kv = {};
    for (const line of cur) {
      const cells = cellsOf(line);
      if (!cells || cells.length < 2 || isRuleRow(cells)) continue;
      kv[cells[0]] = cells[1];
    }
    current = {
      claimed: kv.claimed ?? null,
      line: kv.line ?? null,
      at: kv.at ?? null,
      next: kv.next ?? null,
    };
  }

  let usedRows = null;
  if (used) {
    usedRows = [];
    for (const line of used) {
      const cells = cellsOf(line);
      if (!cells || isRuleRow(cells)) continue;
      if (cells[0] === '版本') continue; // 表头
      if (cells.length < 3) continue;
      usedRows.push({ version: cells[0], line: cells[1], content: cells[2] });
    }
  }

  return { current, used: usedRows, sectionMissing: [!cur && '当前', !used && '已用'].filter(Boolean) };
}

/** '0.1.303' → [0,1,303]；不是三段数字返回 null。 */
export const semver3 = (v) => {
  const m = /^(\d+)\.(\d+)\.(\d+)$/.exec(String(v ?? '').trim());
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
};

export const cmpVer = (a, b) => {
  const x = semver3(a);
  const y = semver3(b);
  if (!x || !y) return null;
  for (let i = 0; i < 3; i += 1) if (x[i] !== y[i]) return x[i] < y[i] ? -1 : 1;
  return 0;
};

export const bumpPatch = (v) => {
  const t = semver3(v);
  return t ? `${t[0]}.${t[1]}.${t[2] + 1}` : null;
};

/**
 * 判据集合。`moonVersion` 为 null 表示调用方没给（自检里不跨文件），此时跳过 RT-5。
 * 返回 problems 字符串数组，空数组即通过。
 */
export function judgeTags({ current, used, sectionMissing = [], moonVersion = null }) {
  const problems = [];

  // RT-0
  if (sectionMissing.includes('当前')) problems.push('RT-0 缺「## 当前」小节');
  if (sectionMissing.includes('已用')) problems.push('RT-0 缺「## 已用」小节');
  if (current) {
    for (const k of ['claimed', 'line', 'at', 'next']) {
      if (current[k] === null) problems.push(`RT-0 「当前」表缺 ${k} 一行`);
    }
  }
  if (used && used.length === 0) problems.push('RT-0 「已用」表没有数据行');
  if (problems.length > 0 || !current || !used) return problems;

  // RT-4 先看形状，后面的比较才有意义
  for (const r of used) {
    if (!r.line || EMPTY.has(r.line)) problems.push(`RT-4 ${r.version} 那行没写「线」（谁发的、哪条线）`);
    if (!r.content || r.content.length < 8) {
      problems.push(`RT-4 ${r.version} 那行的内容只有 ${r.content?.length ?? 0} 字：「${r.content ?? ''}」——写了等于没写`);
    }
    if (!semver3(r.version)) problems.push(`RT-4 版本号 ${r.version} 不是 x.y.z 三段`);
  }

  // RT-1 严格降序 + 无重复
  for (let i = 0; i < used.length; i += 1) {
    for (let j = i + 1; j < used.length; j += 1) {
      if (used[i].version === used[j].version) {
        problems.push(`RT-1 版本 ${used[i].version} 在「已用」表出现两次（第 ${i + 1} 行与第 ${j + 1} 行）`);
      }
    }
    if (i > 0) {
      const c = cmpVer(used[i - 1].version, used[i].version);
      if (c !== null && c <= 0) {
        problems.push(
          `RT-1 「已用」表不是严格降序：第 ${i} 行 ${used[i - 1].version} 之下一行是 ${used[i].version}` +
            '（新版本一律插在表头；插到中间会让人把上一版读错）',
        );
      }
    }
  }

  // RT-2 next 推进
  const newest = used.map((r) => r.version).filter((v) => semver3(v)).sort((a, b) => cmpVer(b, a))[0] ?? null;
  const expectedNext = newest ? bumpPatch(newest) : null;
  if (current.next === null || !semver3(current.next)) {
    problems.push(`RT-2 next 不是合法版本号：「${current.next ?? ''}」`);
  } else if (expectedNext && current.next !== expectedNext) {
    problems.push(`RT-2 next 是 ${current.next}，但「已用」最大版本是 ${newest}，应推进到 ${expectedNext}`);
  }

  // RT-3 占号三字段是一份
  const claimedEmpty = current.claimed === null || EMPTY.has(current.claimed);
  if (claimedEmpty) {
    if (current.line !== null && !EMPTY.has(current.line)) {
      problems.push(`RT-3 claimed 为空但 line 是「${current.line}」：半张占号等于没占`);
    }
    if (current.at !== null && !EMPTY.has(current.at)) {
      problems.push(`RT-3 claimed 为空但 at 是「${current.at}」：半张占号等于没占`);
    }
  } else {
    if (current.next !== null && current.claimed !== current.next) {
      problems.push(`RT-3 claimed 是 ${current.claimed}，但 next 是 ${current.next}：只能占下一个号`);
    }
    if (current.line === null || EMPTY.has(current.line)) problems.push('RT-3 已占号但没写 line');
    if (current.at === null || EMPTY.has(current.at)) problems.push('RT-3 已占号但没写 at');
  }

  // RT-5 表与 moon.mod 对齐
  if (moonVersion !== null && newest && moonVersion !== newest) {
    problems.push(
      `RT-5 「已用」最大版本是 ${newest}，但 moon.mod 是 ${moonVersion}：` +
        '发了版忘了登记，或 bump 了没发布——两侧各有一个门，中间这一格靠这条',
    );
  }

  return problems;
}

// ---------------------------------------------------------------- self-test

export function selfTest() {
  const cases = {};
  const doc = (claimed, line, at, next, rows) =>
    [
      '# 发版号申报',
      '',
      '## 当前',
      '',
      '| 字段 | 值 |',
      '|---|---|',
      `| claimed | ${claimed} |`,
      `| line | ${line} |`,
      `| at | ${at} |`,
      `| next | ${next} |`,
      '',
      '## 已用',
      '',
      '| 版本 | 线 | 内容 |',
      '|---|---|---|',
      ...rows,
      '',
    ].join('\n');

  const good = doc('—', '—', '—', '0.1.304', [
    '| 0.1.303 | perf/gate | 换行口径落到 .gitattributes（S148） |',
    '| 0.1.302 | perf/gate | 换行口径门 check_eol（S147） |',
  ]);

  const p = parseTagsDoc(good);
  cases.parseCurrentOk = p.current?.next === '0.1.304' && p.current?.claimed === '—';
  cases.parseUsedOk = p.used?.length === 2 && p.used[0].version === '0.1.303';
  cases.headerSkippedOk = p.used?.every((r) => r.version !== '版本');

  cases.goodOk = judgeTags({ ...p, moonVersion: '0.1.303' }).length === 0;

  // RT-1 插到中间
  const mid = parseTagsDoc(
    doc('—', '—', '—', '0.1.304', [
      '| 0.1.303 | perf/gate | 换行口径落到 .gitattributes（S148） |',
      '| 0.1.301 | perf/gate | 第七道覆盖工具侧（S146） |',
      '| 0.1.302 | perf/gate | 换行口径门 check_eol（S147） |',
    ]),
  );
  cases.orderCaught = judgeTags({ ...mid, moonVersion: '0.1.303' }).some((s) => /RT-1/.test(s));

  // 重复版本
  const dup = parseTagsDoc(
    doc('—', '—', '—', '0.1.304', [
      '| 0.1.303 | perf/gate | 换行口径落到 .gitattributes（S148） |',
      '| 0.1.303 | perf/gate | 换行口径落到 .gitattributes（S148） |',
    ]),
  );
  cases.dupCaught = judgeTags({ ...dup, moonVersion: '0.1.303' }).some((s) => /RT-1/.test(s));

  // RT-2 next 忘了推进
  const staleNext = parseTagsDoc(
    doc('—', '—', '—', '0.1.303', ['| 0.1.303 | perf/gate | 换行口径落到 .gitattributes（S148） |']),
  );
  cases.nextCaught = judgeTags({ ...staleNext, moonVersion: '0.1.303' }).some((s) => /RT-2/.test(s));

  // RT-3 半张占号
  const halfClaim = parseTagsDoc(
    doc('0.1.304', 'perf/gate', '—', '0.1.304', ['| 0.1.303 | perf/gate | 换行口径落到 .gitattributes（S148） |']),
  );
  cases.halfClaimCaught = judgeTags({ ...halfClaim, moonVersion: '0.1.303' }).some((s) => /RT-3/.test(s));

  // RT-3 占了非下一个号
  const wrongClaim = parseTagsDoc(
    doc('0.1.305', 'perf/gate', '2026-12-26', '0.1.304', ['| 0.1.303 | perf/gate | 换行口径落到 .gitattributes（S148） |']),
  );
  cases.wrongClaimCaught = judgeTags({ ...wrongClaim, moonVersion: '0.1.303' }).some((s) => /RT-3/.test(s));

  // RT-4 内容太短
  const thin = parseTagsDoc(doc('—', '—', '—', '0.1.304', ['| 0.1.303 | perf/gate | 修了点东西 |']));
  cases.thinCaught = judgeTags({ ...thin, moonVersion: '0.1.303' }).some((s) => /RT-4/.test(s));

  // RT-5 表与 moon.mod 不一致
  cases.moonMismatchCaught = judgeTags({ ...p, moonVersion: '0.1.302' }).some((s) => /RT-5/.test(s));
  cases.moonSkippedOk = judgeTags({ ...p, moonVersion: null }).length === 0;

  // RT-0 缺小节
  const noUsed = parseTagsDoc('## 当前\n\n| 字段 | 值 |\n|---|---|\n| claimed | — |\n| line | — |\n| at | — |\n| next | 0.1.304 |\n');
  cases.missingSectionCaught = judgeTags({ ...noUsed, moonVersion: null }).some((s) => /RT-0/.test(s));

  // 版本比较工具本身
  cases.semverOk = semver3('0.1.9')?.join('.') === '0.1.9' && semver3('0.1') === null;
  cases.cmpOk = cmpVer('0.1.10', '0.1.9') === 1 && cmpVer('0.1.9', '0.1.10') === -1 && cmpVer('0.1.9', '0.1.9') === 0;
  cases.bumpOk = bumpPatch('0.1.999') === '0.1.1000';

  const allOk = Object.values(cases).every((v) => v === true);
  return { schema: 'release-tags-selftest@1', ok: allOk, mixingProbes: [], cases };
}

// ---------------------------------------------------------------------- main

async function main() {
  const args = parseArgs(process.argv.slice(2), { flags: ['self-test'] });
  if (!args.ok) rejectArgs('check_release_tags', args.detail);
  if (args.flags.has('self-test')) {
    const out = selfTest();
    console.log(JSON.stringify(out, null, 2));
    process.exit(out.ok ? 0 : 1);
  }

  let text = null;
  try {
    text = await readFile('docs/release-tags.md', 'utf8');
  } catch {
    text = null;
  }
  if (text === null) {
    console.log(
      JSON.stringify(
        { schema: 'release-tags@1', problems: ['读不到 docs/release-tags.md：这张表是两条线的版本号契约，缺了就不是绿的'], ok: false },
        null,
        2,
      ),
    );
    process.exit(1);
  }

  let moonVersion = null;
  try {
    const mod = await readFile('moon.mod', 'utf8');
    moonVersion = /^\s*version\s*=\s*"([^"]+)"/m.exec(mod)?.[1] ?? null;
  } catch {
    moonVersion = null;
  }

  const parsed = parseTagsDoc(text);
  const problems = judgeTags({ ...parsed, moonVersion });
  const ok = problems.length === 0;
  console.log(
    JSON.stringify(
      {
        schema: 'release-tags@1',
        next: parsed.current?.next ?? null,
        claimed: parsed.current?.claimed ?? null,
        used: parsed.used?.length ?? 0,
        newest: parsed.used?.map((r) => r.version).filter((v) => semver3(v)).sort((a, b) => cmpVer(b, a))[0] ?? null,
        moonVersion,
        problems,
        ok,
      },
      null,
      2,
    ),
  );
  if (!ok) {
    console.error(`release-tags gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();
