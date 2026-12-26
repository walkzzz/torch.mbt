#!/usr/bin/env node
// check_roadmap_versions.mjs — 每个有 CHANGELOG 块的版本，都必须在 `docs/roadmap.md` 里有出处。
//
// 背景（S203）：`docs/roadmap.md` 自称「本文是申报范围之外的开发排期」，规则里还写着
// 「一个 Sprint 一个版号」「两条执行线各自 append 自己的 section」。但 S70 之后每一轮
// 都只写了 `CHANGELOG.md`，roadmap 停在 0.1.299；更早的一段（0.1.52–0.1.147，96 个版本）
// 干脆从来没写进去过。补完之后一共缺 145 个版本，而**没有任何一道门看得到这件事**：
// `limits-gate` 看 `docs/limits.md`、`errors-gate` 看 `docs/errors.md`，roadmap 一行校验都没有。
//
// 判据刻意只有两条，因为它们各自对应一种真实的腐化方式：
//   V1 缺版本：`CHANGELOG.md` 里有一个 `## [x.y.z]` 块，而 `docs/roadmap.md` 里没有 `0.1.N`
//      —— 这一版的设计过程只存在于 CHANGELOG，读者按 roadmap 检索会漏。
//   V2 头部过期：roadmap 顶部写「版本：0.1.x」而它不等于最新那个 CHANGELOG 块
//      —— 本次发现的正是这一条（0.1.299 / 0.1.358），它比缺版本更隐蔽：数字在，只是旧。
//
// 不做的事：不要求每个版本都在 roadmap 里**单独一节**（Sprint 一节覆盖多版是既成体例），
// 也不核 roadmap 里出现的版本号是否都有 CHANGELOG 块（`0.1.999` 这类示例值是合法的）。
//
// 用法：node scripts/check_roadmap_versions.mjs [--self-test]

import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs, rejectArgs } from './lib/argv.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHANGELOG = path.join(ROOT, 'CHANGELOG.md');
const ROADMAP = path.join(ROOT, 'docs', 'roadmap.md');

const HEAD = /^## \[(\d+\.\d+\.\d+)\]/gm;
const MENTION = /0\.1\.(\d+)(?!\d)/g;
const HEADER = /版本：\s*(\d+\.\d+\.\d+)/;

// `CHANGELOG.md` 里出现过的版本，按文件顺序（最新的在最后写、在最前读，这里不排序）。
export function changelogVersions(text) {
  const out = [];
  for (const m of text.matchAll(HEAD)) {
    if (!out.includes(m[1])) out.push(m[1]);
  }
  return out;
}

// `docs/roadmap.md` 提到过的版本号集合。用 `(?!\d)` 挡住 `0.1.30` 被 `0.1.300` 满足。
export function roadmapMentions(text) {
  const set = new Set();
  for (const m of text.matchAll(MENTION)) set.add(m[1]);
  return set;
}

export function checkRoadmap({ changelog, roadmap }) {
  const versions = changelogVersions(changelog);
  const mentions = roadmapMentions(roadmap);
  const missing = versions.filter((v) => !mentions.has(v.split('.')[2]));
  const newest = versions.length > 0 ? versions[0] : null;
  const header = (roadmap.match(HEADER) ?? [])[1] ?? null;
  const headerStale = header !== null && newest !== null && header !== newest;
  return { versions: versions.length, newest, header, headerStale, missing };
}

function main() {
  const args = parseArgs(process.argv.slice(2), { flags: ['self-test'] });
  if (!args.ok) rejectArgs('check_roadmap_versions', args.detail);

  if (args.flags.has('self-test')) {
    // 自证要同时证明两件事：缺版本抓得到、边界不被子串骗过。
    const changelog = [
      '## [0.1.400]',
      'x',
      '## [0.1.41]',
      'y',
      '## [0.1.40]',
      'z',
    ].join('\n');
    const roadmap = ['版本：0.1.400', '', '本节覆盖 0.1.40 与 0.1.400。'].join('\n');
    const got = checkRoadmap({ changelog, roadmap });
    const misses41 = got.missing.length === 1 && got.missing[0] === '0.1.41';
    const headerOk = got.headerStale === false && got.header === '0.1.400';
    // 头部过期必须报出来（本次的真实腐化方式）。
    const stale = checkRoadmap({
      changelog,
      roadmap: ['版本：0.1.39', '', '0.1.40 0.1.41 0.1.400'].join('\n'),
    });
    const staleCaught = stale.headerStale === true && stale.missing.length === 0;
    const ok = misses41 && headerOk && staleCaught;
    console.log(
      JSON.stringify(
        {
          schema: 'roadmap-versions-gate@1',
          selfTest: true,
          mixingProbes: [],
          missingDetected: got.missing,
          header: got.header,
          headerStale: got.headerStale,
          staleCaught,
          ok,
        },
        null,
        2,
      ),
    );
    if (!ok) process.exit(1);
    return;
  }

  const changelog = readFileSync(CHANGELOG, 'utf8');
  const roadmap = readFileSync(ROADMAP, 'utf8');
  const got = checkRoadmap({ changelog, roadmap });

  const problems = got.missing.map(
    (v) => `CHANGELOG 有 [${v}]，docs/roadmap.md 里没有它的出处`,
  );
  if (got.headerStale) {
    problems.push(
      `docs/roadmap.md 顶部写「版本：${got.header}」，最新 CHANGELOG 块是 ${got.newest}`,
    );
  }

  const ok = problems.length === 0;
  console.log(
    JSON.stringify(
      {
        schema: 'roadmap-versions-gate@1',
        changelogVersions: got.versions,
        newest: got.newest,
        header: got.header,
        missing: got.missing,
        problems,
        ok,
      },
      null,
      2,
    ),
  );
  if (!ok) {
    console.error(`roadmap versions gate 失败：\n - ${problems.join('\n - ')}`);
    process.exit(1);
  }
}

main();
