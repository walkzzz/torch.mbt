#!/usr/bin/env node
// check_eol.mjs — 换行口径门：同一个文件里不许同时出现 CRLF 与裸 LF。
//
// 用法：node scripts/check_eol.mjs [--self-test] [--fix]
//
// 为什么这是一道门而不是风格问题：
//   「按行替换」类脚本要先决定用哪个换行串去拼旧串。文件一旦混合，用 \n 的匹配不到 CRLF 的行、
//   用 \r\n 的匹配不到裸 LF 的行——两次都在最该报错的地方静默少改一段。
//   2026-12-26（S142）实际踩到过：docs/release-tags.md 是 CRLF，用 LF 旧串 `str.replace` 断言失败，
//   而失败发生在「已经打了 tag」之后，只能 git tag -d 重来。
//
// **判的是索引（提交进仓库的字节），不是工作区。** 本仓 `core.autocrlf=true`，工作区里大量文件
// 被检出成 CRLF 是 git 的正常行为；把工作区换行当缺陷，等于让门禁和 git 自己的检出规则打架。
// `git ls-files --eol` 直接给出 `i/<状态>`（索引）与 `w/<状态>`（工作区），这里只认 `i/`。
// 这条是实测出来的：第一版读工作区，当场把 40 多个正常检出成 CRLF 的文件判成 EC-2。
//
// 两条判据：
//   EC-1  `i/mixed` 即红。这是唯一真正会让脚本随机失败的状态，与平台无关。
//   EC-2  `.csiv/` 之外的文本文件在索引里必须是 LF。仓库主流是 LF（546/553 个文件），
//         一个 `i/crlf` 的文件在 Linux 检出、在 diff 里都是整文件变化。
//         `.csiv/` 里的历史复盘存档豁免——那是不该为门禁改写的历史字节。

import { spawnSync } from 'node:child_process';
import { mkdtemp, rm, mkdir, writeFile, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

/** 统计换行。返回 { crlf, lf }：`lf` 是**裸** LF（不含 CRLF 里的那个 LF）。 */
export function countEol(buf) {
  const b = Buffer.isBuffer(buf) ? buf : Buffer.from(String(buf ?? ''), 'utf8');
  let crlf = 0;
  let bare = 0;
  for (let i = 0; i < b.length; i += 1) {
    if (b[i] === 0x0a) {
      if (i > 0 && b[i - 1] === 0x0d) crlf += 1;
      else bare += 1;
    }
  }
  return { crlf, lf: bare };
}

export function isBinary(buf) {
  const b = Buffer.isBuffer(buf) ? buf : Buffer.from(String(buf ?? ''), 'utf8');
  const n = Math.min(b.length, 8000);
  for (let i = 0; i < n; i += 1) if (b[i] === 0) return true;
  return false;
}

/** 字节级判据（`--fix` 与自检用；正常扫描走 `verdictOfIndex`，命令行更权威）。 */
export function verdictOf({ path, buf }) {
  if (isBinary(buf)) return null;
  const { crlf, lf } = countEol(buf);
  if (crlf === 0 && lf === 0) return null; // 单行、无换行的文件没有口径问题
  if (crlf > 0 && lf > 0) {
    return {
      code: 'EC-1',
      message: `${path}: 混合换行（CRLF ${crlf} 行 / 裸 LF ${lf} 行）——按行替换的脚本会随机漏改`,
    };
  }
  if (crlf > 0 && !path.startsWith('.csiv/')) {
    return {
      code: 'EC-2',
      message: `${path}: 全 CRLF（${crlf} 行）——仓库主流是 LF，全 CRLF 会让 diff 整文件变红`,
    };
  }
  return null;
}

/** 索引状态判据：输入 `git ls-files --eol` 的 `i/` 状态。 */
export function verdictOfIndex({ path, i }) {
  if (i === 'none' || i === '-text' || i === 'unset') return null; // 二进制 / 无换行 / 未设属性
  if (i === 'mixed') {
    return {
      code: 'EC-1',
      message: `${path}: 索引里混合换行——Linux 检出后仍是混合，按行替换的脚本会随机漏改`,
    };
  }
  if (i === 'crlf' && !path.startsWith('.csiv/')) {
    return {
      code: 'EC-2',
      message: `${path}: 索引里是全 CRLF——仓库主流是 LF，这份文件在 diff 里整文件变红`,
    };
  }
  return null;
}

/** 把内容统一成 LF 并返回 **Buffer**（字节安全：走 latin1 单字节往返，不碰非 ASCII 字节）。 */
export function toLf(buf) {
  const s = Buffer.from(buf).toString('latin1').replace(/\r\n/g, '\n');
  return Buffer.from(s, 'latin1');
}

/** 解析 `git ls-files --eol -z`。记录间以 `\0` 分隔，字段间是空格、路径前是 tab。 */
export function parseEolListing(out) {
  return out
    .split('\0')
    .filter((s) => s !== '')
    .map((rec) => {
      const m = rec.match(/^i\/(\S+)\s+w\/(\S+)\s+attr\/(\S*)[ ]*\t([\s\S]*)$/);
      if (!m) return null;
      return { i: m[1], w: m[2], path: m[4] };
    })
    .filter(Boolean);
}

export function listing(root = process.cwd()) {
  const r = spawnSync('git', ['ls-files', '--eol', '-z'], {
    cwd: root,
    encoding: 'buffer',
    maxBuffer: 64 * 1024 * 1024,
  });
  if (r.status !== 0) return null;
  return parseEolListing(r.stdout.toString('utf8'));
}

async function scan(root = process.cwd(), rows = null) {
  const list = rows ?? listing(root);
  if (list === null) {
    return { ok: false, problems: ['git ls-files --eol 失败：本门必须在 git 仓库里跑'], checked: 0, offenders: [] };
  }
  const problems = [];
  const offenders = [];
  for (const row of list) {
    const v = verdictOfIndex(row);
    if (v) {
      problems.push(v.message);
      offenders.push({ path: row.path, code: v.code, i: row.i });
    }
  }
  return { ok: problems.length === 0, problems, checked: list.length, offenders };
}

/**
 * 把索引里有问题的文件在工作区改写成 LF。**不碰索引**——`git add` 由人做，
 * 门禁不替人提交。改写是幂等的：已是 LF 的文件不会被重写。
 */
async function fixAll(root = process.cwd(), rows = null) {
  const { offenders, checked } = await scan(root, rows);
  const fixed = [];
  for (const { path: rel } of offenders) {
    const abs = join(root, rel);
    let buf;
    try {
      buf = await readFile(abs);
    } catch {
      continue;
    }
    const lf = toLf(buf);
    if (lf.equals(buf)) continue;
    await writeFile(abs, lf);
    fixed.push(rel);
  }
  // 复查用**字节判据**，不用索引判据：索引要 `git add` 才会变，用索引复查等于永远红。
  // 这里要回答的是「工作区改写生效了吗」，答案是字节层面的。
  const stillBad = [];
  for (const { path: rel } of offenders) {
    let buf;
    try {
      buf = await readFile(join(root, rel));
    } catch {
      continue;
    }
    if (verdictOf({ path: rel, buf })) stillBad.push(rel);
  }
  return { ok: stillBad.length === 0, checked, fixed, remaining: stillBad };
}

// ---------------------------------------------------------------- self-test

export async function selfTest() {
  const dir = await mkdtemp(join(tmpdir(), 'eol-gate-'));
  const put = async (rel, content) => {
    const abs = join(dir, rel);
    await mkdir(dirname(abs), { recursive: true });
    await writeFile(abs, content);
    return abs;
  };
  const cases = {};
  try {
    // 字节判据（`--fix` 与本地样本用）
    cases.lfOnlyOk = verdictOf({ path: 'docs/a.md', buf: 'a\nb\nc\n' }) === null;
    cases.crlfOutsideCaught = verdictOf({ path: 'docs/b.md', buf: 'a\r\nb\r\n' })?.code === 'EC-2';
    cases.crlfInsideCsivOk = verdictOf({ path: '.csiv/c.md', buf: 'a\r\nb\r\n' }) === null;
    cases.mixedCaught = verdictOf({ path: 'docs/d.md', buf: 'a\r\nb\nc\r\n' })?.code === 'EC-1';
    cases.binarySkipped = verdictOf({ path: 'x.bin', buf: Buffer.from([0x41, 0x00, 0x0a, 0x0d, 0x0a]) }) === null;
    cases.singleLineSkipped = verdictOf({ path: 'docs/e.md', buf: 'no newline here' }) === null;
    cases.emptySkipped = verdictOf({ path: 'docs/f.md', buf: '' }) === null;
    const c = countEol('a\r\nb\nc\r\n');
    cases.countOk = c.crlf === 2 && c.lf === 1;
    cases.toLfOk = toLf(Buffer.from('a\r\nb\nc\r\n')).equals(Buffer.from('a\nb\nc\n'));
    // 非 ASCII 字节不能被换行改写碰坏
    const cn = Buffer.from('张量\r\n矩阵\r\n', 'utf8');
    cases.toLfKeepsUtf8Ok = toLf(cn).equals(Buffer.from('张量\n矩阵\n', 'utf8'));

    // 索引判据（正常扫描走这条）
    cases.indexLfOk = verdictOfIndex({ path: 'docs/a.md', i: 'lf' }) === null;
    cases.indexMixedCaught = verdictOfIndex({ path: 'docs/d.md', i: 'mixed' })?.code === 'EC-1';
    cases.indexCrlfOutsideCaught = verdictOfIndex({ path: 'docs/b.md', i: 'crlf' })?.code === 'EC-2';
    cases.indexCrlfInsideCsivOk = verdictOfIndex({ path: '.csiv/c.md', i: 'crlf' }) === null;
    cases.indexNoneSkipped = verdictOfIndex({ path: 'formal/lean-toolchain', i: 'none' }) === null;

    // `git ls-files --eol -z` 的解析（字段顺序、tab、路径里的空格）
    const parsed = parseEolListing('i/lf w/crlf attr/ \tdocs/a b.md\0i/mixed w/mixed attr/  \tx.json\0');
    cases.parseOk =
      parsed.length === 2 && parsed[0].i === 'lf' && parsed[0].path === 'docs/a b.md' && parsed[1].i === 'mixed';

    // `rejectSelfTestMixing` 的前置判断（S147）：不带 `--self-test` 时能力参数不该被拒。
    // 它是 `process.exit(1)` 的写法，进程内 try/catch 拦不住，只能用子进程问它。
    // 这条断言的价值在于：函数原来只看「extra 有没有出现」，把「我要写文件」当成
    // 「我要和自检一起写文件」——六个旧门都在自检分支里调用，所以这个隐含前提从没被验证过。
    const argvUrl = new URL('./lib/argv.mjs', import.meta.url).href;
    const probeMixing = (argsLiteral) => {
      const code =
        `import { rejectSelfTestMixing } from ${JSON.stringify(argvUrl)};\n` +
        `rejectSelfTestMixing('probe', ${argsLiteral}, ['fix']);\n` +
        `console.log('passed');\n`;
      const r = spawnSync(process.execPath, ['--input-type=module', '-e', code], { encoding: 'utf8' });
      return { status: r.status, out: `${r.stdout ?? ''}${r.stderr ?? ''}` };
    };
    const offProbe = probeMixing("{ flags: new Set(['fix']), values: {}, positional: [] }");
    const onProbe = probeMixing("{ flags: new Set(['self-test', 'fix']), values: {}, positional: [] }");
    cases.mixingGateOffOk = offProbe.status === 0 && /passed/.test(offProbe.out);
    cases.mixingGateOnCaught = onProbe.status === 1 && /--self-test 不接受 --fix/.test(onProbe.out);

    // 端到端：fix 真的把混合与 CRLF 写成 LF，且 `.csiv` 内不动
    const tree = [
      { i: 'mixed', path: 'docs/mixed.md' },
      { i: 'crlf', path: '.csiv/hist.md' },
      { i: 'crlf', path: 'docs/crlf.md' },
    ];
    await put('docs/mixed.md', 'a\r\nb\nc\r\n');
    await put('.csiv/hist.md', 'x\r\ny\r\n');
    await put('docs/crlf.md', 'p\r\nq\r\n');
    const fixOut = await fixAll(dir, tree);
    cases.fixTouchedOk = fixOut.fixed.includes('docs/mixed.md') && fixOut.fixed.includes('docs/crlf.md');
    cases.fixKeptCsivOk = countEol(await readFile(join(dir, '.csiv/hist.md'))).crlf === 2;
    cases.fixRewroteOk =
      countEol(await readFile(join(dir, 'docs/mixed.md'))).crlf === 0 &&
      countEol(await readFile(join(dir, 'docs/crlf.md'))).crlf === 0;
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
  const allOk = Object.values(cases).every((v) => v === true);
  return { schema: 'eol-gate-selftest@1', ok: allOk, mixingProbes: [['--fix']], cases };
}

// ---------------------------------------------------------------------- main

async function main() {
  const args = parseArgs(process.argv.slice(2), { flags: ['self-test', 'fix'] });
  if (!args.ok) rejectArgs('check_eol', args.detail);
  rejectSelfTestMixing('check_eol', args, ['fix']);
  const selfTestFlag = args.flags.has('self-test');
  if (selfTestFlag) {
    const out = await selfTest();
    console.log(JSON.stringify(out, null, 2));
    process.exit(out.ok ? 0 : 1);
  }

  if (args.flags.has('fix')) {
    const r = await fixAll();
    console.log(
      JSON.stringify(
        { schema: 'eol-gate@1', mode: 'fix', checked: r.checked, fixed: r.fixed, remaining: r.remaining, ok: r.ok },
        null,
        2,
      ),
    );
    if (r.remaining.length > 0) {
      console.error(
        `eol gate：已改写 ${r.fixed.length} 个文件的工作区内容，但仍需 \`git add\` 才会进入索引：\n - ` +
          r.remaining.join('\n - '),
      );
      process.exit(1);
    }
    return;
  }

  const r = await scan();
  console.log(
    JSON.stringify(
      { schema: 'eol-gate@1', mode: 'check', checked: r.checked, problems: r.problems, ok: r.ok },
      null,
      2,
    ),
  );
  if (!r.ok) {
    console.error(
      `eol gate 失败：\n - ${r.problems.join('\n - ')}\n修法：node scripts/check_eol.mjs --fix 然后 git add`,
    );
    process.exit(1);
  }
}

main();
