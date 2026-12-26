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
// **判的是索引与工作区两个状态，各管各的事。**
//   索引（`i/`）：提交进仓库的字节，别人检出后看到的就是这些。
//   工作区（`w/`）：脚本真正读的那份内容——`fs.readFileSync` 不看索引。
// 只判索引会漏掉「已改未 add」的窗口：那段时间工作区是混合的，任何按行匹配的脚本
// 都跑在故障态上，而门是绿的（S148 实测：本仓 .gitignore / docs/ci.md /
// docs/perf-commitment.md 三个文件工作区混合，上一轮的门判绿）。
// 工作区**全** CRLF 不判——那是 `core.autocrlf=true` 的正常检出，不是缺陷；
// 这条口径的根治办法是 `.gitattributes` 里的 `eol=lf`（EC-4 核它），不是门禁去骂 git。
//
// 四条判据：
//   EC-1  `i/mixed` 即红。这是唯一真正会让脚本随机失败的状态，与平台无关。
//   EC-2  文本文件在索引里必须是 LF。一条 `i/crlf` 的文件在 Linux 检出、在 diff 里
//         都是整文件变化。**没有豁免**——早期给 `.csiv/` 的 4 份历史存档开过口子，
//         那是「口径依赖机器」留下的债，`.gitattributes` 落地后一并还掉。
//   EC-3  `w/mixed` 即红。索引干净但工作区混合＝还没 add，此刻脚本就是坏的。
//   EC-4  `.gitattributes` 必须存在且钉死 `eol=lf`。没有它，上面三条都只是
//         「这台机器上的巧合」：换一个人、换一台机器，检出语义就变了。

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
  if (crlf > 0) {
    return {
      code: 'EC-2',
      message: `${path}: 全 CRLF（${crlf} 行）——仓库口径是 LF，全 CRLF 会让 diff 整文件变红`,
    };
  }
  return null;
}

/**
 * 索引与工作区状态判据：输入 `git ls-files --eol` 的 `i/` 与 `w/` 两个状态。
 *
 * 为什么两个都要看：脚本读的是**工作区**文件，所以工作区混合才是「按行替换会漏改」
 * 的直接原因；索引混合则是「别人检出后也混合」的源头。只判索引会漏掉「已改未 add」
 * 的窗口——那段时间工作区是混合的，任何读文件的脚本都跑在故障态上，而门全绿。
 *
 * 工作区全 CRLF **不判**：`core.autocrlf=true` 下那是 git 的正常检出，不是缺陷。
 */
export function verdictOfIndex({ path, i, w }) {
  if (i === 'none' || i === '-text' || i === 'unset') return null; // 二进制 / 无换行 / 未设属性
  if (i === 'mixed') {
    return {
      code: 'EC-1',
      message: `${path}: 索引里混合换行——Linux 检出后仍是混合，按行替换的脚本会随机漏改`,
    };
  }
  if (w === 'mixed') {
    return {
      code: 'EC-3',
      message: `${path}: 工作区文件混合换行（索引是 ${i}）——脚本读的是工作区，现在就是故障态；\`git add\` 之前先跑 \`--fix\``,
    };
  }
  if (i === 'crlf') {
    return {
      code: 'EC-2',
      message: `${path}: 索引里是全 CRLF——仓库口径是 LF，这份文件在 diff 里整文件变红`,
    };
  }
  return null;
}

/**
 * EC-4：`.gitattributes` 必须存在，且含一条 `eol=lf` 规则。
 *
 * 为什么它比前三条更靠前：EC-1/EC-2/EC-3 判的是「现在这几个字节对不对」，
 * 这一条判的是「明天换一台机器还对不对」。缺了它，`core.autocrlf=true` 的机器
 * 检出全 CRLF，仓库里所有按 `\n` 拼旧串的脚本又会静默漏改——而这台机器
 * （Windows 默认配置）就是 autocrlf=true。
 */
export function verdictOfAttributes(text) {
  if (text === null || text === undefined) {
    return {
      code: 'EC-4',
      message:
        '缺 .gitattributes：换行口径没有钉死，检出语义随每台机器的 core.autocrlf 变；' +
        '应写入 `* text=auto eol=lf`',
    };
  }
  if (!/^\s*\S.*\beol\s*=\s*lf\b/m.test(text)) {
    return {
      code: 'EC-4',
      message: '.gitattributes 里没有 `eol=lf` 规则：索引可以是 LF，但检出仍是 CRLF，脚本照样漏改',
    };
  }
  return null;
}

/** 把内容统一成 LF 并返回 **Buffer**（字节安全：走 latin1 单字节往返，不碰非 ASCII 字节）。 */
export function toLf(buf) {
  const s = Buffer.from(buf).toString('latin1').replace(/\r\n/g, '\n');
  return Buffer.from(s, 'latin1');
}

/**
 * 解析 `git ls-files --eol -z`。记录间以 `\0` 分隔，字段间是空格、路径前是 tab。
 *
 * `attr/` 字段可达 tab 为止，**里面可以带空格**：一旦仓库有了 `.gitattributes`，
 * 这里变成 `attr/text eol=lf` 这类多值。S148 第一版正则写的是 `attr\/(\S*)`
 * 再接 `[ ]*\t`，只认空属性或无空格属性，于是所有受属性管辖的文件整行匹配失败、
 * 被 `filter(Boolean)` 静默丢掉——`checked` 从 555 掉到 0，而门照样报绿。
 */
export function parseEolListing(out) {
  return out
    .split('\0')
    .filter((s) => s !== '')
    .map((rec) => {
      const m = rec.match(/^i\/(\S+)\s+w\/(\S+)\s+attr\/([^\t]*)\t([\s\S]*)$/);
      if (!m) return null;
      return { i: m[1], w: m[2], attr: m[3].trim(), path: m[4] };
    })
    .filter(Boolean);
}

/** 返回 `{ rows, total }`：`total` 是 git 输出里非空记录数，用来发现解析丢行。 */
export function listing(root = process.cwd()) {
  const r = spawnSync('git', ['ls-files', '--eol', '-z'], {
    cwd: root,
    encoding: 'buffer',
    maxBuffer: 64 * 1024 * 1024,
  });
  if (r.status !== 0) return null;
  const out = r.stdout.toString('utf8');
  const total = out.split('\0').filter((s) => s !== '').length;
  return { rows: parseEolListing(out), total };
}

/**
 * EC-6：`.ps1` 必须带 UTF-8 BOM。
 *
 * Windows PowerShell 5.1 对**无 BOM** 的文件按本地代码页（简体中文机器上是 GBK）解码。
 * 中文注释是 3 字节的 UTF-8 序列，GBK 会把尾字节和紧随其后的 `"` 拼成一个双字节汉字，
 * 于是引号消失、脚本直接 parse error。S148 实测：`quality_gate.ps1` 在 PS 5.1 下报
 * `Unexpected token '}'` / `The assignment expression is not valid`，在 pwsh 7 下正常——
 * 差别只在解释器默认编码。BOM 让两个解释器都按 UTF-8 读。
 */
export function verdictOfBom({ path, buf }) {
  if (!/\.ps1$/i.test(path)) return null;
  const b = Buffer.isBuffer(buf) ? buf : Buffer.from(buf ?? '');
  if (b.length >= 3 && b[0] === 0xef && b[1] === 0xbb && b[2] === 0xbf) return null;
  return {
    code: 'EC-6',
    message:
      `${path}: .ps1 缺 UTF-8 BOM——Windows PowerShell 5.1 会按本地代码页解码，` +
      '中文注释里的字节会把后面的引号吃掉，脚本直接 parse error（pwsh 7 下却正常）',
  };
}

async function scan(root = process.cwd(), rows = null, attrsText = undefined, declaredTotal = null) {
  let list = rows;
  let total = declaredTotal;
  if (list === null) {
    const l = listing(root);
    if (l === null) {
      return { ok: false, problems: ['git ls-files --eol 失败：本门必须在 git 仓库里跑'], checked: 0, offenders: [] };
    }
    list = l.rows;
    total = l.total;
  }
  const problems = [];
  const offenders = [];

  // EC-5：判据自己的输入被截断时，「0 问题」不代表干净。
  // 这条不是为了抓某个坏文件，而是为了抓「门读不到东西还报绿」这一类——
  // S148 实测过：解析器对着带属性的记录全部匹配失败，我看到的输出是
  // `checked: 0, problems: [], ok: true`，一整个仓库被当成没有文件。
  if (total !== null && list.length !== total) {
    problems.push(
      `解析丢了 ${total - list.length}/${total} 条 git ls-files 记录——记录形状变了、判据没跟上；` +
        '此时的「0 问题」只是没看见，不是干净',
    );
    offenders.push({ path: '(git ls-files 解析)', code: 'EC-5' });
  }

  // EC-4 先判：口径没钉死时，后面三条的绿只是这台机器上的巧合。
  let attrs = attrsText;
  if (attrs === undefined) {
    try {
      attrs = await readFile(join(root, '.gitattributes'), 'utf8');
    } catch {
      attrs = null;
    }
  }
  const av = verdictOfAttributes(attrs);
  if (av) {
    problems.push(av.message);
    offenders.push({ path: '.gitattributes', code: av.code, message: av.message });
  }

  for (const row of list) {
    const v = verdictOfIndex(row);
    if (v) {
      problems.push(v.message);
      offenders.push({ path: row.path, code: v.code, i: row.i, w: row.w });
    }
    if (/\.ps1$/i.test(row.path)) {
      let buf = null;
      try {
        buf = await readFile(join(root, row.path));
      } catch {
        buf = null;
      }
      if (buf !== null) {
        const bv = verdictOfBom({ path: row.path, buf });
        if (bv) {
          problems.push(bv.message);
          offenders.push({ path: row.path, code: bv.code, message: bv.message });
        }
      }
    }
  }
  return { ok: problems.length === 0, problems, checked: list.length, offenders };
}

/**
 * 把索引里有问题的文件在工作区改写成 LF。**不碰索引**——`git add` 由人做，
 * 门禁不替人提交。改写是幂等的：已是 LF 的文件不会被重写。
 */
async function fixAll(root = process.cwd(), rows = null, attrsText = undefined) {
  const { offenders, checked } = await scan(root, rows, attrsText);
  // EC-4 / EC-5 都不是改写能解决的事（得人写规则 / 修解析器），单独报，不混进 fixed/remaining
  const attrProblem = offenders.find((o) => o.code === 'EC-4') ?? null;
  const parseDrop = offenders.some((o) => o.code === 'EC-5');
  const bomOffenders = offenders.filter((o) => o.code === 'EC-6');
  const fileOffenders = offenders.filter((o) => !['EC-4', 'EC-5', 'EC-6'].includes(o.code));
  const fixed = [];
  // EC-6 修法是补一个 BOM（纯前缀，不动正文）
  for (const { path: rel } of bomOffenders) {
    const abs = join(root, rel);
    let buf;
    try {
      buf = await readFile(abs);
    } catch {
      continue;
    }
    if (verdictOfBom({ path: rel, buf }) === null) continue;
    await writeFile(abs, Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), buf]));
    fixed.push(rel);
  }
  for (const { path: rel } of fileOffenders) {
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
  for (const { path: rel } of fileOffenders) {
    let buf;
    try {
      buf = await readFile(join(root, rel));
    } catch {
      continue;
    }
    if (verdictOf({ path: rel, buf })) stillBad.push(rel);
  }
  // BOM 也复查一遍：补 BOM 与改换行是两个独立动作，谁没生效都要报
  for (const { path: rel } of bomOffenders) {
    let buf;
    try {
      buf = await readFile(join(root, rel));
    } catch {
      continue;
    }
    if (verdictOfBom({ path: rel, buf }) && !stillBad.includes(rel)) stillBad.push(rel);
  }
  return {
    ok: stillBad.length === 0 && attrProblem === null && !parseDrop,
    checked,
    fixed,
    remaining: stillBad,
    attrProblem: attrProblem?.message ?? null,
    parseDrop,
  };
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
  const ATTRS = '* text=auto eol=lf\n';
  try {
    // 字节判据（`--fix` 与本地样本用）
    cases.lfOnlyOk = verdictOf({ path: 'docs/a.md', buf: 'a\nb\nc\n' }) === null;
    cases.crlfOutsideCaught = verdictOf({ path: 'docs/b.md', buf: 'a\r\nb\r\n' })?.code === 'EC-2';
    // 没有豁免：`.csiv/` 的 CRLF 历史存档也判（口径依赖机器留下的债，S148 还掉）
    cases.crlfAnywhereCaught = verdictOf({ path: '.csiv/c.md', buf: 'a\r\nb\r\n' })?.code === 'EC-2';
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
    cases.indexCrlfAnywhereCaught = verdictOfIndex({ path: '.csiv/c.md', i: 'crlf' })?.code === 'EC-2';
    cases.indexNoneSkipped = verdictOfIndex({ path: 'formal/lean-toolchain', i: 'none' }) === null;
    // EC-3：索引干净、工作区混合 —— 「已改未 add」的窗口，脚本读的就是这份内容
    cases.workMixedCaught = verdictOfIndex({ path: 'docs/g.md', i: 'lf', w: 'mixed' })?.code === 'EC-3';
    // 工作区全 CRLF 不判：`core.autocrlf=true` 下那是 git 的正常检出
    cases.workCrlfOk = verdictOfIndex({ path: 'docs/h.md', i: 'lf', w: 'crlf' }) === null;
    // 索引和工作区都混合时报索引（源头），不报 EC-3
    cases.indexMixedBeatsWork = verdictOfIndex({ path: 'docs/i.md', i: 'mixed', w: 'mixed' })?.code === 'EC-1';

    // EC-4：口径钉死没有
    cases.attrMissingCaught = verdictOfAttributes(null)?.code === 'EC-4';
    cases.attrNoLfCaught = verdictOfAttributes('* text=auto\n')?.code === 'EC-4';
    cases.attrOk = verdictOfAttributes('* text=auto eol=lf\n') === null;
    // 写成 `eol = lf`（带空格）同样成立：口径是语义，不是格式
    cases.attrSpacedOk = verdictOfAttributes('# 注释\n*.md text eol = lf\n') === null;
    // `eol=crlf` 不能冒充 LF
    cases.attrCrlfNotOk = verdictOfAttributes('* text=auto eol=crlf\n')?.code === 'EC-4';

    // EC-6：`.ps1` 的 BOM（PS 5.1 按本地代码页解码，没 BOM 就 parse error）
    cases.bomOk = verdictOfBom({ path: 'scripts/a.ps1', buf: Buffer.from([0xef, 0xbb, 0xbf, 0x23]) }) === null;
    cases.bomMissingCaught = verdictOfBom({ path: 'scripts/a.ps1', buf: Buffer.from('# 中文\n') })?.code === 'EC-6';
    cases.bomNotPs1Ok = verdictOfBom({ path: 'README.md', buf: Buffer.from('# 中文\n') }) === null;

    // `git ls-files --eol -z` 的解析（字段顺序、tab、路径里的空格）
    const parsed = parseEolListing('i/lf w/crlf attr/ \tdocs/a b.md\0i/mixed w/mixed attr/  \tx.json\0');
    cases.parseOk =
      parsed.length === 2 && parsed[0].i === 'lf' && parsed[0].path === 'docs/a b.md' && parsed[1].i === 'mixed';
    // 仓库有 `.gitattributes` 后，attr 字段是 `text eol=lf`（含空格）。S148 第一版正则在这里
    // 整行匹配失败、被 filter 丢掉，`checked` 从 555 掉到 0 而门报绿——所以它是判据的一部分
    const withAttr = parseEolListing('i/lf w/lf attr/text eol=lf\tdocs/x.md\0');
    cases.parseAttrOk =
      withAttr.length === 1 && withAttr[0].path === 'docs/x.md' && withAttr[0].attr === 'text eol=lf';
    cases.parseAttrMixedOk = parseEolListing('i/mixed w/mixed attr/text\ty.md\0')[0]?.i === 'mixed';
    // 解析器不许静默丢行
    const many = Array.from({ length: 5 }, (_, k) => `i/lf w/lf attr/text eol=lf\td${k}.md`).join('\0') + '\0';
    cases.parseNoDropOk = parseEolListing(many).length === 5;

    // EC-5：git 说有 N 条记录，解析只认出 N-1 条时必须报，而不是把「没看见」当「干净」
    const dropScan = await scan(dir, [{ i: 'lf', path: 'docs/a.md' }], ATTRS, 2);
    cases.parseDropCaught = dropScan.ok === false && dropScan.problems.some((p) => /解析丢了 1\/2/.test(p));
    // 条数一致时不报
    const fullScan = await scan(dir, [{ i: 'lf', path: 'docs/a.md' }], ATTRS, 1);
    cases.parseDropQuietOk = fullScan.problems.every((p) => !/解析丢了/.test(p));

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

    // 端到端：fix 真的把混合与 CRLF 写成 LF（`.csiv` 也在内，不再豁免）
    const tree = [
      { i: 'mixed', path: 'docs/mixed.md' },
      { i: 'crlf', path: '.csiv/hist.md' },
      { i: 'crlf', path: 'docs/crlf.md' },
      { i: 'lf', w: 'mixed', path: 'docs/late.md' },
      { i: 'lf', path: 'scripts/x.ps1' },
    ];
    await put('docs/mixed.md', 'a\r\nb\nc\r\n');
    await put('.csiv/hist.md', 'x\r\ny\r\n');
    await put('docs/crlf.md', 'p\r\nq\r\n');
    await put('docs/late.md', 'm\r\nn\n');
    await put('scripts/x.ps1', '# 中文注释\nWrite-Host ok\n');
    const fixOut = await fixAll(dir, tree, ATTRS);
    cases.fixTouchedOk = fixOut.fixed.includes('docs/mixed.md') && fixOut.fixed.includes('docs/crlf.md');
    cases.fixCsivTooOk = fixOut.fixed.includes('.csiv/hist.md');
    cases.fixRewroteOk =
      countEol(await readFile(join(dir, 'docs/mixed.md'))).crlf === 0 &&
      countEol(await readFile(join(dir, 'docs/crlf.md'))).crlf === 0;
    // 「已改未 add」的混合工作区同样被 --fix 收掉（索引已是 lf，无需再 add）
    cases.fixLateWorkOk =
      fixOut.fixed.includes('docs/late.md') && countEol(await readFile(join(dir, 'docs/late.md'))).crlf === 0;
    cases.fixNoAttrProblemOk = fixOut.attrProblem === null && fixOut.ok === true;
    // EC-6 也由 --fix 处理：补 BOM，正文与换行不动
    cases.fixBomOk =
      fixOut.fixed.includes('scripts/x.ps1') &&
      verdictOfBom({ path: 'scripts/x.ps1', buf: await readFile(join(dir, 'scripts/x.ps1')) }) === null;
    cases.fixBomKeptBodyOk =
      (await readFile(join(dir, 'scripts/x.ps1'))).toString('utf8').endsWith('# 中文注释\nWrite-Host ok\n');
    // 缺 .gitattributes 时 --fix 不改文件、只报 EC-4（这不是改写能解决的）
    const noAttr = await fixAll(dir, tree, null);
    cases.fixReportsAttrOk = noAttr.attrProblem !== null;
    cases.fixReportsOkFalse = noAttr.ok === false;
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
        {
          schema: 'eol-gate@1',
          mode: 'fix',
          checked: r.checked,
          fixed: r.fixed,
          remaining: r.remaining,
          attrProblem: r.attrProblem,
          ok: r.ok,
        },
        null,
        2,
      ),
    );
    if (r.attrProblem) {
      console.error(`eol gate：${r.attrProblem}\n` +
        '（EC-4 不是 `--fix` 能改的：得人往 .gitattributes 里写一条 `* text=auto eol=lf`）');
      process.exit(1);
    }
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
      `eol gate 失败：\n - ${r.problems.join('\n - ')}\n修法：node scripts/check_eol.mjs --fix 然后 git add` +
        '（EC-4 除外——那条要往 .gitattributes 里写规则）',
    );
    process.exit(1);
  }
}

main();
