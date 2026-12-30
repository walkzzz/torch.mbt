#!/usr/bin/env node
// check_release_ready.mjs — 发布前元数据与仓库卫生检查。
//
// 用法：
//   node scripts/check_release_ready.mjs            # 检查工作区
//   node scripts/check_release_ready.mjs --tag v0.1.1   # 额外校验 git tag 与 moon.mod 版本一致
//   node scripts/check_release_ready.mjs --version 0.1.1  # 校验 moon.mod 版本等于给定值
//   node scripts/check_release_ready.mjs --self-test    # 解析器与命令行契约自检
//
// 未知参数（含 `--tag` 拼错、缺值）一律拒绝并退出 1：门禁不能因为一个拼写错误就少做一道检查。
//
// 退出码：全部通过 0；任一检查失败 1。输出为一行 JSON（schema=release-ready@1）。

import { readFile, stat } from 'node:fs/promises';
import { readdir } from 'node:fs/promises';
import { readFileSync, readdirSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs as parseSharedArgs, rejectArgs } from './lib/argv.mjs';

const SELF_PATH = fileURLToPath(import.meta.url);
const ROOT = path.resolve(path.dirname(SELF_PATH), '..');

const read = (rel) => readFile(path.join(ROOT, rel), 'utf8');
const exists = async (rel) => {
  try {
    await stat(path.join(ROOT, rel));
    return true;
  } catch {
    return false;
  }
};

/// 去掉行内 `//` 注释，但不误伤字符串里的 `https://`。
const stripComment = (line) => {
  let inQuote = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') inQuote = !inQuote;
    else if (!inQuote && ch === '/' && line[i + 1] === '/') return line.slice(0, i);
  }
  return line;
};

/// 极简 moon.mod 解析：只取本仓库用到的 `key = value` 与字符串数组，避免引入依赖。
/// 支持跨行数组（`keywords = [` … `]`）与行内 `//` 注释。
export function parseMoonMod(text) {
  const out = {};
  const lines = text.split(/\r?\n/).map((l) => stripComment(l).trim());

  for (let i = 0; i < lines.length; i += 1) {
    const m = lines[i].match(/^([A-Za-z_][\w-]*)\s*=\s*(.*)$/);
    if (!m) continue;
    const [, key, head] = m;

    if (head.startsWith('"') && head.endsWith('"') && head.length >= 2) {
      out[key] = head.slice(1, -1);
      continue;
    }

    if (head.startsWith('[')) {
      // 把跨行数组拼成一行再切逗号；未闭合则一路吞到 `]`。
      let joined = head;
      while (!joined.includes(']') && i + 1 < lines.length) {
        i += 1;
        joined += ` ${lines[i]}`;
      }
      const inner = joined.slice(joined.indexOf('[') + 1, joined.lastIndexOf(']'));
      out[key] = inner
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
        .map((s) => s.replace(/^"|"$/g, ''));
      continue;
    }

    if (head !== '') out[key] = head;
  }
  return out;
}

/**
 * 嵌套模块 `testing/moon.mod`（`walkzzz/torch.testing`）把主模块钉在 `walkzzz/torch@x.y.z`。
 * 返回 `{ pin, problem }`：`pin` 是匹配到的版本（没有则 null），`problem` 是 null 或要写进 problems 的句子。
 * 主模块升版而它不跟，外部 mtest 套件依赖的版本号就停在旧版（S262 实测手工改过一次，S264 起由门管）。
 */
export function testingPinProblem(text, version) {
  const pin = text.match(/walkzzz\/torch@(\d+\.\d+\.\d+)/)?.[1] ?? null;
  if (!pin) {
    return {
      pin: null,
      problem: 'testing/moon.mod 缺少 walkzzz/torch@x.y.z 依赖钉（嵌套模块无法对准主模块版本）',
    };
  }
  if (pin !== version) {
    return {
      pin,
      problem: `testing/moon.mod 钉的 walkzzz/torch@${pin} 与 moon.mod ${version} 不一致（跑 node scripts/bump_version.mjs ${version} 对齐）`,
    };
  }
  return { pin, problem: null };
}

/**
 * `walkzzz/mtest` 的当前钉三方核对（S271）：`testing/moon.mod` 的依赖钉（权威）↔
 * `tools/mtest.mjs` 的 `MTEST_PIN` 常量 ↔ `docs/mtest.md` 的「当前 mtest 钉：`walkzzz/mtest@x.y.z`」行。
 * 三处任一缺失或与 testing 的钉不一致，各报一句；返回 `{ pin, toolsPin, docPin, problems }`。
 * `testing/moon.mod` 不存在（无嵌套模块的检出）时调用方跳过，不进这里。
 */
export function mtestPinProblem(testingText, toolsText, docText) {
  const problems = [];
  const pin = testingText.match(/walkzzz\/mtest@(\d+\.\d+\.\d+)/)?.[1] ?? null;
  if (!pin) problems.push('testing/moon.mod 缺少 walkzzz/mtest@x.y.z 依赖钉');
  const toolsPin = toolsText.match(/const MTEST_PIN = 'walkzzz\/mtest@(\d+\.\d+\.\d+)'/)?.[1] ?? null;
  if (!toolsPin) {
    problems.push("tools/mtest.mjs 缺少当前钉常量 const MTEST_PIN = 'walkzzz/mtest@x.y.z'");
  } else if (pin && toolsPin !== pin) {
    problems.push(
      `tools/mtest.mjs 的 MTEST_PIN=walkzzz/mtest@${toolsPin} 与 testing/moon.mod 的 walkzzz/mtest@${pin} 不一致`,
    );
  }
  const docPin = docText.match(/当前 mtest 钉[：:]\s*`(?:walkzzz\/mtest@)?(\d+\.\d+\.\d+)`/)?.[1] ?? null;
  if (!docPin) {
    problems.push('docs/mtest.md 缺少「当前 mtest 钉：`walkzzz/mtest@x.y.z`」行');
  } else if (pin && docPin !== pin) {
    problems.push(
      `docs/mtest.md 的当前 mtest 钉 ${docPin} 与 testing/moon.mod 的 walkzzz/mtest@${pin} 不一致`,
    );
  }
  return { pin, toolsPin, docPin, problems };
}

const MEDIA = /\.(png|jpe?g|gif|webp|bmp|tiff?|mp4|mov|pdf|zip|7z|tar|gz)$/i;

// 本地缓存目录（编辑器附件、会话产物等）常被 .gitignore / .git/info/exclude 排除，
// 永远不会进仓库；把它们算作「仓库含二进制素材」是假红（真实案例：.openseek/ 下的
// 附件缓存把一个 zip 报成违规）。这里用 git 自己的忽略规则判定，git 不可用时退回原行为。
const ignoredDirs = async (dirs) => {
  if (dirs.length === 0) return new Set();
  try {
    const { execFileSync } = await import('node:child_process');
    const out = execFileSync('git', ['check-ignore', '--stdin'], {
      cwd: ROOT,
      input: dirs.join('\n'),
      encoding: 'utf8',
      stdio: ['pipe', 'pipe', 'ignore'],
    });
    return new Set(out.split('\n').map((s) => s.trim()).filter(Boolean));
  } catch (e) {
    // git check-ignore 在「没有任何路径被忽略」时以 1 退出，属正常情况。
    if (e?.stdout) return new Set(String(e.stdout).split('\n').map((s) => s.trim()).filter(Boolean));
    return new Set();
  }
};

const PRUNE = new Set(['.git', '_build', '.mooncakes', 'node_modules']);

async function listDirs(dir, acc = []) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    if (!entry.isDirectory() || PRUNE.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    acc.push(full);
    await listDirs(full, acc);
  }
  return acc;
}

async function walk(dir, acc = [], ignored = new Set()) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    if (PRUNE.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (ignored.has(path.relative(ROOT, full).split(path.sep).join('/'))) continue;
      await walk(full, acc, ignored);
    } else {
      acc.push(full);
    }
  }
  return acc;
}

/**
 * 命令行契约交给 `scripts/lib/argv.mjs`——**这一份曾经是十一道门里唯一的「私有副本」**。
 *
 * 私有副本带来三个具体后果（S105 实测）：
 *   1. 共享库修的 bug 它不跟着修（`--k=v` 写法它就不认，别的门都认）；
 *   2. 它的 detail 文本写着「只认 --tag <值> / --version <值> / --self-test」，
 *      而它自己并不认 `--self-test`——一句话同时说「不认识你」和「我只认你」；
 *   3. `--self-test` 的判断写在 `parseArgs` 之前，于是 `--tag v0.1.999 --self-test`
 *      会走自检分支，**那个 tag 一个字都没被检查过**，rc=0。
 */
export const SPEC = {
  flags: ['self-test', 'verify-gates'],
  values: ['tag', 'version'],
  positional: 0,
};

async function checkTag(tag) {
  const mod = parseMoonMod(await read('moon.mod'));
  const expected = `v${mod.version}`;
  return tag === expected
    ? { ok: true, tag, version: mod.version }
    : { ok: false, detail: `tag ${tag} != v${mod.version}` };
}

/**
 * 发布门核的一直是三个字符串：版本号、tag 名、文档里写的版本。
 * 它从不核**代码**。于是两种假绿都能成立：
 *
 *   1. **工作区脏**：`moon publish` 打的是磁盘上的文件，而 tag 指的是 commit。
 *      改了没提交就发版，注册表里的代码与 tag 里的代码不是同一份，事后 `git checkout vX`
 *      拿到的不是用户装到的东西。
 *   2. **tag 指着别的提交**：0.1.257 那次 `--amend` 重打 tag 就是这么来的——旧 tag 指着
 *      漏改 `docs/usage.md` 的 `f66df98`，而 `--tag v0.1.257` 只做了一次字符串相等比较，
 *      一路绿灯。
 *
 * 判据只在带 `--tag` 时生效：CI 与本地镜像跑 `--verify-gates` 不带 tag（工作区里有构建产物是正常的），
 * 而「我要发这个版」这个动作本身，理应要求工作区干净、tag 指在当前历史里。
 *
 * `dirty` 只看**已跟踪**文件（`git status --porcelain -uno`）：未跟踪的构建产物
 * （`bench-*.txt`、`pcfull.json`）按 `.gitignore` 本就该被忽略，不该让它们替发布门做决定。
 *
 * 0.1.269：`dirty` 再分一层「是不是要发的东西」。`.csiv/` 是过程台账（问题清单、状态、
 * 处置与复盘），`moon publish` 的包里一份都没有——它脏不脏，与「要发的是不是磁盘上这份代码」
 * 无关。而 SKILL 要求「发现问题立刻落盘」，所以它**每次发布前必然脏**：不分开，就只能靠
 * 「先提一次台账让门变绿」，让门的要求反过来改写工作流。
 * 分出来不等于不记录：`facts.vcs.dirtyProcess` 照样带出来，只是不参与 `ok`。
 *
 * 0.1.271：同一条口径也适用于「tag 之后还有没有提交」。`release.yml` 的四个 job 全都
 * `ref: <tag>`——CI 构建的是 **tag 那份代码**；而本地 `moon publish` 发的是 **磁盘上的代码**。
 * 原先只查 `tagIsAncestor`（tag 在 HEAD 历史上），于是「打完 tag 又提交了源码」照样绿灯：
 * 两条路由发出两份不同的东西。这里只数**非 `.csiv`** 的提交——过程台账不在包里，与上一条同理。
 */
export const PROCESS_PATHSPEC = ':(exclude).csiv';
export const PROCESS_PREFIXES = ['.csiv/'];

/** porcelain 行 → 路径。改名行取箭头右边，引号包裹的路径去引号。 */
export const porcelainPath = (line) => {
  const raw = String(line ?? '').slice(3).trim();
  const tail = raw.includes(' -> ') ? raw.split(' -> ').pop() : raw;
  return tail.replace(/^"|"$/g, '').replace(/\\/g, '/');
};

/** 把 porcelain 行分成 `code`（要发的东西）与 `process`（过程台账）。 */
export const splitProcessDirty = (lines = [], prefixes = PROCESS_PREFIXES) => {
  const code = [];
  const process = [];
  for (const line of lines) {
    const p = porcelainPath(line);
    (prefixes.some((pre) => p.startsWith(pre)) ? process : code).push(line);
  }
  return { code, process };
};

/**
 * S127：`.csiv/复盘报告-SXX.md` 的**文件名是索引，首行是内容自述**，两者必须一致。
 *
 * 2026-12-25 实测：归档脚本用 `sed s/s124/s126/` 从上一轮的脚本派生，而路径常量是
 * 大写 `复盘报告-S124.md`——小写 pattern 一个字符都没替到。脚本照旧打印
 * `archived 104541 bytes`，看起来完全成功，实际把 S126 的复盘写进了 S124 的格子，
 * 并且 S126 自己的归档根本不存在。**「文件大小」只能证明写成功，不能证明写对了谁。**
 *
 * 判据取「两个自我声明是否互相承认」：文件名里的 S 号必须出现在首行。不靠时间戳
 * （提交时间会被 rebase 打乱）、不靠大小（同一天两轮复盘大小接近），只靠内容自己说它是谁。
 */
export const ledgerArchiveProblems = (entries) => {
  const bad = [];
  for (const { name, head } of entries ?? []) {
    const fileTask = /复盘报告-(S\d+)\.md$/.exec(name)?.[1];
    if (!fileTask) continue; // 复盘报告.md / 复盘报告-torch_mbt.md 不参与
    const line = String(head ?? '').split('\n')[0];
    const headTask = /复盘报告\s*[·:：]\s*(S\d+)/.exec(line)?.[1];
    if (!headTask) {
      bad.push(`${name}：首行「${line.slice(0, 40)}」里没有任务号，无法确认它是哪一轮的复盘`);
      continue;
    }
    if (headTask !== fileTask) {
      bad.push(`${name}：文件名是 ${fileTask}，内容自称 ${headTask}——归档把别人的内容放进了这个格子`);
    }
  }
  return bad;
};

export function inspectVcs({
  dirty = [],
  dirtyProcess = [],
  tagExists = true,
  tagIsAncestor = true,
  commitsAfter = 0,
} = {}) {
  const problems = [];
  if (dirty.length > 0) {
    const head = dirty.slice(0, 5).join(', ');
    const more = dirty.length > 5 ? ` 等 ${dirty.length} 项` : '';
    problems.push(
      `工作区有未提交改动（${head}${more}）：moon publish 发的是磁盘上的代码，tag 指的是 commit，两者不是同一份`,
    );
  }
  if (commitsAfter > 0) {
    problems.push(
      `tag 之后还有 ${commitsAfter} 个源码提交：moon publish 发的是磁盘上的代码，而 release.yml 的四个 job 都 \`ref: <tag>\`、构建的是 tag 那份——两条路会发出两份不同的东西`,
    );
  }
  if (!tagExists) {
    problems.push('tag 在本地不存在：--tag 只比了字符串，没有任何指向可核');
  } else if (!tagIsAncestor) {
    problems.push('tag 不在 HEAD 的历史上：它指的是一份不是当前代码的提交');
  }
  return problems;
}

/** 从真实仓库读出 `inspectVcs` 的输入。`-uno` = 只看已跟踪文件。 */
export const readVcs = (tag) => {
  const run = (args) => spawnSync('git', args, { encoding: 'utf8' });
  const st = run(['status', '--porcelain', '-uno']);
  const all = st.status === 0 ? st.stdout.split(/\r?\n/).filter((l) => l.trim() !== '') : [];
  const { code, process } = splitProcessDirty(all);
  const dirty = code;
  const dirtyProcess = process;
  const ref = `refs/tags/${tag}`;
  const rev = run(['rev-parse', '--verify', '--quiet', `${ref}^{commit}`]);
  const tagExists = rev.status === 0 && rev.stdout.trim() !== '';
  const anc = tagExists ? run(['merge-base', '--is-ancestor', ref, 'HEAD']) : { status: 1 };
  // tag 之后有多少提交：总数、以及排除过程台账后的「源码提交数」。
  const lag = tagExists ? run(['rev-list', '--count', `${ref}..HEAD`]) : { status: 1, stdout: '' };
  const lagCode = tagExists
    ? run(['rev-list', '--count', `${ref}..HEAD`, '--', PROCESS_PATHSPEC])
    : { status: 1, stdout: '' };
  const commitsAfterAny = tagExists && lag.status === 0 ? Number(lag.stdout.trim()) || 0 : 0;
  const commitsAfter = tagExists && lagCode.status === 0 ? Number(lagCode.stdout.trim()) || 0 : 0;
  return {
    dirty,
    dirtyProcess,
    tagExists,
    tagIsAncestor: tagExists && anc.status === 0,
    commitsAfter,
    commitsAfterAny,
  };
};


/**
 * 一道门的 `--self-test` 有没有**自证测了什么**。
 *
 * 只认三件事：stdout 是 JSON 对象、带非空 `schema` 字符串、`ok` 不为 `false`。
 * 为什么不是「输出非空」——`echo ok` 也算非空；为什么不是「必须含 selftest 字样」——
 * `check_errors`/`check_limits`/`check_quickstart` 的自检复用的是门本体 schema
 * （`errors-gate@2` 等），强求字样会误判三门。`schema` 是这各门唯一共同的自我描述。
 */
export function selfProves(stdout) {
  const text = String(stdout ?? '').trim();
  if (text === '') return false;
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {
    return false;
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) return false;
  if (typeof parsed.schema !== 'string' || parsed.schema.trim() === '') return false;
  return parsed.ok !== false;
}

/**
 * 门禁清单自证：**没有任何一道门在检查「门自己还在不在」**。
 *
 * 四道证据缺一不可：门在磁盘上（`scripts/check_*.mjs`）、接了统一 argv、自己带 `--self-test`、
 * 写进了 `docs/ci.md`、**并且在 `ci.yml` 里真的跑了 `--self-test`**。
 * 最后一条是 S106 补的：前三条都过、CI 里却从不跑自检的门，等于没人验证过它「输入坏掉时会不会红」。
 */
export async function inspectGates({ runSelfTests = false, runner = null } = {}) {
  const gates = (await readdir(path.join(ROOT, 'scripts')))
    .filter((f) => /^check_.*\.mjs$/.test(f))
    .sort();
  const ciDoc = await read('docs/ci.md').catch(() => '');
  const ciYml = await read('.github/workflows/ci.yml').catch(() => '');
  const missingArgv = [];
  const missingSelfTest = [];
  const missingDoc = [];
  const missingCiSelfTest = [];
  for (const gate of gates) {
    const src = await read(`scripts/${gate}`).catch(() => '');
    if (!src.includes('lib/argv.mjs')) missingArgv.push(gate);
    if (!src.includes('--self-test')) missingSelfTest.push(gate);
    if (!ciDoc.includes(gate)) missingDoc.push(gate);
    if (!ciYml.includes(`${gate} --self-test`)) missingCiSelfTest.push(gate);
  }
  // 第五道证据：**真的跑一次**。前四道（磁盘 / argv / 文档 / CI）全是字符串匹配，
  // 一道门自检彻底坏掉时它们照样全空——2026-12-25 实测：把 `check_scope.mjs` 的
  // `--self-test` 改成 `process.exit(1)`，`release_ready` 仍 `ok:true`、四项全空。
  // 「写了自检」和「自检是绿的」是两件事，前者靠 grep，后者只能靠执行。
  // 自身排除在外（跑自己就是递归）；默认不跑，`--verify-gates` 才开。
  //
  // 第六道证据：**自检要自报姓名**。第五道只看退出码，而退出码 0 有两种含义——
  // 「断言全过了」和「一行都没跑」。2026-12-25 实测：在 `check_scope.mjs` 顶部插一句
  // `if (process.argv.includes('--self-test')) process.exit(0);`，它立刻变成一个什么都不做的
  // 空壳，而 `--verify-gates` 仍 `ok:true`、`failingSelfTest: []`、rc=0。
  // 空的 exit 0 说不出自己测了什么，所以判据是：stdout 必须是 JSON、必须带 `schema` 字符串、
  // 且 `ok` 不为 false。各门本来就都吐 `<schema>@N` 的 JSON，这道门只是把它从「习惯」变成「契约」。
  // 工具（不在 `check_*.mjs` 里）走同一套静态判据。
  const toolSources = {};
  for (const tool of TOOL_SELF_TESTS) {
    toolSources[tool] = await read(`scripts/${tool}`).catch(() => '');
  }
  const toolsInv = inspectToolCoverage({ sources: toolSources, ciDoc, ciYml });

  let failingSelfTest = null;
  let exitOnlySelfTest = null;
  let selfChecked = false;
  let selfSkippedRecursion = null;
  let mixingRejected = null;
  let mixingUndeclared = null;
  let mixingDeclared = null;
  if (runSelfTests) {
    // 第二参是**追加到 `--self-test` 之后**的参数（第七道证据要拿它拼混用命令）。
    // 注入 runner 只收 `(file) => ...`（S108 的用例只回一个数字），第二参传过去被忽略也无害。
    const runOne = runner ?? ((file, args = ['--self-test']) => {
      const r = spawnSync(process.execPath, [`scripts/${file}`, ...args], {
        cwd: ROOT,
        encoding: 'utf8',
        timeout: 180000,
        maxBuffer: 8 * 1024 * 1024,
        // 递归护栏：子进程再 `--verify-gates` 时能认出「我在上一层的子进程里」。
        env: { ...process.env, CSIV_GATE_CHILD: '1' },
      });
      return { status: r.status, stdout: r.stdout ?? '', stderr: r.stderr ?? '' };
    });
    failingSelfTest = [];
    exitOnlySelfTest = [];
    // **自己也要被检查。** 原来这里有一句 `if (gate === 'check_release_ready.mjs') continue;`，
    // 理由是「跑自己就是递归」。2026-12-25 实测这个理由不成立：本文件的 `--self-test`
    // 全程用注入 runner、**一个子进程都不 spawn**（耗时 1.2s）。而那条豁免的代价是——
    // 把 `SELF_TEST` 的返回值改成 `ok:false` 后，`--verify-gates` 仍 `ok:true`、两项全空、rc=0。
    // 递归豁免变成了盲区：**唯一没人检查的对象，是检查者本人。**
    // 现在照跑；真出现子进程自调用时，靠 `CSIV_GATE_CHILD` 标记识别并明确记 `selfSkippedRecursion`，
    // 而不是静默跳过。
    // 递归护栏只在**真 spawn**（默认 runner）时生效：注入 runner 不会递归，
    // 若在那里也跳过自己，self-test 的「自己必须被检查」断言会永远为假（S112 实测踩到）。
    const useGuard = runner === null;
    const selfName = 'check_release_ready.mjs';
    const selfTestStdout = new Map();
    for (const gate of gates) {
      if (useGuard && gate === selfName && process.env.CSIV_GATE_CHILD === '1') {
        selfSkippedRecursion = gate;
        continue;
      }
      if (gate === selfName) selfChecked = true;
      const raw = runOne(gate);
      // runner 允许只回一个数字（S108 的注入式用例就是这么写的），此时视作「无自证输出」。
      const status = typeof raw === 'number' ? raw : raw?.status;
      const stdout = typeof raw === 'number' ? '' : (raw?.stdout ?? '');
      if (status === 0) selfTestStdout.set(gate, stdout);
      if (status !== 0) {
        failingSelfTest.push(gate);
        continue;
      }
      if (!selfProves(stdout)) exitOnlySelfTest.push(gate);
    }
    // 工具用同一套判据真跑一遍（它们不在 `check_*.mjs` 里，所以要单独跑）。
    toolsInv.failingSelfTest = [];
    toolsInv.exitOnlySelfTest = [];
    const toolSelfStdout = new Map();
    for (const tool of TOOL_SELF_TESTS) {
      const raw = runOne(tool);
      const status = typeof raw === 'number' ? raw : raw?.status;
      const stdout = typeof raw === 'number' ? '' : (raw?.stdout ?? '');
      if (status !== 0) {
        toolsInv.failingSelfTest.push(tool);
        continue;
      }
      toolSelfStdout.set(tool, stdout);
      if (!selfProves(stdout)) toolsInv.exitOnlySelfTest.push(tool);
    }

    // 第七道证据：**门要报出自己的混用面，清单要真的照它试一次**。
    // 前六道里没有一道管「这个门到底接没接混用拒绝」。S141 扫出两门漏网、S144 又扫出三门，
    // 两次都是人工按 SPEC 枚举出来的——说明这件事必须自动化，否则每加三道门就要再扫一遍。
    // 判据分两半：门在自检 JSON 里声明 `mixingProbes`（该门要求被拒的参数组合，空数组表示
    // 自己没有任何能力参数、也就没有混用面）；清单把它接在 `--self-test` 后面跑一次，
    // 要求 rc≠0 且输出含 `--self-test 不接受`。**只看行为，不看代码长什么样**——
    // 声明缺失才是红（忘了处理的唯一可观测形态），声明了却拒不住也是红。
    // 只在真 spawn 时跑：注入 runner 是给自检用的，它不认第二参。
    //
    // S146：**工具侧同口径**。上一轮只扫 `check_*.mjs`，于是 `bump_version.mjs` 在自检里声明的
    // `mixingProbes: [['--dry-run']]` 没有任何人读——声明了却没人执行，与没有声明等价，
    // 而输出里 `mixingDeclared` 还会把它漏掉、看起来一切正常。清单的边界由文件名决定（第六道
    // 的教训），第七道不能再重犯：凡进 `TOOL_SELF_TESTS` 的，与门一样报、一样试。
    if (useGuard) {
      mixingRejected = [];
      mixingUndeclared = [];
      mixingDeclared = 0;
      const subjects = [
        ...[...selfTestStdout].map(([name, out]) => ({ name, out })),
        ...[...toolSelfStdout].map(([name, out]) => ({ name, out })),
      ];
      for (const { name, out } of subjects) {
        const probes = readMixingProbes(out);
        if (probes === null) {
          mixingUndeclared.push(name);
          continue;
        }
        mixingDeclared++;
        for (const probe of probes) {
          const raw = runOne(name, ['--self-test', ...probe]);
          const status = typeof raw === 'number' ? raw : raw?.status;
          const output = typeof raw === 'number' ? '' : `${raw?.stdout ?? ''}${raw?.stderr ?? ''}`;
          if (!judgeMixingProbe({ status, output })) mixingRejected.push(`${name} ${probe.join(' ')}`);
        }
      }
    }
  }
  return {
    count: gates.length,
    missingArgv,
    missingSelfTest,
    missingDoc,
    missingCiSelfTest,
    failingSelfTest,
    exitOnlySelfTest,
    selfChecked,
    selfSkippedRecursion,
    mixingRejected,
    mixingUndeclared,
    mixingDeclared,
    tools: toolsInv,
  };
}

/**
 * 读一门自检 JSON 里的混用面声明。
 *
 * 三态：字段缺失 → `null`（该报没报，清单判红）；空数组 → `[]`（明确声明「我没有混用面」）；
 * 非空 → 该门要求被拒的参数组合，每项是一段参数数组。
 * 只认字符串数组组成的数组；声明写坏了也算「没报」，不猜。
 */
export function readMixingProbes(stdout) {
  let parsed;
  try {
    parsed = JSON.parse(String(stdout ?? '').trim());
  } catch {
    return null;
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
  const probes = parsed.mixingProbes;
  if (!Array.isArray(probes)) return null;
  if (!probes.every((p) => Array.isArray(p) && p.length > 0 && p.every((a) => typeof a === 'string'))) {
    return null;
  }
  return probes;
}

/**
 * 一次混用探测是否被拒。**要求两件事同时成立**：退出码非 0，且输出点名 `--self-test 不接受`。
 * 只看退出码不够——参数拼错、文件不存在、断言挂了都会 rc≠0，那些不是「拒了混用」。
 */
export function judgeMixingProbe({ status, output } = {}) {
  if (typeof status !== 'number' || status === 0) return false;
  return /--self-test 不接受/.test(String(output ?? ''));
}

/**
 * **不在 `check_` 前缀里的工具，也有自检** —— 但清单从来只管 `scripts/check_*.mjs`。
 *
 * 2026-12-25 实测：把 `ci.yml` 里那行 `node scripts/bump_version.mjs --self-test` 整段删掉，
 * `grep -c bump_version` 归零，而 `release_ready` 仍 `ok:true`、六个 gates 字段全空、rc=0。
 * 原因是清单的门槛是**文件名**：`bump_version.mjs` 不以 `check_` 开头，所以它既不进
 * `missingSelfTest`，也不进 `missingCiSelfTest`——它的自检可以被静默删除，没人喊。
 *
 * 这不是「漏扫了一个文件」，是**清单的边界由命名决定**：改名成 `check_bump_version.mjs`
 * 就会被管，不改名就永远在治理之外。这里把工具显式列进来，让「有没有自检」「CI 有没有跑」
 * 这两件事对工具和门用同一套判据。
 */
export const TOOL_SELF_TESTS = ['bump_version.mjs', 'claim_version.mjs'];

/**
 * 工具自检的覆盖度（纯函数，便于 self-test 注入）。
 * 判据与门一致：源码里带 `--self-test`、`docs/ci.md` 里提到、`ci.yml` 里真的跑了 `--self-test`。
 */
export function inspectToolCoverage({ sources = {}, ciDoc = '', ciYml = '', tools = TOOL_SELF_TESTS } = {}) {
  const missingSelfTest = [];
  const missingDoc = [];
  const missingCiSelfTest = [];
  for (const tool of tools) {
    const src = sources[tool] ?? '';
    // 判据是**参数** `--self-test`，不是字符串 `self-test`。原来查 `'self-test'`（带引号、不带 `--`），
    // 门因为 `SPEC.flags = ['self-test']` 恰好命中而过关；`bump_version.mjs` 里只有 `'--self-test'`，
    // 于是被判「没有自检」——同一个判据，靠别处的写法侥幸通过（2026-12-25 实测）。
    if (!src.includes('--self-test')) missingSelfTest.push(tool);
    if (!ciDoc.includes(tool)) missingDoc.push(tool);
    if (!ciYml.includes(`${tool} --self-test`)) missingCiSelfTest.push(tool);
  }
  return {
    count: tools.length,
    missingSelfTest,
    missingDoc,
    missingCiSelfTest,
    failingSelfTest: null,
    exitOnlySelfTest: null,
  };
}

/**
 * 纯判定：给定 `{ tag, version }`，返回完整报告对象。**不再 exit、不再读 argv。**
 *
 * 之前它叫 `main()`，里面有 `process.exit(1)`，顶层还有一句 `await main()`——
 * 于是 `import('./check_release_ready.mjs')` 会**跑一次完整检查并可能把导入方杀死**。
 * 想单测 `parseArgs` 只能起子进程，想复用 `parseMoonMod` 就得连带跑一遍发布检查。
 */
export async function checkReleaseReady({
  tag = null,
  version = null,
  verifyGates = false,
  vcs = null,
} = {}) {
  const problems = [];
  const facts = {};

  if ((await exists('moon.mod')) === false) {
    problems.push('moon.mod 不存在');
  }
  const mod = parseMoonMod(await read('moon.mod'));
  facts.name = mod.name;
  facts.version = mod.version;

  if (mod.name !== 'walkzzz/torch') problems.push(`moon.mod name=${mod.name}，期望 walkzzz/torch`);
  if (!/^\d+\.\d+\.\d+$/.test(mod.version ?? '')) problems.push(`moon.mod version=${mod.version} 不是 MAJOR.MINOR.PATCH`);
  // argv 层已经拒掉 `--version=`。这里再判 `!= null` 而不是真值：直接调本函数
  // （不给命令行）时，空串同样不该被当成「没要求核版本」——它和 '' 的 tag 一样，
  // 是「要求核一个不存在的值」，不是「没要求」。
  if (version !== null && version !== undefined && version !== mod.version) {
    problems.push(`--version ${version === '' ? '(空)' : version} 与 moon.mod ${mod.version} 不一致`);
  }
  facts.expectedVersion = version ?? null;
  if (mod.license !== 'Apache-2.0') problems.push(`moon.mod license=${mod.license}，期望 Apache-2.0`);
  if (mod.preferred_target !== 'wasm') problems.push(`moon.mod preferred_target=${mod.preferred_target}，期望 wasm`);
  if (mod.repository !== 'https://github.com/walkzzz/torch.mbt') {
    problems.push(`moon.mod repository=${mod.repository}，与仓库地址不一致`);
  }
  if (!mod.readme) problems.push('moon.mod 缺少 readme');
  else if (!(await exists(mod.readme))) problems.push(`readme ${mod.readme} 不存在`);
  if (!Array.isArray(mod.keywords) || mod.keywords.length === 0) problems.push('moon.mod 缺少 keywords');
  if (!mod.description || mod.description.length < 10) problems.push('moon.mod description 过短');

  // LICENSE：GitHub/licensee 只认从第 0 字节开始的标准 Apache-2.0 文本。
  const license = await read('LICENSE').catch(() => '');
  if (!license.startsWith('                                 Apache License')) {
    problems.push('LICENSE 首行不是 Apache License（前导空行会让 GitHub 识别不到许可证）');
  }
  for (const marker of ['Version 2.0, January 2004', 'END OF TERMS AND CONDITIONS', 'APPENDIX']) {
    if (!license.includes(marker)) problems.push(`LICENSE 缺少 “${marker}”`);
  }

  const notice = await read('NOTICE').catch(() => '');
  if (!notice) problems.push('NOTICE 缺失');
  else {
    if (!notice.includes('Copyright')) problems.push('NOTICE 缺少 Copyright 行');
    if (!notice.includes(mod.name)) problems.push('NOTICE 未写明模块名');
    if (!notice.includes('Apache License, Version 2.0')) problems.push('NOTICE 未声明 Apache-2.0');
  }

  const readme = await read(mod.readme).catch(() => '');
  if (readme && !readme.includes(`moon add ${mod.name}@${mod.version}`)) {
    problems.push(`README 未出现安装命令 moon add ${mod.name}@${mod.version}`);
  }
  // README 头部的“版本：`x.y.z`”也必须跟着走，否则读者会被旧版本号误导。
  const readmeVersion = readme.match(/版本：`(\d+\.\d+\.\d+)`/)?.[1];
  if (readmeVersion && readmeVersion !== mod.version) {
    problems.push(`README 标注版本 ${readmeVersion} 与 moon.mod ${mod.version} 不一致`);
  }
  if (readme && !readme.includes('.github/workflows/ci.yml')) {
    problems.push('README 未提及 CI 工作流（docs/ci.md 与 ci.yml 应可被读者发现）');
  }
  // 变更日志必须已经记下本次版本，否则读者看到的最后一版永远是旧的。
  const changelog = await read('CHANGELOG.md').catch(() => '');
  if (!changelog) problems.push('CHANGELOG.md 缺失');
  else if (!changelog.includes('## [' + mod.version + ']')) {
    problems.push('CHANGELOG.md 未记录当前版本 ' + mod.version);
  }
  // 包根导出的 VERSION 常量是消费者唯一能在运行时读到的版本号；它曾经一路停在 0.1.0，
  // 而 moon.mod 已经走到 0.1.12x，调用方拿到的版本与实际发布的模块不是同一份。
  const rootModule = await read('torch.mbt').catch(() => '');
  const exportedVersion = rootModule.match(/pub const VERSION\s*:\s*String\s*=\s*"(\d+\.\d+\.\d+)"/)?.[1];
  if (!exportedVersion) {
    problems.push('torch.mbt 缺少 pub const VERSION');
  } else {
    facts.exportedVersion = exportedVersion;
    if (exportedVersion !== mod.version) {
      problems.push(`torch.mbt VERSION=${exportedVersion} 与 moon.mod ${mod.version} 不一致`);
    }
  }
  // `pkg.generated.mbti` 是 `moon info` 的产物，CI 的 quality gate 会跑 `moon info`
  // 再 `git diff --exit-code -- '*.mbti'`。版本号改动后若忘了重生成，本地一切检查都过、
  // 推上去才在 CI 挂掉（v0.1.140 就是这样挂的），因此在这里提前一比。
  const mbti = await read('pkg.generated.mbti').catch(() => '');
  const mbtiVersion = mbti.match(/pub const VERSION\s*:\s*String\s*=\s*"(\d+\.\d+\.\d+)"/)?.[1];
  if (mbti) {
    if (!mbtiVersion) {
      problems.push('pkg.generated.mbti 缺少 VERSION，请运行 moon info');
    } else {
      facts.mbtiVersion = mbtiVersion;
      if (mbtiVersion !== mod.version) {
        problems.push(
          `pkg.generated.mbti VERSION=${mbtiVersion} 与 moon.mod ${mod.version} 不一致，请运行 moon info 后提交`,
        );
      }
    }
  }
  // `.csiv/复盘报告-SXX.md` 的归档归属。目录不存在（发布包 / shallow clone）时跳过，
  // 不把「没这个目录」判成「归档错了」。
  const archiveEntries = [];
  try {
    for (const name of await readdir(path.join(ROOT, '.csiv'))) {
      if (!/^复盘报告-S\d+\.md$/.test(name)) continue;
      const head = await read(path.join('.csiv', name)).catch(() => '');
      archiveEntries.push({ name, head });
    }
  } catch {
    /* 没有 .csiv 目录：不参与判定 */
  }
  const archiveProblems = ledgerArchiveProblems(archiveEntries);
  problems.push(...archiveProblems);
  facts.ledgerArchives = { count: archiveEntries.length, mismatched: archiveProblems.length };

  const DOCS = ['docs/usage.md', 'docs/architecture.md', 'docs/benchmarks.md', 'docs/acceptance.md', 'docs/ci.md', 'docs/roadmap.md', 'docs/formal.md', 'docs/perf-commitment.md'];
  for (const rel of DOCS) {
    if (!(await exists(rel))) problems.push(`文档 ${rel} 缺失`);
  }
  // 文档里若写了「版本：`x.y.z`」，同样必须与 moon.mod 一致。usage.md 曾一路停在 0.1.43
  // 而 README 已经到 0.1.10x，读者按文档装到的版本和文档描述的 API 不是同一份。
  const docVersions = [];
  for (const rel of DOCS) {
    const text = await read(rel).catch(() => '');
    const m = text.match(/版本：`(\d+\.\d+\.\d+)`/);
    if (!m) continue;
    docVersions.push({ file: rel, version: m[1] });
    if (m[1] !== mod.version) {
      problems.push(`${rel} 标注版本 ${m[1]} 与 moon.mod ${mod.version} 不一致`);
    }
  }
  facts.docVersions = docVersions;

  // 嵌套模块 testing/ 的版本钉：存在才判（发布包里没有它），钉错了必须红。
  const testingMod = await read('testing/moon.mod').catch(() => '');
  if (testingMod) {
    const tp = testingPinProblem(testingMod, mod.version);
    facts.testingPin = { present: true, version: tp.pin, expected: mod.version };
    if (tp.problem) problems.push(tp.problem);
    // mtest 钉是手动钉（bump_version 不管它）：三方一致性由本门兜底（S271）。
    const toolsMtest = await read('tools/mtest.mjs').catch(() => '');
    const mtestDoc = await read('docs/mtest.md').catch(() => '');
    const mp = mtestPinProblem(testingMod, toolsMtest, mtestDoc);
    facts.mtestPin = {
      pin: mp.pin,
      toolsPin: mp.toolsPin,
      docPin: mp.docPin,
      ok: mp.problems.length === 0,
    };
    problems.push(...mp.problems);
  } else {
    facts.testingPin = { present: false };
    facts.mtestPin = { present: false };
  }

  // 仓库卫生：源码树里不允许带二进制素材（这类文件曾被误打进发布包）。
  // 先排除 git 忽略的本地缓存目录，再判定——只看会进仓库的东西。
  const dirRels = (await listDirs(ROOT)).map((d) => path.relative(ROOT, d).split(path.sep).join('/'));
  const ignored = await ignoredDirs(dirRels);
  const stray = [];
  for (const file of await walk(ROOT, [], ignored)) {
    const rel = path.relative(ROOT, file).split(path.sep).join('/');
    if (MEDIA.test(rel)) stray.push(rel);
  }
  if (stray.length > 0) problems.push(`仓库含二进制素材：${stray.join(', ')}`);
  facts.strayMedia = stray.length;
  facts.ignoredDirs = ignored.size;

  // 门禁清单自证（五道证据见 `inspectGates`；第五道要 `--verify-gates` 才做）。
  const inv = await inspectGates({ runSelfTests: verifyGates });
  if (inv.missingArgv.length > 0) {
    problems.push(`这些门没接 scripts/lib/argv.mjs：${inv.missingArgv.join(', ')}`);
  }
  if (inv.missingSelfTest.length > 0) {
    problems.push(`这些门没有 --self-test：${inv.missingSelfTest.join(', ')}`);
  }
  if (inv.missingDoc.length > 0) {
    problems.push(`这些门没写进 docs/ci.md 的脚本表：${inv.missingDoc.join(', ')}`);
  }
  if (inv.missingCiSelfTest.length > 0) {
    problems.push(`这些门在 .github/workflows/ci.yml 里从不跑 --self-test：${inv.missingCiSelfTest.join(', ')}`);
  }
  if (inv.failingSelfTest && inv.failingSelfTest.length > 0) {
    problems.push(`这些门的 --self-test 真的跑不通（rc≠0）：${inv.failingSelfTest.join(', ')}`);
  }
  if (inv.exitOnlySelfTest && inv.exitOnlySelfTest.length > 0) {
    problems.push(
      `这些门的 --self-test 只交了个退出码、没自证测了什么（无 JSON/schema/ok）：${inv.exitOnlySelfTest.join(', ')}`,
    );
  }
  // 工具侧同三条判据（清单的门槛是文件名，`bump_version.mjs` 不在 `check_*.mjs` 里）。
  const tl = inv.tools ?? {};
  if (tl.missingSelfTest?.length > 0) {
    problems.push(`这些工具没有 --self-test：${tl.missingSelfTest.join(', ')}`);
  }
  if (tl.missingDoc?.length > 0) {
    problems.push(`这些工具没写进 docs/ci.md 的脚本表：${tl.missingDoc.join(', ')}`);
  }
  if (tl.missingCiSelfTest?.length > 0) {
    problems.push(`这些工具在 .github/workflows/ci.yml 里从不跑 --self-test：${tl.missingCiSelfTest.join(', ')}`);
  }
  if (tl.failingSelfTest?.length > 0) {
    problems.push(`这些工具的 --self-test 真的跑不通（rc≠0）：${tl.failingSelfTest.join(', ')}`);
  }
  if (tl.exitOnlySelfTest?.length > 0) {
    problems.push(
      `这些工具的 --self-test 只交了个退出码、没自证测了什么（无 JSON/schema/ok）：${tl.exitOnlySelfTest.join(', ')}`,
    );
  }
  // 递归护栏不许成为后门：谁设了 `CSIV_GATE_CHILD=1` 让清单跳过自己，这次运行就不算数。
  if (inv.selfSkippedRecursion) {
    problems.push(
      `清单在子进程里跳过了自身（CSIV_GATE_CHILD=1）：${inv.selfSkippedRecursion} —— 本次运行不能作为发布依据`,
    );
  }
  // 第七道：混用面。只在 `--verify-gates` 时才有值（要真跑），所以先判非 null。
  //
  // S163：`null` 这个词在这里骗过人。不带 `--verify-gates` 时三个字段都是 `null`，
  // 而 `null` 在 JSON 里读起来跟「检查过、没问题」一模一样——2026-12-26 连续 18 次
  // `CI` 红在 `mixingUndeclared`，而每一次本地 `check_release_ready` 都是 rc=0，
  // 因为我读的就是这三个 `null`。字段名保持原样（`docs/ci.md` 与测试都指着它），
  // 另加一个布尔把「检查过没有」这件事单独说出来，让「没查」不再长得像「没毛病」。
  facts.mixingChecked = Array.isArray(inv.mixingUndeclared);
  if (!facts.mixingChecked) {
    facts.mixingHint =
      'mixing 三项为 null 表示**未检查**（需 --verify-gates，CI 的 Quality gates 就是这么跑的），不代表没有问题';
  }
  if (inv.mixingUndeclared && inv.mixingUndeclared.length > 0) {
    problems.push(
      `这些门的 --self-test 没声明 mixingProbes（该门要求被拒的参数组合；没有混用面就写空数组）：` +
        inv.mixingUndeclared.join(', '),
    );
  }
  if (inv.mixingRejected && inv.mixingRejected.length > 0) {
    problems.push(
      `这些门自己声明要拒的混用，真跑却没拒（rc=0 或文案里没有「--self-test 不接受」）：` +
        inv.mixingRejected.join(' | '),
    );
  }
  facts.gates = inv;

  if (tag) {
    const r = await checkTag(tag);
    facts.tag = tag;
    if (!r.ok) problems.push(r.detail);
    // S115：核完字符串，还要核代码——工作区干净吗、tag 指着当前历史吗。
    const vcsFacts = vcs ?? readVcs(tag);
    facts.vcs = vcsFacts;
    // 过程台账脏不参与 ok，但必须看得见——否则「绿」就等于把 .csiv 的改动藏起来了。
    facts.vcsProcessOnly = (vcsFacts.dirty ?? []).length === 0 && (vcsFacts.dirtyProcess ?? []).length > 0;
    // 同理：tag 之后只有台账提交时放行，但要说出来（vcs.commitsAfter 仍是 0，不参与 ok）。
    facts.commitsAfterProcessOnly = (vcsFacts.commitsAfter ?? 0) === 0 && (vcsFacts.commitsAfterAny ?? 0) > 0;
    problems.push(...inspectVcs(vcsFacts));
  }
  // 没传 `--tag` 时把「tag 这一步没做」写进报告，而不是留一个 `tag: null` 让人猜。
  facts.tagChecked = Boolean(tag);

  return {
    schema: 'release-ready@1',
    ok: problems.length === 0,
    module: mod.name,
    version: mod.version,
    tag,
    problems,
    ...facts,
  };
}

const SELF_TEST = async () => {
  const good = parseMoonMod('name = "walkzzz/torch"\nversion = "0.1.1"\nlicense = "Apache-2.0"\n');
  const bad = parseMoonMod('version = "0.1"\nlicense = "MIT"\n');
  const multiline = parseMoonMod(
    [
      'name = "walkzzz/torch"',
      'repository = "https://github.com/walkzzz/torch.mbt" // 仓库地址',
      'keywords = [',
      '  "torch", // 主关键词',
      '  "wasm",',
      ']',
      'preferred_target = "wasm"',
      '',
    ].join('\n'),
  );
  // 命令行契约：`--tag` 拼错时门禁不能当没写过这个参数。
  // 只认 `--tag <v>` / `--version <v>`，其余参数与缺值都必须非 0，并指名是哪一个。
  const cli = (args) => spawnSync(process.execPath, [SELF_PATH, ...args], { encoding: 'utf8' });
  const typo = cli(['--tga', 'v0.0.1']);
  const missingValue = cli(['--tag']);
  const wrongVersion = cli(['--version', '0.0.1']);
  // S105 新增三条：这三条在改之前都是「静默变绿」。
  const tagWithSelfTest = cli(['--tag', 'v0.0.1', '--self-test']);
  const dottedTag = cli(['--tag=v0.0.1']);
  // S126：`--tag=` / `--version=` 给的是空串，改前被当成「给了取值」放行——
  // 发布门 rc=0、tag 与 expectedVersion 皆为 ''，等于核了一个不存在的东西。
  const emptyTag = cli(['--tag=']);
  const emptyVersion = cli(['--version=']);
  const blankTag = cli(['--tag', '   ']);
  const importOnly = spawnSync(
    process.execPath,
    [
      '--input-type=module',
      '-e',
      `await import(${JSON.stringify(`file://${SELF_PATH.replace(/\\/g, '/')}`)});`,
    ],
    { cwd: ROOT, encoding: 'utf8' },
  );
  const typoText = `${typo.stdout}${typo.stderr}`;
  const missingText = `${missingValue.stdout}${missingValue.stderr}`;
  const wrongText = `${wrongVersion.stdout}${wrongVersion.stderr}`;
  const tagSelfText = `${tagWithSelfTest.stdout}${tagWithSelfTest.stderr}`;
  const dottedText = `${dottedTag.stdout}${dottedTag.stderr}`;
  const emptyTagText = `${emptyTag.stdout}${emptyTag.stderr}`;
  const emptyVersionText = `${emptyVersion.stdout}${emptyVersion.stderr}`;
  const blankTagText = `${blankTag.stdout}${blankTag.stderr}`;
  const importText = `${importOnly.stdout}${importOnly.stderr}`;

  const argsOk =
    typo.status !== 0 &&
    /unknown argument --tga/.test(typoText) &&
    missingValue.status !== 0 &&
    /--tag/.test(missingText) &&
    wrongVersion.status !== 0 &&
    /moon\.mod/.test(wrongText);
  // `--self-test` 与 `--tag` 同时出现时必须拒绝，而不是把 tag 丢掉只跑自检。
  const tagWithSelfTestOk = tagWithSelfTest.status !== 0 && /--self-test/.test(tagSelfText);
  // 空取值与空白取值都必须当参数错误：下游每个门只会把它当成「调用方要求的那个值」，
  // 放行即「核了一个空」。三条要各自点名参数名，别只报一句「参数错误」。
  const emptyValueRejected = emptyTag.status !== 0 && /--tag/.test(emptyTagText)
    && /取值为空/.test(emptyTagText)
    && emptyVersion.status !== 0 && /--version/.test(emptyVersionText)
    && /取值为空/.test(emptyVersionText)
    && blankTag.status !== 0 && /取值为空/.test(blankTagText);
  // 反向对照：合法取值不能被这条新规则误伤（否则「全拒了」也能让上面那条变绿）。
  const nonEmptyStillPasses = dottedTag.status !== 0
    && /!=/.test(dottedText) && !/取值为空/.test(dottedText);
  // `--tag=v0.0.1` 是共享 argv 的合法写法；私有副本不认，会报 unknown argument。
  const dottedTagOk = dottedTag.status !== 0 && /!=/.test(dottedText) && !/unknown argument/.test(dottedText);
  // 导入本模块不应该跑一次发布检查（改前顶层有 `await main()`）。
  const importableOk = !/release-ready@1/.test(importText);
  // 门禁清单自证：四道静态证据（磁盘 / argv / 文档 / CI）+ 一道行为证据。
  //
  // 下面的 12 是**故意写死的**：它挡的是「门被删掉」这种静默退化。加门时必须来这里 +1，
  // 而删门时忘了改，这里就成了唯一的报警器——用动态值（`inv.count === 磁盘门数`）
  // 等于每次都跟自己比，永远相等，等于没检查。
  const inv = await inspectGates();
  const inventoryOk =
    inv.count >= 12 &&
    inv.missingArgv.length === 0 &&
    inv.missingSelfTest.length === 0 &&
    inv.missingDoc.length === 0 &&
    inv.missingCiSelfTest.length === 0 &&
    inv.failingSelfTest === null &&
    inv.exitOnlySelfTest === null &&
    // 原来是硬编码 `=== 1`：加第二个带自检的工具，自检立刻变红——**清单的长度被写死在
    // 自检里**，于是「加一个工具」这件正常的事必须先改自检才不会误报。改成对表本身取长度，
    // 少一个工具仍由下面的 `toolDropCaught` / `toolNoSelfTestCaught` 钉住。
    inv.tools?.count === TOOL_SELF_TESTS.length &&
    inv.tools.missingSelfTest.length === 0 &&
    inv.tools.missingDoc.length === 0 &&
    inv.tools.missingCiSelfTest.length === 0 &&
    inv.tools.failingSelfTest === null &&
    inv.tools.exitOnlySelfTest === null;
  // 工具覆盖度必须能抓「CI 里那行被删了」——这正是不以 `check_` 开头的文件此前无人管的地方。
  const toolDrop = inspectToolCoverage({
    sources: { 'bump_version.mjs': "if (args.includes('--self-test')) {}\n" },
    ciDoc: '| `scripts/bump_version.mjs` | 升版 |',
    ciYml: 'node scripts/bump_version.mjs 0.1.1\n',
    tools: ['bump_version.mjs'],
  });
  const toolDropCaught = toolDrop.missingCiSelfTest.join(',') === 'bump_version.mjs'
    && toolDrop.missingSelfTest.length === 0
    && toolDrop.missingDoc.length === 0;
  // 反向：三处都写对了不许报。
  const toolClean = inspectToolCoverage({
    sources: { 'bump_version.mjs': "if (args.includes('--self-test')) {}\n" },
    ciDoc: '| `scripts/bump_version.mjs` | 升版 |',
    ciYml: '          node scripts/bump_version.mjs --self-test\n',
    tools: ['bump_version.mjs'],
  });
  const toolCleanOk = toolClean.missingCiSelfTest.length === 0
    && toolClean.missingSelfTest.length === 0
    && toolClean.missingDoc.length === 0;
  // 源码里没有 --self-test 也必须抓。
  const toolNoSelfTest = inspectToolCoverage({
    sources: { 'bump_version.mjs': 'export function f() {}\n' },
    ciDoc: '`scripts/bump_version.mjs`',
    ciYml: 'node scripts/bump_version.mjs --self-test\n',
    tools: ['bump_version.mjs'],
  });
  const toolNoSelfTestCaught = toolNoSelfTest.missingSelfTest.join(',') === 'bump_version.mjs';
  // 第五道证据必须真的能抓坏人：注入一个「让 check_scope 自检失败」的执行器，
  // 判据要把它点名；同时自身必须排除（否则 --verify-gates 会递归跑自己）。
  const beaten = await inspectGates({
    runSelfTests: true,
    runner: (g) => (g === 'check_scope.mjs' ? 1 : 0),
  });
  const beatOk = Array.isArray(beaten.failingSelfTest)
    && beaten.failingSelfTest.join(',') === 'check_scope.mjs';
  // 自己必须也在被检查之列（S112）：原来 `selfExcluded` 断言「自身不在结果里」，
  // 那正是盲区本身。现在要求 `selfChecked === true`，且注入「自己返 1」时必须被点名。
  const selfNowChecked = beaten.selfChecked === true;
  const selfBeat = await inspectGates({
    runSelfTests: true,
    runner: (g) => (g === 'check_release_ready.mjs' ? 1 : 0),
  });
  const selfBeatOk = Array.isArray(selfBeat.failingSelfTest)
    && selfBeat.failingSelfTest.join(',') === 'check_release_ready.mjs';
  // 第六道证据必须能抓「空转的自检」：注入一个对 check_scope 只回 `{status:0, stdout:''}` 的执行器
  // （等价于顶部 `process.exit(0)` 的空壳），其余门回一份合法自检 JSON。
  // rc 全 0，所以第五道判据看不见它；只有「自报姓名」这一层能把它点名。
  const muteRunner = (g) => (g === 'check_scope.mjs'
    ? { status: 0, stdout: '' }
    : { status: 0, stdout: JSON.stringify({ schema: 'stub-selftest@1', ok: true }) });
  const muted = await inspectGates({ runSelfTests: true, runner: muteRunner });
  const beatMute = Array.isArray(muted.exitOnlySelfTest)
    && muted.exitOnlySelfTest.join(',') === 'check_scope.mjs'
    && Array.isArray(muted.failingSelfTest)
    && muted.failingSelfTest.length === 0;
  // 反向：一份合法自检 JSON 不能被误判成空转。
  const honestRunner = () => ({ status: 0, stdout: JSON.stringify({ schema: 'stub-selftest@1', ok: true }) });
  const honest = await inspectGates({ runSelfTests: true, runner: honestRunner });
  const noFalseAlarm = Array.isArray(honest.exitOnlySelfTest) && honest.exitOnlySelfTest.length === 0;

  // S115：发布门必须核代码，不只是核字符串。
  // 纯函数层：三种坏法各一条，加一条「干净时不许报」。
  const vcsClean = inspectVcs({ dirty: [], tagExists: true, tagIsAncestor: true });
  const vcsDirty = inspectVcs({ dirty: [' M docs/ci.md'], tagExists: true, tagIsAncestor: true });
  const vcsNoTag = inspectVcs({ dirty: [], tagExists: false, tagIsAncestor: false });
  const vcsOther = inspectVcs({ dirty: [], tagExists: true, tagIsAncestor: false });
  const vcsCleanOk = vcsClean.length === 0;
  const vcsDirtyCaught = vcsDirty.length === 1 && /工作区有未提交改动/.test(vcsDirty[0]);
  const vcsNoTagCaught = vcsNoTag.length === 1 && /tag 在本地不存在/.test(vcsNoTag[0]);
  const vcsOtherCaught = vcsOther.length === 1 && /不在 HEAD 的历史上/.test(vcsOther[0]);
  // S121：过程台账脏不等于「要发的东西」脏。三个方向都要钉住：
  //   只脏 .csiv → 不许报；代码脏 + 过程脏 → 必须报（且只报代码那份）；分类本身不许糊。
  const vcsProcessOnly = inspectVcs({ dirtyProcess: [' M .csiv/issues.jsonl'], tagExists: true, tagIsAncestor: true });
  const vcsProcessOnlyOk = vcsProcessOnly.length === 0;
  const vcsBoth = inspectVcs({
    dirty: [' M scripts/check_release_ready.mjs'],
    dirtyProcess: [' M .csiv/state.json'],
    tagExists: true,
    tagIsAncestor: true,
  });
  const vcsBothCaught =
    vcsBoth.length === 1 && /工作区有未提交改动/.test(vcsBoth[0]) && !vcsBoth[0].includes('.csiv');
  const splitLines = [
    ' M .csiv/issues.jsonl',
    ' M docs/ci.md',
    ' M .csiv/处置.md',
    'R  old.mbt -> .csiv/复盘报告-S120.md',
    ' M scripts/check_perf_commit.mjs',
  ];
  const split = splitProcessDirty(splitLines);
  const splitCorrect =
    split.process.length === 3
    && split.code.length === 2
    && split.code.join('|') === ' M docs/ci.md| M scripts/check_perf_commit.mjs';
  const splitPath = porcelainPath('R  old.mbt -> .csiv/x.md') === '.csiv/x.md';
  // S123：tag 之后有源码提交必须拦；只有台账提交必须放行。
  const behind = inspectVcs({ commitsAfter: 2, commitsAfterAny: 2, tagExists: true, tagIsAncestor: true });
  const behindCaught = behind.length === 1 && /tag 之后还有 2 个源码提交/.test(behind[0]);
  const behindProcessOnly = inspectVcs({ commitsAfter: 0, commitsAfterAny: 3, tagExists: true, tagIsAncestor: true });
  const behindQuiet = behindProcessOnly.length === 0;
  // 接线层：注入脏工作区走一遍完整判定，必须 ok:false 且点名工作区。
  // 干净时只断言「不报这三类」，不要求整体 ok——否则仓库里任何一处别的红都会冒充这条断言失败。
  const liveTag = `v${parseMoonMod(await read('moon.mod')).version}`;
  const wiredDirty = await checkReleaseReady({
    tag: liveTag,
    vcs: { dirty: [' M docs/ci.md'], tagExists: true, tagIsAncestor: true },
  });
  const wiredClean = await checkReleaseReady({
    tag: liveTag,
    vcs: { dirty: [], tagExists: true, tagIsAncestor: true },
  });
  const VCS_RX = /工作区有未提交改动|tag 在本地不存在|不在 HEAD 的历史上/;
  // 接线层第二向：只脏 .csiv 时必须放行，且必须把这件事写进报告（vcsProcessOnly）。
  const wiredProcess = await checkReleaseReady({
    tag: liveTag,
    vcs: { dirty: [], dirtyProcess: [' M .csiv/issues.jsonl'], tagExists: true, tagIsAncestor: true },
  });
  const wiredProcessOnlyReleased =
    wiredProcess.problems.every((p) => !VCS_RX.test(p))
    && wiredProcess.vcsProcessOnly === true
    && wiredProcess.vcs.dirtyProcess.length === 1;
  const wiredProcessCounted = await checkReleaseReady({
    tag: liveTag,
    vcs: { dirty: [' M docs/ci.md'], dirtyProcess: [' M .csiv/issues.jsonl'], tagExists: true, tagIsAncestor: true },
  });
  // 代码脏仍然red：过程豁免不能捎带放过代码。
  const wiredProcessNoSlip =
    wiredProcessCounted.ok === false
    && wiredProcessCounted.vcsProcessOnly === false
    && wiredProcessCounted.problems.some((p) => VCS_RX.test(p));
  // 接线层第三向：tag 之后有源码提交必须红；只有台账提交时必须绿而且写出来。
  const wiredBehind = await checkReleaseReady({
    tag: liveTag,
    vcs: { dirty: [], dirtyProcess: [], tagExists: true, tagIsAncestor: true, commitsAfter: 1, commitsAfterAny: 2 },
  });
  const wiredBehindCaught =
    wiredBehind.ok === false && wiredBehind.problems.some((p) => /tag 之后还有 1 个源码提交/.test(p));
  const wiredBehindProcess = await checkReleaseReady({
    tag: liveTag,
    vcs: { dirty: [], dirtyProcess: [], tagExists: true, tagIsAncestor: true, commitsAfter: 0, commitsAfterAny: 2 },
  });
  const wiredBehindProcessOnly =
    wiredBehindProcess.problems.every((p) => !/tag 之后还有/.test(p))
    && wiredBehindProcess.commitsAfterProcessOnly === true;
  const wiredDirtyCaught =
    wiredDirty.ok === false && wiredDirty.problems.some((p) => VCS_RX.test(p)) && wiredDirty.vcs.dirty.length === 1;
  const wiredCleanQuiet = wiredClean.problems.every((p) => !VCS_RX.test(p));

  // 归档归属：文件名说 S124、内容自称 S126 是 2026-12-25 真实发生过的数据损坏。
  // 三条各管一种失败：错位 / 无自称 / 正确配对不许报警（防止「全报红」也能让前两条变绿）。
  const archiveMismatchCaught = (() => {
    const got = ledgerArchiveProblems([
      { name: '复盘报告-S124.md', head: '# 事后复盘报告 · S126\n\n- 时间: ...\n' },
    ]);
    return got.length === 1 && /放进了这个格子/.test(got[0]) && /S126/.test(got[0]) && /S124/.test(got[0]);
  })();
  const archiveUntitledCaught = (() => {
    const got = ledgerArchiveProblems([{ name: '复盘报告-S120.md', head: '# 事后复盘报告 · torch.mbt\n' }]);
    return got.length === 1 && /没有任务号/.test(got[0]);
  })();
  const archiveMatchQuiet = (() => {
    const got = ledgerArchiveProblems([
      { name: '复盘报告-S124.md', head: '# 事后复盘报告 · S124\n' },
      { name: '复盘报告-S126.md', head: '# 事后复盘报告 · S126\n' },
      { name: '复盘报告.md', head: '# 事后复盘报告 · S126\n' },
      { name: '复盘报告-torch_mbt.md', head: '# 事后复盘报告 · torch.mbt\n' },
    ]);
    return got.length === 0;
  })();
  // 行为证据：磁盘上真实的归档全部自洽。这一条让上面三条不至于只是「纯函数被喂对了」。
  const liveArchivesConsistent = (() => {
    const dir = path.join(ROOT, '.csiv');
    let names = [];
    try {
      names = readdirSync(dir).filter((n) => /^复盘报告-S\d+\.md$/.test(n));
    } catch {
      return { skipped: true, ok: true, count: 0 };
    }
    const entries = names.map((name) => {
      let head = '';
      try {
        head = readFileSync(path.join(dir, name), 'utf8');
      } catch {
        /* 读不到就交给判据报「没有任务号」 */
      }
      return { name, head };
    });
    const bad = ledgerArchiveProblems(entries);
    return { skipped: false, ok: bad.length === 0, count: entries.length, bad };
  })();

  // 第七道证据（混用面）的**判据本身**也要被测：字段三态 + 「拒了」的两件事。
  // 不测判据，判据写松了（比如空数组也当没声明、或只看 rc 不看文案）照样一路绿。
  const probeField = (v) =>
    readMixingProbes(JSON.stringify(v === undefined ? { schema: 'x@1', ok: true } : { schema: 'x@1', ok: true, mixingProbes: v }));
  const mixingReadOk =
    Array.isArray(probeField([])) &&
    probeField([]).length === 0 &&
    Array.isArray(probeField([['--build']])) &&
    probeField([['--build']])[0][0] === '--build' &&
    probeField(undefined) === null &&
    probeField('--build') === null &&
    probeField([[]]) === null &&
    probeField([['--build', 2]]) === null &&
    readMixingProbes('not json') === null &&
    readMixingProbes('null') === null;
  const mixingJudgeOk =
    judgeMixingProbe({ status: 1, output: 'x --self-test 不接受 --build' }) === true &&
    judgeMixingProbe({ status: 0, output: '--self-test 不接受' }) === false &&
    judgeMixingProbe({ status: 1, output: 'boom' }) === false &&
    judgeMixingProbe({}) === false;

  const tpMatch = testingPinProblem('import {\n  "walkzzz/torch@0.1.1",\n  "walkzzz/mtest@0.1.90",\n}\n', '0.1.1');
  const tpStale = testingPinProblem('import { "walkzzz/torch@0.1.0" }', '0.1.1');
  const tpAbsent = testingPinProblem('import { "walkzzz/mtest@0.1.90" }', '0.1.1');
  const mpGood = mtestPinProblem(
    'import { "walkzzz/torch@0.1.1", "walkzzz/mtest@0.1.91" }',
    "const MTEST_PIN = 'walkzzz/mtest@0.1.91';\n",
    '当前 mtest 钉：`walkzzz/mtest@0.1.91`\n',
  );
  const mpToolsStale = mtestPinProblem(
    'import { "walkzzz/mtest@0.1.91" }',
    "const MTEST_PIN = 'walkzzz/mtest@0.1.90';\n",
    '当前 mtest 钉：`walkzzz/mtest@0.1.91`\n',
  );
  const mpDocMissing = mtestPinProblem(
    'import { "walkzzz/mtest@0.1.91" }',
    "const MTEST_PIN = 'walkzzz/mtest@0.1.91';\n",
    '把钉与本文件、tools 的当前钉一起改。\n',
  );
  const mpOk = mpGood.problems.length === 0 && mpGood.pin === '0.1.91'
    && mpGood.toolsPin === '0.1.91' && mpGood.docPin === '0.1.91'
    && mpToolsStale.problems.some((x) => /MTEST_PIN=walkzzz\/mtest@0\.1\.90/.test(x))
    && mpDocMissing.problems.some((x) => /docs\/mtest\.md 缺少/.test(x));

  const tpOk = tpMatch.problem === null && tpMatch.pin === '0.1.1'
    && tpStale.pin === '0.1.0' && /不一致/.test(tpStale.problem ?? '')
    && tpAbsent.pin === null && /缺少/.test(tpAbsent.problem ?? '');

  const ok =
    tpOk &&
    mpOk &&
    good.version === '0.1.1' &&    good.license === 'Apache-2.0' &&
    bad.license === 'MIT' &&
    Array.isArray(multiline.keywords) &&
    multiline.keywords.join(',') === 'torch,wasm' &&
    multiline.repository === 'https://github.com/walkzzz/torch.mbt' &&
    multiline.preferred_target === 'wasm' &&
    argsOk &&
    emptyValueRejected &&
    nonEmptyStillPasses &&
    tagWithSelfTestOk &&
    dottedTagOk &&
    importableOk &&
    inventoryOk &&
    toolDropCaught &&
    toolCleanOk &&
    toolNoSelfTestCaught &&
    beatOk &&
    selfNowChecked &&
    selfBeatOk &&
    beatMute &&
    noFalseAlarm &&
    vcsCleanOk &&
    vcsDirtyCaught &&
    vcsNoTagCaught &&
    vcsOtherCaught &&
    wiredDirtyCaught &&
    wiredCleanQuiet &&
    archiveMismatchCaught &&
    archiveUntitledCaught &&
    archiveMatchQuiet &&
    liveArchivesConsistent.ok &&
    vcsProcessOnlyOk &&
    vcsBothCaught &&
    splitCorrect &&
    splitPath &&
    wiredProcessOnlyReleased &&
    wiredProcessNoSlip &&
    behindCaught &&
    behindQuiet &&
    wiredBehindCaught &&
    wiredBehindProcessOnly &&
    mixingReadOk &&
    mixingJudgeOk;
  return {
    schema: 'release-ready-selftest@2',
    mixingProbes: [['--verify-gates']],
    gateMixing: { readOk: mixingReadOk, judgeOk: mixingJudgeOk },
    good,
    bad,
    multiline,
    args: {
      typo: { rc: typo.status, text: typoText.trim().split('\n').slice(-1)[0] ?? '' },
      missingValue: { rc: missingValue.status, text: missingText.trim().split('\n').slice(-1)[0] ?? '' },
      wrongVersion: { rc: wrongVersion.status, text: wrongText.trim().split('\n').slice(-1)[0] ?? '' },
    },
    tagWithSelfTest: { rc: tagWithSelfTest.status, ok: tagWithSelfTestOk },
    emptyValue: {
      tag: { rc: emptyTag.status, ok: /取值为空/.test(emptyTagText) },
      version: { rc: emptyVersion.status, ok: /取值为空/.test(emptyVersionText) },
      blank: { rc: blankTag.status, ok: /取值为空/.test(blankTagText) },
    },
    dottedTag: { rc: dottedTag.status, ok: dottedTagOk },
    importable: { rc: importOnly.status, ok: importableOk },
    inventory: { ...inv, ok: inventoryOk },
    gateSelfTest: { beaten: beaten.failingSelfTest, beatOk, selfNowChecked, selfBeatOk },
    gateProof: { muted: muted.exitOnlySelfTest, beatMute, noFalseAlarm },
    toolCoverage: { drop: toolDrop.missingCiSelfTest, toolDropCaught, toolCleanOk, toolNoSelfTestCaught },
    vcs: {
      cleanOk: vcsCleanOk,
      dirtyCaught: vcsDirtyCaught,
      noTagCaught: vcsNoTagCaught,
      otherCommitCaught: vcsOtherCaught,
      wiredDirtyCaught,
      wiredCleanQuiet,
      processOnlyOk: vcsProcessOnlyOk,
      bothCaught: vcsBothCaught,
      splitCorrect,
      splitPath,
      wiredProcessOnlyReleased,
      wiredProcessNoSlip,
      behindCaught,
      behindQuiet,
      wiredBehindCaught,
      wiredBehindProcessOnly,
    },
    testingPin: { match: tpMatch, stale: tpStale, absent: tpAbsent, ok: tpOk },
    mtestPin: {
      good: mpGood,
      toolsStale: mpToolsStale,
      docMissing: mpDocMissing,
      ok: mpOk,
    },
    ledgerArchives: {
      mismatchCaught: archiveMismatchCaught,
      untitledCaught: archiveUntitledCaught,
      matchQuiet: archiveMatchQuiet,
      live: liveArchivesConsistent,
    },
    argsOk,
    emptyValueRejected,
    nonEmptyStillPasses,
    ok,
  };
};

const isMain = () => {
  try {
    return path.resolve(process.argv[1] ?? '') === path.resolve(SELF_PATH);
  } catch {
    return false;
  }
};

const main = async () => {
  const args = parseSharedArgs(process.argv.slice(2), SPEC);
  if (!args.ok) rejectArgs('check_release_ready', args.detail);

  if (args.flags.has('self-test')) {
    // 混用两种语义没有意义：要么自检，要么检查工作区。静默丢掉 tag 才是真问题。
    if (args.values.tag || args.values.version || args.flags.has('verify-gates')) {
      rejectArgs('check_release_ready', '--self-test 不接受 --tag / --version / --verify-gates（请分两次运行）');
    }
    const r = await SELF_TEST();
    console.log(JSON.stringify(r, null, 2));
    if (!r.ok) process.exit(1);
    return;
  }

  const result = await checkReleaseReady({
    tag: args.values.tag ?? null,
    version: args.values.version ?? null,
    verifyGates: args.flags.has('verify-gates'),
  });
  console.log(JSON.stringify(result, null, 2));
  if (!result.ok) {
    console.error(`release-ready 检查失败：\n - ${result.problems.join('\n - ')}`);
    process.exit(1);
  }
};

if (isMain()) await main();
