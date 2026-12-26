// scripts/lib/argv.mjs — 门禁脚本共用的命令行解析器。
//
// 为什么要有它：每个 `check_*.mjs` 原本各写一遍 `argv.includes('--self-test')`、
// `argv.find((a) => a.startsWith('--since='))`，只取自己认识的键，其余静默忽略。
// 于是 `--tgas`、`--no-revers`、`--profile-ci`（少一个等号）都会让门禁照跑、照绿，
// 少判的那一项在输出里没有任何痕迹。命令行是调用方与门禁之间的契约，不认识就得报错。
//
// 用法：
//   const args = parseArgs(process.argv.slice(2), {
//     flags: ['self-test', 'no-reverse'],   // 不接受取值
//     values: ['since', 'profile'],         // 必须带取值（--k=v 或 --k v）
//     positional: 0,                        // 允许的位置参数个数，默认 0
//   });
//   if (!args.ok) rejectArgs('check_errors', args.detail);
//   args.flags.has('no-reverse'); args.values.since; args.positional[0];

export function parseArgs(argv, spec = {}) {
  const flags = new Set();
  const values = {};
  const positional = [];
  const known = [
    ...(spec.flags ?? []).map((f) => `--${f}`),
    ...(spec.values ?? []).map((v) => `--${v}=<值>`),
  ];

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (!arg.startsWith('--')) {
      positional.push(arg);
      continue;
    }
    const eq = arg.indexOf('=');
    const key = eq >= 0 ? arg.slice(2, eq) : arg.slice(2);
    const inline = eq >= 0 ? arg.slice(eq + 1) : undefined;

    if ((spec.flags ?? []).includes(key)) {
      if (inline !== undefined) {
        return { ok: false, detail: `--${key} 不接受取值（收到 --${key}=${inline}）` };
      }
      flags.add(key);
      continue;
    }
    if ((spec.values ?? []).includes(key)) {
      const value = inline ?? argv[i + 1];
      if (value === undefined || (inline === undefined && value.startsWith('--'))) {
        return { ok: false, detail: `--${key} 缺少取值（认：${known.join(' / ')}）` };
      }
      // `--k=` 与 `--k ""` 都给了一个空串。它既不是「没传」，也不是一个合法取值：
      // 放行等于把「我核了某个值」变成「我核了空」——2026-12-25 实测 `--tag=` 与
      // `--version=` 让发布门 rc=0 且 tag/expectedVersion 为 ''，`--min=` 让覆盖率
      // 门槛归零，`--since=` 让反向错误门一条不查还报 ok。这一类必须当参数错误拒掉，
      // 因为下游每个门都只会把它当成「调用方明确要求的那个值」。
      if (value.trim() === '') {
        return {
          ok: false,
          detail: `--${key} 的取值为空（--${key}= 或 --${key} ""）；空值不是「没传」，是没法核的值`,
        };
      }
      if (inline === undefined) i += 1;
      values[key] = value;
      continue;
    }
    return {
      ok: false,
      detail: `unknown argument --${key}（认：${known.length > 0 ? known.join(' / ') : '无参数'}）`,
    };
  }

  const maxPositional = spec.positional ?? 0;
  if (positional.length > maxPositional) {
    return { ok: false, detail: `unexpected positional argument ${positional[maxPositional]}` };
  }
  return { ok: true, flags, values, positional };
}

/**
 * 参数错误的统一出口：打印 `argv-error@1` 报告并以 1 退出。
 * 单独一个 schema 是为了让「命令写错」与「检查不通过」在 CI 日志里分得开。
 */
export function rejectArgs(tool, detail) {
  console.error(`${tool} 参数错误：${detail}`);
  console.log(
    JSON.stringify({ schema: 'argv-error@1', ok: false, tool, problems: [detail] }, null, 2),
  );
  process.exit(1);
}

/**
 * `--self-test` 与其它参数是互斥的两种模式（S141）。
 *
 * 自检跑的是合成样本：它不读输入、不写文件、也不比基线。于是与它一起给的参数**一个都不会
 * 生效**，而退出码是 0：
 *
 * - `check_readme_sync --fix --self-test` → 使用者以为「已修」，磁盘上一个字节都没动；
 * - `check_convbench a.txt b.txt --self-test` → 使用者以为「这两份核过了」，一份都没读；
 * - `check_coverage --self-test summary.txt` → 报出来的门槛是默认值，那份 summary 没被读；
 * - `check_errors --no-reverse --self-test` → 「关掉反向」被自检吃掉。
 *
 * `check_release_ready` 早先就按这条口径拒绝了 `--tag v0.1.999 --self-test`（S105）。
 * 那句「请分两次运行」不是客套：混着跑的错误在输出里看不出来，只能靠退出码拦。
 *
 * @param {string} tool 门禁名，进错误文本
 * @param {{flags: Set<string>, values: object, positional: string[]}} args parseArgs 的产物
 * @param {string[]} extra 与自检互斥的参数名（不带 `--`），旗标与取值都查
 */
export function rejectSelfTestMixing(tool, args, extra = []) {
  // **先问「这次到底跑不跑自检」。** 原来的实现只看 extra 有没有出现，于是
  // `check_eol --fix`（只写文件、根本不跑自检）也被判成「--self-test 不接受 --fix」——
  // 判据把「我要做这件事」当成了「我要和自检一起做这件事」。
  // 2026-12-26（S147）新门 `check_eol` 第一次在自检分支之外调用它，当场撞上：
  // 六个旧门全都在 `if (selfTest)` 里调用，所以「调用点保证有 self-test」这个隐含前提从没被验证过。
  if (!args.flags?.has('self-test')) return;
  const mixed = [
    ...extra
      .filter((k) => args.flags?.has(k) || args.values?.[k] !== undefined)
      .map((k) => `--${k}`),
    ...(args.positional ?? []),
  ];
  if (mixed.length === 0) return;
  rejectArgs(
    tool,
    `--self-test 不接受 ${mixed.join('、')}（自检只跑合成样本，不读输入也不写文件，` +
      '这些参数一个都不会生效；请分两次运行）',
  );
}
