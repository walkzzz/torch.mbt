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
