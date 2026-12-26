# Project Agents.md Guide

This is a [MoonBit](https://docs.moonbitlang.com) project.

You can browse and install extra skills here:
<https://github.com/moonbitlang/skills>

## Project Structure

- MoonBit packages are organized per directory; each directory contains a
  `moon.pkg` file listing its dependencies. Each package has its files and
  blackbox test files (ending in `_test.mbt`) and whitebox test files (ending in
  `_wbtest.mbt`).

- In the toplevel directory, there is a `moon.mod` file listing module
  metadata.

## Coding convention

- MoonBit code is organized in block style, each block is separated by `///|`,
  the order of each block is irrelevant. In some refactorings, you can process
  block by block independently.

- Try to keep deprecated blocks in file called `deprecated.mbt` in each
  directory.

## Tooling

- `moon fmt` is used to format your code properly.

- `moon ide` provides project navigation helpers like `peek-def`, `outline`, and
  `find-references`. See $moonbit-agent-guide for details.

- `moon info` is used to update the generated interface of the package, each
  package has a generated interface file `.mbti`, it is a brief formal
  description of the package. If nothing in `.mbti` changes, this means your
  change does not bring the visible changes to the external package users, it is
  typically a safe refactoring.

- In the last step, run `moon info && moon fmt` to update the interface and
  format the code. Check the diffs of `.mbti` file to see if the changes are
  expected.

- **Before a release, run `pwsh -NoProfile -File scripts/quality_gate.ps1`
  (add `-QualityOnly` to skip tests and coverage) — before `bump_version.mjs`,
  not after.** That script runs the same gate list as `CI`'s `Quality gates` job.
  Run it after the bump and two gates go red **by design**, which reads like a
  regression and is not one: `moon info + mbti drift` requires `*.mbti` to be
  already committed (the bump rewrites `pkg.generated.mbti`'s VERSION), and
  `check_release_tags` RT-5 requires the used table's newest entry to equal
  `moon.mod` (which only the `release` registration makes true). Measured
  2026-12-26: 27/29 after the bump, 29/29 at the same tree before it. Running individual gates by hand is
  not equivalent, in two measured ways (both 2026-12-26):
  - `check_release_ready.mjs` without `--verify-gates` leaves
    `mixingUndeclared` / `mixingDeclared` / `mixingRejected` as `null` — it did
    not check them. Read `mixingChecked` (it is `false` in that case), not
    `mixingUndeclared: null`.
  - `moon check --target native` without `--deny-warn` reports warnings that
    `CI` turns into errors. `CI` runs `moon check --deny-warn --target <t>` for
    every target; 13 `deprecated_syntax` warnings are 13 errors there and 0
    locally.

  Result of missing both: 18 consecutive red `CI` runs on `main` across
  versions 0.1.313–0.1.317 while every local check reported `rc=0`.

- `README.md` is a byte-identical mirror of `README.mbt.md`: GitHub does not treat
  `README.mbt.md` as the repository README (`GET /repos/.../readme` returns 404, the
  landing page then renders nothing), so the root copy exists for GitHub only.
  Edit `README.mbt.md`, then run `node scripts/check_readme_sync.mjs --fix`; CI's
  `README mirror` step fails when the two drift.

- Run `moon test` to check tests pass. MoonBit supports snapshot testing; when
  changes affect outputs, run `moon test --update` to refresh snapshots.

## Concurrent agent lines (read this before starting a round)

More than one agent line works in this repository at the same time. Two lines
that each pick "the next roadmap item" build the same thing twice and spend a
version number doing it — measured 2026-12-25, when both lines wrote an
equivalent `tensor/` test file in the same hour and one line's work had to be
discarded.

**Write domains.** Stay inside yours; do not edit the other's files.

- **perf/gate line** owns `scripts/**`, `.csiv/**`, `docs/perf-commitment.md`,
  `docs/perf-baseline.json`, `docs/ci.md`, `docs/release-tags.md`. It owns the
  thirteen gates, the perf baseline and the CSIV ledger.
- **src line** owns `core/**`, `tensor/**`, `ops/**`, `nn/**`, `optim/**`,
  `train/**` — sources and tests — plus the `docs/limits.md` /
  `docs/errors.md` entries those packages own.

Both lines append to `CHANGELOG.md` and `docs/roadmap.md`, each only its own
section: one `## [x.y.z]` block per release (newest first), one sprint section
per round. `README.md` is never hand-edited — only `bump_version.mjs` writes it,
then `check_readme_sync.mjs --fix`.

**Claim the version number before you run the gates.** A number is lost by the
line that spends ten minutes on gates and pushes second, so the claim happens
first, in a commit of its own that touches one file:

1. `git pull --rebase`, read `next` in `docs/release-tags.md`.
2. Write your claim into that file (`claimed:`, `line:`, `at:`) and push the
   one-file commit **without** bumping `moon.mod` — the released version does not
   change, so no gate goes red in this window. If the push is rejected, rebase
   and re-read `next`; the collision shows up in this file and nowhere else,
   which is the point.
3. Then run the gates, `node scripts/bump_version.mjs x.y.z`, move your claim
   into the used table, set the next number, and push with
   `git push --atomic origin main refs/tags/vx.y.z`.

Never bump to a number you did not claim, and never hold two claims. A claim
that goes unused for a day is cleared in the release that follows it.

- Prefer `assert_eq` or `assert_true(pattern is Pattern(...))` for results that
  are stable or very unlikely to change. For snapshot tests that record
  structured debugging output, derive `Debug` and use `debug_inspect`, rather
  than deriving `Show` for debugging. For solid, well-defined results (e.g.
  scientific computations), prefer assertion tests. You can use
  `moon coverage analyze > uncovered.log` to see which parts of your code are
  not covered by tests.
