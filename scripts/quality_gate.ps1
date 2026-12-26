# quality_gate.ps1 -- local Windows mirror of the CI quality gates.
#
# Usage (from the repository root or anywhere):
#   powershell -ExecutionPolicy Bypass -File .\scripts\quality_gate.ps1
#
# Optional switches:
#   -QualityOnly   run quality gates only (skip tests and coverage)
#   -SkipCoverage  skip the coverage rebuild and threshold gate
#   -Root <path>   explicit repository root (defaults to the script's parent)
param(
  [string]$Root = "",
  [switch]$QualityOnly,
  [switch]$SkipCoverage
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
  $candidate = Split-Path -Parent $PSScriptRoot
  if (Test-Path (Join-Path $candidate "moon.mod")) {
    $Root = $candidate
  } elseif (Test-Path (Join-Path (Get-Location) "moon.mod")) {
    $Root = (Get-Location).Path
  } else {
    throw "cannot find moon.mod; run this from the repository root or pass -Root"
  }
}

$Root = (Resolve-Path $Root).Path
Push-Location $Root

$script:Passes = 0
$script:Failures = @()

function Invoke-Step {
  param(
    [string]$Name,
    [scriptblock]$Body
  )
  Write-Host ""
  Write-Host "==> $Name" -ForegroundColor Cyan
  $global:LASTEXITCODE = 0
  $code = 0
  try {
    & $Body
    $code = $LASTEXITCODE
  } catch {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    $code = 1
  }
  if ($code -ne 0) {
    Write-Host "FAIL $Name (exit=$code)" -ForegroundColor Red
    $script:Failures += $Name
  } else {
    Write-Host "PASS $Name" -ForegroundColor Green
    $script:Passes++
  }
}

try {
  Write-Host "MoonBit local quality gate (root: $Root)"

  # 只打印，不作任何断言：工具链版本印出来是给人看的，不进 steps。
  # 它曾经是一个 Invoke-Step，于是 `passed steps: 24` 里有 1 步什么都没验。
  Write-Host "==> toolchain (info only, not a step)" -ForegroundColor DarkGray
  & moon version --all

  Invoke-Step "moon fmt --check" {
    & moon fmt --check
  }

  foreach ($target in @("native", "wasm", "wasm-gc", "js")) {
    Invoke-Step "moon check --deny-warn --target $target" {
      & moon check --deny-warn --target $target
    }
  }

  Invoke-Step "moon info + mbti drift" {
    & moon info
    if ($LASTEXITCODE -eq 0) {
      # `--ignore-cr-at-eol`：CI 上 checkout 出来的 mbti 是 LF，本机 `moon info` 可能写 CRLF，
      # 不忽略行尾会让「内容一致、换行不同」被判成 drift —— 那是在测平台，不是在测接口。
      & git diff --exit-code --ignore-cr-at-eol -- '*.mbti'
    }
  }

  foreach ($gate in @(
    "check_release_ready",
    "check_scope",
    "check_formal",
    "check_quickstart",
    "check_limits",
    "check_errors",
    "check_seed_defaults",
    "check_probe_tests",
    "check_roadmap_versions",
    "check_attr_int_reads",
    "check_deprecated_syntax",
    "check_readme_sync",
    "check_eol",
    "check_release_tags",
    "check_local_mirror"
  )) {
    Invoke-Step "node scripts/$gate.mjs --self-test" {
      & node "scripts/$gate.mjs" --self-test
    }
    Invoke-Step "node scripts/$gate.mjs" {
      & node "scripts/$gate.mjs"
    }
  }

  # 清单自身也在被检查之列：逐门真跑一次 --self-test，并核它有没有自证。
  # 上面那个循环只保证「自检返回 0」，而 rc=0 有两种含义——断言全过了，和一行都没跑。
  Invoke-Step "node scripts/check_release_ready.mjs --verify-gates" {
    & node "scripts/check_release_ready.mjs" --verify-gates
  }

  # 跑不了的门必须写在这里，并给出理由。
  # `check_local_mirror.mjs` 会核这张表：磁盘上有、这里既不跑也不豁免的门，一律判红。
  $skip = @{
    "check_bench"     = "需要 cmd/bench 的真实 benchmark 产物，本地镜像只做静态门"
    "check_convbench" = "需要 wasm 与 native 两份 convbench 输出，CI 里跑"
    "check_release_evidence" = "需要 release job 的 bench / memcheck 产物；本地镜像里只有 --self-test 能跑"
    "check_perf_commit" = "需要 perf JSON 实测数据，单次判定数分钟，CI 里跑"
  }
  Write-Host ""
  Write-Host "==> skipped gates (declared, not silent)" -ForegroundColor Yellow
  foreach ($name in ($skip.Keys | Sort-Object)) {
    Write-Host ("    SKIP {0}: {1}" -f $name, $skip[$name]) -ForegroundColor Yellow
  }

  if (-not $QualityOnly) {
    Invoke-Step "moon test --target all" {
      & moon test --target all
    }
    Invoke-Step "moon test --target all --release" {
      & moon test --target all --release
    }
  }

  if (-not $QualityOnly -and -not $SkipCoverage) {
    # A changed source line count can leave conflicting trace metadata in _build;
    # clean both the build and coverage traces before rebuilding instrumented tests.
    Invoke-Step "clean build for coverage" {
      & moon clean
      if ($LASTEXITCODE -eq 0) {
        & moon coverage clean
      }
    }
    Invoke-Step "moon test --enable-coverage --target native" {
      & moon test --enable-coverage --target native
    }
    Invoke-Step "coverage report + threshold" {
      $summary = Join-Path $env:TEMP "torch-coverage-summary.txt"
      $lines = & moon coverage report -f summary
      $reportExit = $LASTEXITCODE
      foreach ($line in $lines) { Write-Host $line }
      if ($reportExit -ne 0) {
        $global:LASTEXITCODE = $reportExit
      } else {
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllLines($summary, [string[]]$lines, $utf8NoBom)
        & node scripts/check_coverage.mjs $summary --min=60 --min-lib=80
      }
    }
  }
} finally {
  Pop-Location
}

Write-Host ""
Write-Host "===== quality gate summary ====="
Write-Host "passed steps: $script:Passes / $($script:Passes + $script:Failures.Count)"
Write-Host "failed steps: $($script:Failures.Count)"
if ($script:Failures.Count -gt 0) {
  Write-Host "failed: $($script:Failures -join '; ')" -ForegroundColor Red
  exit 1
}
Write-Host "ALL GATES PASSED" -ForegroundColor Green
exit 0
