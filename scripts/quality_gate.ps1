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

  Invoke-Step "moon version --all" {
    & moon version --all
  }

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
      & git diff --exit-code -- '*.mbti'
    }
  }

  foreach ($gate in @(
    "check_release_ready",
    "check_scope",
    "check_formal",
    "check_quickstart",
    "check_limits",
    "check_errors"
  )) {
    Invoke-Step "node scripts/$gate.mjs --self-test" {
      & node "scripts/$gate.mjs" --self-test
    }
    Invoke-Step "node scripts/$gate.mjs" {
      & node "scripts/$gate.mjs"
    }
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
Write-Host "passed steps: $script:Passes"
Write-Host "failed steps: $($script:Failures.Count)"
if ($script:Failures.Count -gt 0) {
  Write-Host "failed: $($script:Failures -join '; ')" -ForegroundColor Red
  exit 1
}
Write-Host "ALL GATES PASSED" -ForegroundColor Green
exit 0
