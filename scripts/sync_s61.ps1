# sync_s61.ps1 — 在本地 torch.mbt 仓库根目录运行
$ErrorActionPreference = "Stop"

function Run-Git {
  param([string[]]$GitArgs)
  & git @GitArgs
  if ($LASTEXITCODE -ne 0) {
    throw ("git " + ($GitArgs -join " ") + " exited with code $LASTEXITCODE")
  }
}

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0) {
  throw "Not a git repository, or git status failed."
}
if ($dirty) {
  throw "Working tree is not clean. Commit or stash your changes before running this script."
}

Run-Git -GitArgs @("fetch", "origin", "--prune")
Run-Git -GitArgs @("checkout", "-B", "finish-s61", "origin/main")

Run-Git -GitArgs @("restore", "--source=origin/sync-s61-patch", "--", "s61-part1.patch", "s61-part2.patch", "s61-part3.patch")
Run-Git -GitArgs @("apply", "--whitespace=nowarn", "s61-part1.patch")
Run-Git -GitArgs @("apply", "--whitespace=nowarn", "s61-part2.patch")
Run-Git -GitArgs @("apply", "--whitespace=nowarn", "s61-part3.patch")
Remove-Item -Force "s61-part1.patch", "s61-part2.patch", "s61-part3.patch"

Run-Git -GitArgs @("add", "-A")
Run-Git -GitArgs @(
  "commit",
  "-m", "sync: apply S53-S61 (v0.1.209) from cloud workspace",
  "-m", "Co-Authored-By: OpenSeek <seekmoon@moonbitlang.com>"
)

# 推送前先跑本地质量门禁；如不需要可注释掉下面三行
& powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\quality_gate.ps1"
if ($LASTEXITCODE -ne 0) {
  throw "quality_gate.ps1 failed; not pushing."
}

Run-Git -GitArgs @("push", "origin", "finish-s61:main")
Run-Git -GitArgs @("push", "origin", "--delete", "sync-s61-patch")

Run-Git -GitArgs @("checkout", "main")
Run-Git -GitArgs @("pull", "--ff-only", "origin", "main")
Run-Git -GitArgs @("branch", "-D", "finish-s61")

Write-Host "Done: S53-S61 pushed to origin/main, version 0.1.209."