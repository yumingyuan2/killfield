param(
  [int]$Maps = 100,
  [int]$Seed = 12000000,
  [int]$Threads = 16,
  [string]$Root = "outputs\infinity\benchmark\v1"
)
$ErrorActionPreference = "Stop"
$variants = @(
  @{ Name = "infinity"; Flags = @() },
  @{ Name = "infinity_g1"; Flags = @("--guide") },
  @{ Name = "infinity_g2"; Flags = @("--g2") }
)
$opponents = @("laika", "hybrid", "anchor_v3", "hybrid_night2", "killfield", "challenge_u38")
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$progress = Join-Path $Root "progress.log"
"START $(Get-Date -Format o) maps=$Maps seed=$Seed threads=$Threads" | Add-Content -Encoding UTF8 $progress
foreach ($v in $variants) {
  foreach ($opp in $opponents) {
    $dir = Join-Path $Root (Join-Path $v.Name $opp)
    if (Test-Path (Join-Path $dir "summary.json")) {
      "skip $($v.Name) $opp" | Add-Content -Encoding UTF8 $progress
      continue
    }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $argv = @("tools\infinity-arena.mjs") + $v.Flags + @(
      "--depth", "96", "--width", "3", "--threads", "$Threads", "--maps", "$Maps",
      "--opponent", $opp, "--seed", "$Seed", "--dir", $dir, "--quiet"
    )
    "BEGIN $($v.Name) vs $opp $(Get-Date -Format o)" | Add-Content -Encoding UTF8 $progress
    $t0 = Get-Date
    & node @argv *> (Join-Path $dir "run.log")
    $code = $LASTEXITCODE
    if ($code -ne 0) {
      "FAIL $($v.Name) vs $opp exit=$code $(Get-Date -Format o)" | Add-Content -Encoding UTF8 $progress
      throw "arena failed: $($v.Name) vs $opp exit=$code"
    }
    $s = Get-Content (Join-Path $dir "summary.json") -Raw | ConvertFrom-Json
    $secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    "DONE $($v.Name) vs $opp win=$($s.summary.win) loss=$($s.summary.loss) double=$($s.summary.double) timeout=$($s.summary.timeout) n=$($s.summary.total) rate=$($s.summary.winRate) wall=$secs" | Add-Content -Encoding UTF8 $progress
  }
}
"ALLDONE $(Get-Date -Format o)" | Add-Content -Encoding UTF8 $progress
