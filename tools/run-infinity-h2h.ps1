param(
  [int]$Maps = 100,
  [int]$Seed = 13000000,
  [int]$Threads = 16,
  [string]$Root = "outputs\infinity\benchmark\h2h-v1"
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$log = Join-Path $Root "progress.log"
"START $(Get-Date -Format o) maps=$Maps seed=$Seed threads=$Threads" | Add-Content -Encoding UTF8 $log
$pairs = @(
  @{ Name = "base_vs_g1"; A = "infinity"; B = "infinity_g1" },
  @{ Name = "base_vs_g2"; A = "infinity"; B = "infinity_g2" },
  @{ Name = "g1_vs_g2"; A = "infinity_g1"; B = "infinity_g2" }
)
foreach ($p in $pairs) {
  $dir = Join-Path $Root $p.Name
  if (Test-Path (Join-Path $dir "summary.json")) { "skip $($p.Name)" | Add-Content -Encoding UTF8 $log; continue }
  New-Item -ItemType Directory -Force -Path $dir | Out-Null
  "BEGIN $($p.Name) $(Get-Date -Format o)" | Add-Content -Encoding UTF8 $log
  $t0 = Get-Date
  & node tools\infinity-h2h.mjs --a $p.A --b $p.B --depth 96 --width 3 --threads $Threads --maps $Maps --seed $Seed --dir $dir --quiet *> (Join-Path $dir "run.log")
  if ($LASTEXITCODE -ne 0) { "FAIL $($p.Name) exit=$LASTEXITCODE" | Add-Content -Encoding UTF8 $log; throw "h2h failed $($p.Name)" }
  $s = Get-Content (Join-Path $dir "summary.json") -Raw | ConvertFrom-Json
  $secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
  "DONE $($p.Name) win=$($s.summary.win) loss=$($s.summary.loss) double=$($s.summary.double) timeout=$($s.summary.timeout) n=$($s.summary.total) wall=$secs" | Add-Content -Encoding UTF8 $log
}
# Original (pre-v2e) wasm versus current v2e, both at 96/3, via infinity-selfplay.
$odir = Join-Path $Root "base_vs_orig"
if (-not (Test-Path (Join-Path $odir "summary.json"))) {
  New-Item -ItemType Directory -Force -Path $odir | Out-Null
  "BEGIN base_vs_orig (original pre-v2e wasm is B) $(Get-Date -Format o)" | Add-Content -Encoding UTF8 $log
  $t0 = Get-Date
  & node tools\infinity-selfplay.mjs --depth 96 --width 3 --odepth 96 --owidth 3 --threads $Threads --maps $Maps --seed $Seed --owasm outputs\infinity\challenge\base-backup\kf_infinity.wasm --dir $odir --quiet *> (Join-Path $odir "run.log")
  if ($LASTEXITCODE -ne 0) { "FAIL base_vs_orig exit=$LASTEXITCODE" | Add-Content -Encoding UTF8 $log; throw "selfplay failed" }
  $s = Get-Content (Join-Path $odir "summary.json") -Raw | ConvertFrom-Json
  $secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
  "DONE base_vs_orig win=$($s.summary.win) loss=$($s.summary.loss) double=$($s.summary.double) timeout=$($s.summary.timeout) n=$($s.summary.total) wall=$secs" | Add-Content -Encoding UTF8 $log
}
"ALLDONE $(Get-Date -Format o)" | Add-Content -Encoding UTF8 $log
