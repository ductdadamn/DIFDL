param([string]$Manifest = "", [int]$Epochs = 10, [int]$Batch = 2, [int]$Size = 512, [string]$Out = "runs/v1", [switch]$RandomInit)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python smoke.py
if ($LASTEXITCODE -ne 0) { throw "Smoke test failed" }
if (!$Manifest) { Write-Host "Smoke PASS. Provide -Manifest path/to/manifest.csv to train."; exit 0 }
$args2 = @("run.py", "train", "--manifest", $Manifest, "--epochs", "$Epochs", "--batch", "$Batch", "--size", "$Size", "--out", $Out)
if (!$RandomInit) { $args2 += "--pretrained" }
python @args2
if ($LASTEXITCODE -ne 0) { throw "Training failed" }
Write-Host "Results: $(Join-Path $PSScriptRoot $Out)"
