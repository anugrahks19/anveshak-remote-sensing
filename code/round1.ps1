param(
    [int]$Steps = 8000,
    [int]$Size = 640,
    [int]$Batch = 2,
    [int]$Workers = 2,
    [string]$Data = "round1/round1"
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$runner = Join-Path $PSScriptRoot ".anveshak-venv/Scripts/python.exe"
if (-not (Test-Path -LiteralPath $runner)) { throw "The Anveshak Python environment is missing." }

function Invoke-Anveshak {
    param([string[]]$Arguments)
    & $runner -u @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Anveshak step failed (exit $LASTEXITCODE): $($Arguments -join ' ')" }
}

if (-not ("AnveshakExecutionState" -as [type])) {
    Add-Type @"
using System.Runtime.InteropServices;
public static class AnveshakExecutionState {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint flags);
}
"@
}
[void][AnveshakExecutionState]::SetThreadExecutionState(2147483649)
try {
$working = "runs/round1"
$deliver = "output/round1"
$a = "$working/set_a.pth"
$b = "$deliver/checkpoint.pth"
$csv = "$deliver/predictions.csv"
$repeat = "$working/predictions_reproduced.csv"
$classes = "$Data/class_list.csv"
$test = "$Data/test"
$options = @("--batch", "$Batch", "--workers", "$Workers")
New-Item -ItemType Directory -Force -Path $working,$deliver | Out-Null

$actual = 0
if (Test-Path -LiteralPath $a) {
    $actual = & $runner -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True)['steps'])" $a
    if ($LASTEXITCODE -ne 0) { throw "Unable to read Set A checkpoint." }
}
if ([int]$actual -lt $Steps) {
    $training = @("train.py", "--data", $Data, "--output", $a, "--size", "$Size", "--steps", "$Steps") + $options
    if ([int]$actual -gt 0) { $training += @("--resume", $a) }
    Invoke-Anveshak $training
}

Invoke-Anveshak (@("run.py", "audit", "--checkpoint", $a, "--dataset", "$Data/dataset_A", "$Data/dataset_B",
                   "--output", "$working/audit_A.json") + $options)
Invoke-Anveshak (@("run.py", "enroll", "--start", $a, "--new", "$Data/dataset_B", "--old", "$Data/dataset_A",
                   "--stage", "B", "--output", $b) + $options)
Invoke-Anveshak (@("run.py", "audit", "--checkpoint", $b, "--dataset", "$Data/dataset_A", "$Data/dataset_B",
                   "--output", "$working/audit_B.json") + $options)

foreach ($destination in @($csv, $repeat)) {
    Invoke-Anveshak (@("run.py", "export", "--checkpoint", $b, "--classes", $classes, "--images", $test,
                       "--output", $destination) + $options)
    Invoke-Anveshak @("$Data/validate_predictions.py", $destination, "--tiles", "$test/tiles.csv", "--classes", $classes)
}
if ((Get-FileHash -LiteralPath $csv).Hash -ne (Get-FileHash -LiteralPath $repeat).Hash) {
    throw "Independent inference runs produced different CSVs. Inspect the saved files before submitting."
}
Invoke-Anveshak @("package_round1.py", "--checkpoint", $b, "--audit-a", "$working/audit_A.json",
                  "--audit-b", "$working/audit_B.json", "--predictions", $csv, "--batch", "$Batch")
} finally {
    [void][AnveshakExecutionState]::SetThreadExecutionState(2147483648)
}
