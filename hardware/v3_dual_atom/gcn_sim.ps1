param(
    [string]$VivadoBin = 'C:\Xilinx\Vivado\2022.2\bin',
    [string]$OutputDir = (Join-Path $PSScriptRoot 'gcn_generated/verified_sim'),
    [switch]$Arena,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'software'
$rtl = Join-Path $PSScriptRoot 'rtl'
$sim = Join-Path $PSScriptRoot 'sim'
$oldPythonPath = $env:PYTHONPATH
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
Push-Location $OutputDir
try {
    $env:PYTHONPATH = $root
    $fixtureArgs = @()
    $defines = @()
    if ($Arena) { $fixtureArgs += '--arena'; $defines += @('-d', 'GCN_ARENA') }
    & $Python -B (Join-Path $sim 'gcn_fixture.py') . @fixtureArgs
    if ($LASTEXITCODE -ne 0) { throw 'Fixture generation failed.' }
    $lut = for ($degree = 1; $degree -le 1024; $degree++) {
        '{0:x5}' -f [int][math]::Floor(65536 / [math]::Sqrt($degree) + 0.5)
    }
    Set-Content -Path 'inverse_sqrt.mem' -Value $lut -Encoding ascii
    $sources = @((Join-Path $rtl 'gcn_config.sv'))
    $sources += @(Get-ChildItem -LiteralPath $rtl -Filter '*.sv' |
        Where-Object Name -ne 'gcn_config.sv' | Select-Object -ExpandProperty FullName)
    $sources += @((Join-Path $sim 'tb_fixed_mac.sv'), (Join-Path $sim 'tb_gcn.sv'))
    & (Join-Path $VivadoBin 'xvlog.bat') -sv @defines @sources
    if ($LASTEXITCODE -ne 0) { throw 'RTL compilation failed.' }
    foreach ($testbench in @('tb_fixed_mac', 'tb_gcn', 'tb_gcn_live_baud')) {
        & (Join-Path $VivadoBin 'xelab.bat') $testbench -s $testbench
        if ($LASTEXITCODE -ne 0) { throw "Elaboration failed for $testbench." }
        & (Join-Path $VivadoBin 'xsim.bat') $testbench -runall -log "$testbench.log"
        if ($LASTEXITCODE -ne 0 -or !(Select-String -LiteralPath "$testbench.log" -Pattern '^PASS' -Quiet) -or
            (Select-String -LiteralPath "$testbench.log" -Pattern 'Fatal:' -Quiet)) {
            throw "Simulation failed for $testbench."
        }
    }
} finally {
    $env:PYTHONPATH = $oldPythonPath
    Pop-Location
}
