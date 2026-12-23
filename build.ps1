[CmdletBinding(PositionalBinding = $false)]
param(
    [switch]$Clean,
    [switch]$Test,
    [switch]$Package,
    [switch]$PythonOnly,
    [switch]$NativeOnly,
    [string]$Python,
    [string]$CMake,
    [string]$Generator,
    [string]$BuildDir,
    [string]$DistDir,
    [string]$InstallPrefix
)

$ErrorActionPreference = 'Stop'
$arguments = @()

if (-not $Python) {
    if ($env:VIRTUAL_ENV -or -not (Get-Command py.exe -ErrorAction SilentlyContinue)) {
        $Python = 'python'
    } else {
        $Python = 'py.exe'
        $arguments += '-3'
    }
}

$arguments += @('-I', '-B', (Join-Path $PSScriptRoot 'scripts/build.py'))
foreach ($key in $PSBoundParameters.Keys) {
    if ($key -in [System.Management.Automation.PSCmdlet]::CommonParameters) { continue }

    $value = $PSBoundParameters[$key]
    if ($key -eq 'Python' -or -not $value) { continue }

    $option = '--' + ($key -creplace '([a-z])([A-Z])', '$1-$2').ToLowerInvariant()
    if ($value -isnot [switch]) { $option += "=$value" }
    $arguments += $option
}

& $Python @arguments
exit $LASTEXITCODE
