# Build the Windows installer for Heihachi Studio on this machine.
#
#   .\packaging\build-windows.ps1 [-Version 0.1.0] [-Okgg <path to okgg.exe>] [-NoBuild] [-SkipWeb]
#
# Builds the web app, then the kernel as the windowless app (--features gui),
# stages it as "Heihachi Studio.exe" (plus okgg.exe when found) and runs Inno
# Setup. Writes dist\HeihachiStudio-<version>-windows-setup.exe.
# Needs Node, Rust and Inno Setup 6 (winget install JRSoftware.InnoSetup).
# -SkipWeb uses a web\dist built elsewhere (CI builds it once, on Linux).
# ASCII-only (PowerShell 5.1 parses this file).

param([string]$Version = "", [string]$Okgg = "", [switch]$NoBuild, [switch]$SkipWeb)

$ErrorActionPreference = "Stop"
$ROOT = Split-Path -Parent $PSScriptRoot          # micro-kernel
if (-not $Version) {
    $Version = (Select-String -Path (Join-Path $ROOT "daemon\Cargo.toml") -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
}

if (-not $NoBuild) {
    # npm and cargo report progress on stderr; judge them by exit code alone
    $ErrorActionPreference = "Continue"
    if ($SkipWeb) {
        if (-not (Test-Path (Join-Path $ROOT "web\dist\index.html"))) { throw "-SkipWeb: web\dist is not built" }
    } else {
        Push-Location (Join-Path $ROOT "web")
        try {
            if (-not (Test-Path "node_modules")) { npm ci; if ($LASTEXITCODE -ne 0) { throw "npm ci failed" } }
            npx vite build
            if ($LASTEXITCODE -ne 0) { throw "web build failed" }
        } finally { Pop-Location }
    }
    Push-Location (Join-Path $ROOT "daemon")
    try {
        # same target folder as the console build: only the studio crate itself
        # is recompiled, which matters on a full disk
        cargo build --release --features gui
        if ($LASTEXITCODE -ne 0) { throw "kernel build failed" }
    } finally { Pop-Location }
    $ErrorActionPreference = "Stop"
}

$stage = Join-Path $ROOT "dist\stage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $ROOT "daemon\target\release\heihachi.exe") (Join-Path $stage "Heihachi Studio.exe")

if (-not $Okgg) {
    $c = Get-Command okgg -ErrorAction SilentlyContinue
    if ($c) { $Okgg = $c.Source }
}
if ($Okgg -and (Test-Path $Okgg)) {
    Copy-Item $Okgg (Join-Path $stage "okgg.exe")
    Write-Host "bundling okgg from $Okgg"
} else {
    Write-Host "okgg not found: the installer leaves it out (tags then work without witnessed values)"
}

$iscc = @(
    (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
    (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe"),
    (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 not found; install it with: winget install JRSoftware.InnoSetup" }

$iss = Join-Path $ROOT "packaging\windows\heihachi-studio.iss"
& $iscc "/DAppVersion=$Version" "/DStage=$stage" "/DOutDir=$(Join-Path $ROOT 'dist')" $iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Write-Host ""
Write-Host "built $(Join-Path $ROOT "dist\HeihachiStudio-$Version-windows-setup.exe")"
