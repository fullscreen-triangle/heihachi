# Build Heihachi Studio and install it as one clickable program.
#
#   .\install-studio.ps1            build the web app and the kernel, install, make shortcuts
#   .\install-studio.ps1 -NoBuild   install the binary already built
#
# Installs to %LOCALAPPDATA%\Programs\Heihachi Studio\Heihachi Studio.exe and puts a
# "Heihachi Studio" shortcut on the Desktop and in the Start menu. Double-clicking it
# starts the kernel, opens the studio in the browser already paired, and, on first run,
# creates a project from the Sprech Funk stems in this checkout.
#
# Projects live in Documents\Heihachi Studio. Assistant keys (OPENAI_API_KEY,
# DEEPSEEK_API_KEY) are read from, in order: the environment, keys.env in that folder,
# keys.env beside the exe, %USERPROFILE%\.heihachi\keys.env, and this checkout's
# web\.env.local. The keys never reach the browser.
#
# ASCII-only (PowerShell 5.1 parses this file).

param([switch]$NoBuild)

$ErrorActionPreference = "Stop"
$ROOT = $PSScriptRoot

if (-not $NoBuild) {
    # npm and cargo report progress on stderr. Windows PowerShell 5.1 turns that into
    # terminating errors under "Stop" when output is redirected, so the builds run
    # under "Continue" and are judged by their exit codes alone.
    $ErrorActionPreference = "Continue"
    Push-Location (Join-Path $ROOT "web")
    try {
        if (-not (Test-Path "node_modules")) { npm install; if ($LASTEXITCODE -ne 0) { throw "npm install failed" } }
        npx vite build
        if ($LASTEXITCODE -ne 0) { throw "web build failed" }
    } finally { Pop-Location }

    # The web app is embedded in the binary, so it is built first.
    Push-Location (Join-Path $ROOT "daemon")
    try {
        cargo build --release
        if ($LASTEXITCODE -ne 0) { throw "kernel build failed" }
    } finally { Pop-Location }
    $ErrorActionPreference = "Stop"
}

$built = Join-Path $ROOT "daemon\target\release\heihachi.exe"
if (-not (Test-Path $built)) { throw "no binary at $built; run without -NoBuild" }

$dest = Join-Path $env:LOCALAPPDATA "Programs\Heihachi Studio"
New-Item -ItemType Directory -Force $dest | Out-Null
$exe = Join-Path $dest "Heihachi Studio.exe"

# A running studio holds its exe open; ask it to close first.
Get-Process "Heihachi Studio" -ErrorAction SilentlyContinue | ForEach-Object {
    Write-Host "closing the running studio (pid $($_.Id))"
    $_ | Stop-Process -Force
    Start-Sleep -Milliseconds 500
}
Copy-Item $built $exe -Force
Write-Host "installed $exe"

$shell = New-Object -ComObject WScript.Shell
$targets = @(
    (Join-Path ([Environment]::GetFolderPath("Desktop")) "Heihachi Studio.lnk"),
    (Join-Path ([Environment]::GetFolderPath("Programs")) "Heihachi Studio.lnk")
)
foreach ($lnk in $targets) {
    $s = $shell.CreateShortcut($lnk)
    $s.TargetPath = $exe
    $s.WorkingDirectory = $dest
    $s.Description = "Heihachi Studio: DAW, kernel and IDE"
    $s.IconLocation = "$exe,0"   # the icon embedded in the exe (daemon/heihachi.rc)
    $s.Save()
    Write-Host "shortcut  $lnk"
}
Write-Host ""
Write-Host "Double-click 'Heihachi Studio' on the Desktop to start."
