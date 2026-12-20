@echo off
setlocal
cd /d "%~dp0"
where.exe node.exe >nul 2>&1
if errorlevel 1 (
    echo Node.js is required for the desktop launcher.
    echo For a browser-only game serve the viewer folder over HTTP.
    pause
    exit /b 1
)
if not exist "viewer\kf_infinity.wasm" (
    node tools\infinity-build.mjs
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
echo Preparing Infinity. Close this window to stop the local server.
node tools\infinity-build.mjs --native-only
if errorlevel 1 (
    echo Native build unavailable. Starting the standalone browser version.
    node tools\infinity-host.mjs serve --web --live --g2 --open
) else (
    node tools\infinity-host.mjs serve --live --g2 --open
)
if errorlevel 1 pause
