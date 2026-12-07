@echo off
setlocal
set "SURVEY_APP_DIR=%~dp0"
if not defined SURVEY_PORT set "SURVEY_PORT=4173"
set "SURVEY_APP_URL=http://127.0.0.1:%SURVEY_PORT%"

call :probe
if /i "%~1"=="--status" exit /b %errorlevel%
if not errorlevel 1 goto open

set "SURVEY_NODE="
for /f "delims=" %%I in ('where node.exe 2^>nul') do if not defined SURVEY_NODE set "SURVEY_NODE=%%I"
if not defined SURVEY_NODE (
    for /f "usebackq delims=" %%I in (`powershell.exe -NoProfile -Command "$p = @(Get-AppxPackage -Name OpenAI.CodexPrimaryRuntime)[0]; if ($p) { $n = Join-Path $p.InstallLocation 'dependencies\node\bin\node.exe'; if (Test-Path -LiteralPath $n) { $n } }"`) do set "SURVEY_NODE=%%I"
)
if not defined SURVEY_NODE (
    echo Node.js was not found. Install Node.js 22 or later, then run this launcher again.
    pause
    exit /b 1
)

powershell.exe -NoProfile -Command "Start-Process -FilePath $env:SURVEY_NODE -ArgumentList 'server.mjs' -WorkingDirectory $env:SURVEY_APP_DIR -WindowStyle Hidden"
if errorlevel 1 goto failed
for /l %%I in (1,1,12) do (
    call :probe
    if not errorlevel 1 goto open
    timeout /t 1 /nobreak >nul
)
goto failed

:open
start "" "%SURVEY_APP_URL%/"
exit /b %errorlevel%

:failed
echo Could not start the survey app at %SURVEY_APP_URL%.
echo Run node server.mjs in this folder to see the startup error.
pause
exit /b 1

:probe
powershell.exe -NoProfile -Command "try { $d = Invoke-RestMethod -Uri ($env:SURVEY_APP_URL + '/api/database') -TimeoutSec 2; if ($d.version -eq 1 -and $null -ne $d.papers -and $d.source.spreadsheetId) { exit 0 } } catch {}; exit 1"
exit /b %errorlevel%
