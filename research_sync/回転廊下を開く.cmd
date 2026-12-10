@echo off
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m research_sync.visual_preview_server --port 0 --open-roll
) else (
  python -m research_sync.visual_preview_server --port 0 --open-roll
)
