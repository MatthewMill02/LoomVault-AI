@echo off
setlocal
cd /d "%~dp0"

echo ===================================================
echo             Starting LoomVault AI Workbench
echo ===================================================
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m agent_project.main --ui
    goto finished
)

python -m uv run python -m agent_project.main --ui
if %errorlevel% equ 0 goto finished

uv run python -m agent_project.main --ui
if %errorlevel% equ 0 goto finished

python -m agent_project.main --ui

:finished
if %errorlevel% neq 0 (
    echo.
    echo Application exited with an error.
    pause
)
endlocal