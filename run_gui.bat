@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m agent_project.main --ui
    exit /b 0
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m agent_project.main --ui
    goto finished
)

python -m uv run --no-sync python -m agent_project.main --ui
if %errorlevel% equ 0 goto finished

uv run --no-sync python -m agent_project.main --ui
if %errorlevel% equ 0 goto finished

python -m agent_project.main --ui

:finished
if %errorlevel% neq 0 (
    echo.
    echo Application exited with an error.
    pause
)
endlocal
