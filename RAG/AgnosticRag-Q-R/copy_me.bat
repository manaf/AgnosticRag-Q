@echo off

REM Source folder
set SRC=D:\LLM\LLM_Tests\LLMs_Tests\RAG\AgnosticRag-Q-R

REM Base destination
set DEST_BASE=D:\LLM\LLM_Tests\LLMs_Tests\.temp

REM Get timestamp (YYYYMMDD_HHMMSS)
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy_MM_dd__HH_mm_ss"') do set TS=%%i

REM Final destination folder
set DEST=%DEST_BASE%\temp_%TS%\AgnosticRag-Q-R

REM Copy excluding unwanted folders
robocopy "%SRC%" "%DEST%" /E /XD "__pycache__" ".venv" "node_modules" ".angular" "dist" "build" "out" "target" ".git" ".idea"

echo.
echo Copy completed to:
echo %DEST%
pause
