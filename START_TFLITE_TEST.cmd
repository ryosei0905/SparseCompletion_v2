@echo off
setlocal
set "CONVERTER=%SPARSECOMPLETION_CONVERTER%"
if not defined CONVERTER set "CONVERTER=%USERPROFILE%\anaconda3\envs\sparsecompletion-v5-convert\python.exe"
if not exist "%CONVERTER%" (
  echo Conversion Python not found: "%CONVERTER%"
  exit /b 1
)
for %%P in ("%CONVERTER%") do set "CONVERTER_DIR=%%~dpP"
set "PATH=%CONVERTER_DIR%;%CONVERTER_DIR%Library\bin;%CONVERTER_DIR%Scripts;%PATH%"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONDONTWRITEBYTECODE=1"
"%CONVERTER%" "%~dp0evaluate_branch_tflite.py" %*
exit /b %ERRORLEVEL%
