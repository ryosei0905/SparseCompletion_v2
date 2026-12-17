@echo off
setlocal
set "CONVERTER=%SPARSECOMPLETION_CONVERTER%"
if not defined CONVERTER set "CONVERTER=%USERPROFILE%\anaconda3\envs\sparsecompletion-v5-convert\python.exe"
if not exist "%CONVERTER%" (
  echo Set SPARSECOMPLETION_CONVERTER to the full path of the conversion Python.
  exit /b 1
)
for %%P in ("%CONVERTER%") do set "CONVERTER_DIR=%%~dpP"
set "PATH=%CONVERTER_DIR%;%CONVERTER_DIR%Library\bin;%CONVERTER_DIR%Scripts;%PATH%"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "TF_CPP_MIN_LOG_LEVEL=2"
set "CUDA_VISIBLE_DEVICES=-1"
"%CONVERTER%" -u "%~dp0tflite_quantization.py" %*
exit /b %ERRORLEVEL%
