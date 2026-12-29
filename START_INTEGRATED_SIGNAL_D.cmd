@echo off
setlocal
cd /d "%~dp0" || exit /b 1
for /f "delims=" %%G in ('git rev-parse --git-common-dir') do set "SC_GIT=%%G"
if not defined SC_GIT exit /b 1
for %%G in ("%SC_GIT%\..") do set "SC_WORKSPACE=%%~fG"
if not defined SPARSECOMPLETION_PYTHON (
  if exist "%SC_WORKSPACE%\.conda\teacher-training\python.exe" (
    set "SPARSECOMPLETION_PYTHON=%SC_WORKSPACE%\.conda\teacher-training\python.exe"
  ) else (
    set "SPARSECOMPLETION_PYTHON=%SC_WORKSPACE%\..\SparseCompletion_v1\.conda\teacher-training\python.exe"
  )
)
if not exist "%SPARSECOMPLETION_PYTHON%" (
  echo Set SPARSECOMPLETION_PYTHON to the training environment python.exe
  exit /b 1
)
for %%I in ("%SPARSECOMPLETION_PYTHON%") do set "PATH=%%~dpI;%%~dpILibrary\bin;%PATH%"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
"%SPARSECOMPLETION_PYTHON%" -u integrated_signal_trial.py --workspace "%SC_WORKSPACE%" %*
exit /b %ERRORLEVEL%
