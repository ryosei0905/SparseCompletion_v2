@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "SC_INTEGRATED_GIT="
for /f "delims=" %%G in ('git rev-parse --git-common-dir') do set "SC_INTEGRATED_GIT=%%G"
if not defined SC_INTEGRATED_GIT (
  echo Could not find the repository containing the saved control.
  exit /b 1
)
for %%G in ("%SC_INTEGRATED_GIT%\..") do set "SC_INTEGRATED_WORKSPACE=%%~fG"
set "SC_INTEGRATED_V1=%SC_INTEGRATED_WORKSPACE%\..\SparseCompletion_v1"
if not defined SPARSECOMPLETION_PYTHON (
  if exist "%SC_INTEGRATED_WORKSPACE%\.conda\teacher-training\python.exe" (
    set "SPARSECOMPLETION_PYTHON=%SC_INTEGRATED_WORKSPACE%\.conda\teacher-training\python.exe"
  ) else (
    set "SPARSECOMPLETION_PYTHON=%SC_INTEGRATED_V1%\.conda\teacher-training\python.exe"
  )
)
if not defined SPARSECOMPLETION_CACHE (
  if exist "%SC_INTEGRATED_WORKSPACE%\.cache\huggingface\hub\NUL" (
    set "SPARSECOMPLETION_CACHE=%SC_INTEGRATED_WORKSPACE%\.cache"
  ) else (
    set "SPARSECOMPLETION_CACHE=%SC_INTEGRATED_V1%\.cache"
  )
)
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
if not exist "%SPARSECOMPLETION_PYTHON%" (
  echo Training Python not found: "%SPARSECOMPLETION_PYTHON%"
  echo Set SPARSECOMPLETION_PYTHON to the Python executable in the training environment.
  exit /b 1
)
for %%I in ("%SPARSECOMPLETION_PYTHON%") do (
  set "SPARSECOMPLETION_PYTHON=%%~fI"
  set "PATH=%%~dpI;%%~dpILibrary\bin;%PATH%"
)
for %%I in ("%SPARSECOMPLETION_CACHE%") do set "SPARSECOMPLETION_CACHE=%%~fI"
"%SPARSECOMPLETION_PYTHON%" -u integrated_mobile.py --compare-decoder-stages --workspace "%SC_INTEGRATED_WORKSPACE%" %*
exit /b %ERRORLEVEL%
