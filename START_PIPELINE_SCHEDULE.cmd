@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "SC_PIPELINE_GIT="
for /f "delims=" %%G in ('git rev-parse --git-common-dir') do set "SC_PIPELINE_GIT=%%G"
if not defined SC_PIPELINE_GIT (
  echo Could not find the repository containing the saved control.
  exit /b 1
)
for %%G in ("%SC_PIPELINE_GIT%\..") do set "SC_PIPELINE_WORKSPACE=%%~fG"
set "SC_PIPELINE_V1=%SC_PIPELINE_WORKSPACE%\..\SparseCompletion_v1"
if not defined SPARSECOMPLETION_PYTHON (
  if exist "%SC_PIPELINE_WORKSPACE%\.conda\teacher-training\python.exe" (
    set "SPARSECOMPLETION_PYTHON=%SC_PIPELINE_WORKSPACE%\.conda\teacher-training\python.exe"
  ) else (
    set "SPARSECOMPLETION_PYTHON=%SC_PIPELINE_V1%\.conda\teacher-training\python.exe"
  )
)
if not defined SPARSECOMPLETION_CACHE (
  if exist "%SC_PIPELINE_WORKSPACE%\.cache\huggingface\hub\NUL" (
    set "SPARSECOMPLETION_CACHE=%SC_PIPELINE_WORKSPACE%\.cache"
  ) else (
    set "SPARSECOMPLETION_CACHE=%SC_PIPELINE_V1%\.cache"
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
"%SPARSECOMPLETION_PYTHON%" -u pipeline_schedule.py --workspace "%SC_PIPELINE_WORKSPACE%" %*
exit /b %ERRORLEVEL%
