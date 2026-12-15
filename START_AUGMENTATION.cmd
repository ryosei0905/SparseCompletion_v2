@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "SC_AUGMENTATION_GIT="
for /f "delims=" %%G in ('git rev-parse --git-common-dir') do set "SC_AUGMENTATION_GIT=%%G"
if not defined SC_AUGMENTATION_GIT exit /b 1
for %%G in ("%SC_AUGMENTATION_GIT%\..") do set "SPARSECOMPLETION_WORKSPACE=%%~fG"
set "legacy_root=%SPARSECOMPLETION_WORKSPACE%\..\SparseCompletion_v1"
if not defined SPARSECOMPLETION_PYTHON (
  if exist "%SPARSECOMPLETION_WORKSPACE%\.conda\teacher-training\python.exe" (
    set "SPARSECOMPLETION_PYTHON=%SPARSECOMPLETION_WORKSPACE%\.conda\teacher-training\python.exe"
  ) else (
    set "SPARSECOMPLETION_PYTHON=%legacy_root%\.conda\teacher-training\python.exe"
  )
)
if not defined SPARSECOMPLETION_CACHE (
  if exist "%SPARSECOMPLETION_WORKSPACE%\.cache\huggingface\hub\NUL" (
    set "SPARSECOMPLETION_CACHE=%SPARSECOMPLETION_WORKSPACE%\.cache"
  ) else (
    set "SPARSECOMPLETION_CACHE=%legacy_root%\.cache"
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
"%SPARSECOMPLETION_PYTHON%" -u augmentation_v2.py %*
exit /b %ERRORLEVEL%
