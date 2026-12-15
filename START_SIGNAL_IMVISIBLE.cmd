@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "workspace_git="
for /f "delims=" %%G in ('git rev-parse --git-common-dir') do set "workspace_git=%%G"
if not defined workspace_git (
  echo Could not find the repository holding the matched main-only control.
  exit /b 1
)
for %%G in ("%workspace_git%\..") do set "workspace=%%~fG"
set "legacy_root=%workspace%\..\SparseCompletion_v1"
if not defined SPARSECOMPLETION_PYTHON (
  if exist "%workspace%\.conda\teacher-training\python.exe" (
    set "SPARSECOMPLETION_PYTHON=%workspace%\.conda\teacher-training\python.exe"
  ) else (
    set "SPARSECOMPLETION_PYTHON=%legacy_root%\.conda\teacher-training\python.exe"
  )
)
if not defined SPARSECOMPLETION_CACHE (
  if exist "%workspace%\.cache\huggingface\hub\NUL" (
    set "SPARSECOMPLETION_CACHE=%workspace%\.cache"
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
"%SPARSECOMPLETION_PYTHON%" -u signal_imvisible_mixing.py --workspace "%workspace%" %*
exit /b %ERRORLEVEL%
