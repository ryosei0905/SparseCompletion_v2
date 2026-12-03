@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "legacy_root=%~dp0..\SparseCompletion_v1"
if not exist "%legacy_root%\NUL" set "legacy_root=%~dp0..\SparseCompletion"
if not defined SPARSECOMPLETION_PYTHON (
  if exist "%~dp0.conda\teacher-training\python.exe" (
    set "SPARSECOMPLETION_PYTHON=%~dp0.conda\teacher-training\python.exe"
  ) else (
    set "SPARSECOMPLETION_PYTHON=%legacy_root%\.conda\teacher-training\python.exe"
  )
)
if not defined SPARSECOMPLETION_CACHE (
  if exist "%~dp0.cache\huggingface\hub\NUL" (
    set "SPARSECOMPLETION_CACHE=%~dp0.cache"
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
if "%~1"=="" (
  "%SPARSECOMPLETION_PYTHON%" -u augmentation_v1.py --help
) else (
  "%SPARSECOMPLETION_PYTHON%" -u augmentation_v1.py %*
)
exit /b %ERRORLEVEL%
