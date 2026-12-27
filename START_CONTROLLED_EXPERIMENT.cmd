@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not defined SPARSECOMPLETION_PYTHON (
  if exist "%~dp0.conda\teacher-training\python.exe" (
    set "SPARSECOMPLETION_PYTHON=%~dp0.conda\teacher-training\python.exe"
  ) else (
    set "SPARSECOMPLETION_PYTHON=%USERPROFILE%\src\py\my\SparseCompletion_v1\.conda\teacher-training\python.exe"
  )
)
if not defined SPARSECOMPLETION_CACHE set "SPARSECOMPLETION_CACHE=%USERPROFILE%\src\py\my\SparseCompletion_v1\.cache"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
if not exist "%SPARSECOMPLETION_PYTHON%" (
  echo Training Python not found: "%SPARSECOMPLETION_PYTHON%"
  exit /b 1
)
for %%I in ("%SPARSECOMPLETION_PYTHON%") do (
  set "SPARSECOMPLETION_PYTHON=%%~fI"
  set "PATH=%%~dpI;%%~dpILibrary\bin;%PATH%"
)
"%SPARSECOMPLETION_PYTHON%" -u controlled_experiment.py %*
exit /b %ERRORLEVEL%
