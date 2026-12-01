@echo off
setlocal
cd /d "%~dp0"
if not defined SPARSECOMPLETION_PYTHON set "SPARSECOMPLETION_PYTHON=%~dp0..\SparseCompletion\.conda\teacher-training\python.exe"
if not defined SPARSECOMPLETION_CACHE set "SPARSECOMPLETION_CACHE=%~dp0..\SparseCompletion\.cache"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
if not exist "%SPARSECOMPLETION_PYTHON%" (
  echo Training Python does not exist. Set SPARSECOMPLETION_PYTHON to its full path.
  exit /b 1
)
"%SPARSECOMPLETION_PYTHON%" -u final_baseline.py %*
exit /b %ERRORLEVEL%
