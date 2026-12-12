@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "SC_ANGLE_V2_GIT="
for /f "delims=" %%G in ('git rev-parse --git-common-dir') do set "SC_ANGLE_V2_GIT=%%G"
if not defined SC_ANGLE_V2_GIT (
  echo Could not find the repository containing the saved control.
  exit /b 1
)
for %%G in ("%SC_ANGLE_V2_GIT%\..") do set "SC_ANGLE_V2_WORKSPACE=%%~fG"
set "SC_ANGLE_V2_V1=%SC_ANGLE_V2_WORKSPACE%\..\SparseCompletion_v1"
if not defined SPARSECOMPLETION_PYTHON (
  if exist "%SC_ANGLE_V2_WORKSPACE%\.conda\teacher-training\python.exe" (
    set "SPARSECOMPLETION_PYTHON=%SC_ANGLE_V2_WORKSPACE%\.conda\teacher-training\python.exe"
  ) else (
    set "SPARSECOMPLETION_PYTHON=%SC_ANGLE_V2_V1%\.conda\teacher-training\python.exe"
  )
)
if not defined SPARSECOMPLETION_CACHE (
  if exist "%SC_ANGLE_V2_WORKSPACE%\.cache\huggingface\hub\NUL" (
    set "SPARSECOMPLETION_CACHE=%SC_ANGLE_V2_WORKSPACE%\.cache"
  ) else (
    set "SPARSECOMPLETION_CACHE=%SC_ANGLE_V2_V1%\.cache"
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
"%SPARSECOMPLETION_PYTHON%" -u angle_head_v2.py native-geometry --workspace "%SC_ANGLE_V2_WORKSPACE%" %*
exit /b %ERRORLEVEL%
