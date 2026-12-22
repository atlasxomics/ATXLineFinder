@echo off
REM Double-click to start the BSA line box finder in your web browser (Windows).
REM First launch sets up a private Python environment in App\.venv (a few minutes, needs internet).
setlocal
cd /d "%~dp0"
set "URL=http://localhost:8501"

REM Already running? Just open it.
curl -s -o NUL "%URL%" >NUL 2>&1
if not errorlevel 1 (
  echo The app is already running: opening %URL%
  start "" "%URL%"
  exit /b 0
)

if exist ".venv\Scripts\python.exe" goto install

REM Find Python 3.10 or newer: the "py" launcher first, then "python"
set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >NUL 2>&1
if not errorlevel 1 set "PY=py -3"
if not defined PY (
  python -c "import sys; sys.exit(sys.version_info < (3, 10))" >NUL 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo Python 3.10 or newer was not found.
  echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH",
  echo then double-click this file again.
  pause
  exit /b 1
)
echo First launch: setting up the app's Python environment with %PY% ...
%PY% -m venv .venv
if errorlevel 1 (
  echo Could not create the environment.
  pause
  exit /b 1
)
if exist ".venv\.installed" del ".venv\.installed"

:install
REM (Re)install packages when requirements.txt is new or has changed
if not exist ".venv\.installed" goto doinstall
fc /b requirements.txt ".venv\.installed" >NUL 2>&1
if not errorlevel 1 goto run
:doinstall
echo Installing packages (one time) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt -q
if errorlevel 1 (
  echo Package install failed - see the messages above.
  pause
  exit /b 1
)
copy /y requirements.txt ".venv\.installed" >NUL

:run
echo Starting the app at %URL%  (close this window, or press Ctrl+C, to stop it)
start "" /min cmd /c "timeout /t 4 /nobreak >NUL & start %URL%"
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 pause
