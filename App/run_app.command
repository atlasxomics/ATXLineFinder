#!/bin/bash
# Double-click to start the BSA line box finder in your web browser.
# First launch sets up a private Python environment in App/.venv (a few minutes, needs internet).
cd "$(dirname "$0")" || exit 1
URL="http://localhost:8501"

# Already running? Just open it.
if curl -s -o /dev/null "$URL"; then
  echo "The app is already running: opening $URL"
  open "$URL"; exit 0
fi

if [ ! -x .venv/bin/python ]; then
  PY=""
  for c in python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
      PY="$c"; break
    fi
  done
  if [ -z "$PY" ]; then
    echo "Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ and try again."
    read -n 1 -s -r -p "Press any key to close."; exit 1
  fi
  echo "First launch: setting up the app's Python environment with $PY ($("$PY" --version)) ..."
  "$PY" -m venv .venv || { read -n 1 -s -r -p "Could not create the environment. Press any key."; exit 1; }
  rm -f .venv/.installed
fi

# (Re)install packages when requirements.txt is new or has changed
if [ ! -f .venv/.installed ] || ! cmp -s requirements.txt .venv/.installed; then
  echo "Installing packages (one time) ..."
  .venv/bin/python -m pip install --upgrade pip -q && \
  .venv/bin/python -m pip install -r requirements.txt -q || {
    echo "Package install failed (see above)."; read -n 1 -s -r -p "Press any key to close."; exit 1; }
  cp requirements.txt .venv/.installed
fi

echo "Starting the app at $URL  (close this window, or press Ctrl+C, to stop it)"
( sleep 3; open "$URL" ) &
exec .venv/bin/python -m streamlit run app.py
