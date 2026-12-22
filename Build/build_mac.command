#!/bin/bash
# Builds ATXLineFinder.app on this Mac. Double-click to run (takes about 5-10 minutes the first time).
# It always packages the current App/ and Bin/ files from this folder (app, scripts, banner, tab
# icon, barcode lists), so run it again after changing any of them to make a new .app.
# Needs Python 3.10 or newer and internet (for the packages, first time only).
set -e
cd "$(dirname "$0")"
BUILD="$(pwd)"
ROOT="$(cd .. && pwd)"
OUT="$ROOT/Mac"

fail() { echo; echo "BUILD FAILED: $1"; read -n 1 -s -r -p "Press any key to close."; exit 1; }

# Python 3.10+; 3.12.0 is skipped: a bug in that first 3.12 release breaks SciPy inside built apps
# (NameError: name 'obj' is not defined). Any later 3.12.x is fine.
OKPY='import sys; v = sys.version_info[:3]; sys.exit(v < (3, 10) or v == (3, 12, 0))'
PY=""
# Preferred order: 3.13 first (every package has ready-made versions for it); the newest
# Pythons come last because the image libraries can lag months behind a new release.
for c in python3.13 /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
         python3.12 python3.11 python3.14 python3.10 \
         /Library/Frameworks/Python.framework/Versions/3.1[0-4]/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c "$OKPY" 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  if command -v python3.12 >/dev/null 2>&1 && python3.12 -c 'import sys; sys.exit(sys.version_info[:3] != (3, 12, 0))'; then
    fail "Only Python 3.12.0 was found, and a bug in that version breaks the built app.
Install a newer Python (3.13 or later is best) from https://www.python.org/downloads/macos/
then double-click this file again."
  fi
  fail "Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/macos/"
fi
echo "Using $PY ($("$PY" --version)), $(uname -m) Mac"

# Start a fresh build environment if it was made with a different Python
if [ -x .buildenv/bin/python ] && [ "$(.buildenv/bin/python --version 2>&1)" != "$("$PY" --version 2>&1)" ]; then
  echo "Python changed: making a fresh build environment ..."
  rm -rf .buildenv
fi
if [ ! -x .buildenv/bin/python ]; then
  echo "Creating the build environment (one time) ..."
  "$PY" -m venv .buildenv || fail "could not create the build environment"
fi
echo "Installing packages (the first time takes a few minutes) ..."
.buildenv/bin/python -m pip install --upgrade pip -q || fail "pip upgrade failed"
BIN="--only-binary=scikit-image,scipy,numpy,opencv-python-headless,imagecodecs"
grep -v -i '^scikit-image' "$ROOT/App/requirements.txt" > .req_no_skimage.txt
.buildenv/bin/python -m pip install -q $BIN -r .req_no_skimage.txt pyinstaller pywebview pillow \
  || fail "package install failed (see above)."
# scikit-image: the stable release if there is a ready-made one for this Python; otherwise
# (very new Pythons, e.g. 3.15 in late 2026) its pre-release, which ships ready-made versions sooner.
if ! .buildenv/bin/python -m pip install -q $BIN "scikit-image" 2>/dev/null; then
  echo "No stable scikit-image yet for $("$PY" --version 2>&1): using its pre-release instead."
  .buildenv/bin/python -m pip install -q --pre $BIN "scikit-image" || fail "scikit-image could not be installed.
Install Python 3.13 from https://www.python.org/downloads/macos/ and double-click this file again."
fi
rm -f .req_no_skimage.txt
echo "Using scikit-image $(.buildenv/bin/python -c 'import skimage; print(skimage.__version__)')"

echo "Collecting the current app and script ..."
rm -rf stage && mkdir -p stage/App stage/Bin/barcode_files
cp "$ROOT/App/app.py" "$ROOT/App/banner.png" "$ROOT/App/icon.png" stage/App/ || fail "a file is missing from App"
cp "$ROOT/Bin/find_box.py" "$ROOT/Bin/tissue_positions.py" stage/Bin/ || fail "a file is missing from Bin"
cp "$ROOT"/Bin/barcode_files/*.txt stage/Bin/barcode_files/ || fail "no barcode lists in Bin/barcode_files"
cp desktop_main.py atxlinefinder.spec icon.png icon.ico stage/

echo "Building ATXLineFinder.app (several minutes; it prints little while it works,"
echo "and a few WARNING lines, e.g. about 'android' or 'user32', are normal) ..."
cd stage
../.buildenv/bin/python -m PyInstaller --noconfirm --log-level WARN atxlinefinder.spec || fail "PyInstaller failed (see above)"
[ -d dist/ATXLineFinder.app ] || fail "the .app was not created"

echo "Checking the app can load the detection code ..."
CHECK=$(dist/ATXLineFinder.app/Contents/MacOS/ATXLineFinder --selftest /nonexistent.tif 2>&1 || true)
echo "$CHECK" | grep -q "SELFTEST.*barcode lists: [1-9]" || { echo "$CHECK" | tail -20; fail "the built app could not load the detection code"; }

mkdir -p "$OUT"
rm -rf "$OUT/ATXLineFinder.app"
mv dist/ATXLineFinder.app "$OUT/"
cd "$BUILD" && rm -rf stage

echo
echo "Done: $OUT/ATXLineFinder.app"
echo "Built for $(uname -m) Macs (Apple-chip Macs can also run an Intel build, through Rosetta)."
open "$OUT"
read -n 1 -s -r -p "Press any key to close."
