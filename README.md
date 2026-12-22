# ATXLineFinder

Finds the box formed by the four fiducial lines in a raw microscope TIF, paints the lines red and
green in a copy of the image (the alignment TIF), and writes a confidence report. The optional
**AtlasBrowserAssistant** step then makes a `spatial` folder for AtlasXBrowser, with the barcode grid
placed and each spot marked on or off tissue. Everything runs on your own computer.

## Download and run (no Python needed)

**Windows:** download `ATXLineFinder-Windows.zip`, unzip it, open the `ATXLineFinder` folder and
double-click **`ATXLineFinder.exe`**.
- The first time, Windows may say "Windows protected your PC": click **More info**, then **Run anyway**.
- A black window opens and the app opens in your web browser. Keep the black window open while
  you work; close it to quit.
- To pin it: right-click `ATXLineFinder.exe` → **Pin to taskbar** (or Show more options → Pin to taskbar).
- Keep `ATXLineFinder.exe` together with its `_internal` folder; it doesn't work on its own.

**Mac:** download `ATXLineFinder.app` (zipped), unzip it and drag it into **Applications**.
- The first time, macOS blocks apps from unidentified developers: double-click the app, click
  **Done**, then go to **System Settings → Privacy & Security**, scroll down and click
  **Open Anyway** next to ATXLineFinder.
- A small window opens and the app opens in your web browser. Closing the small window quits it.
- To keep it in the Dock: while it's running, right-click its Dock icon → Options → **Keep in Dock**.

Your results, and a `Data` folder for TIFs you want to pick from inside the app, are in
**Documents/ATXLineFinder** (Results, Reports, composites_and_debug, AtlasBrowserInputs, Data).

## What's in this folder
| Folder | What it is |
|---|---|
| `Windows/` | The Windows app (`ATXLineFinder/ATXLineFinder.exe`) and the same thing as one zip to upload. |
| `Mac/` | `ATXLineFinder.app`, once it has been built on a Mac with `Build/build_mac.command`. |
| `Build/` | How the apps are made. On a Mac, double-click `build_mac.command` to (re)build the .app from the current `App/` and `Bin/` files. |
| `App/`, `Bin/` | The app, the detection script, the AtlasBrowserAssistant script and the barcode lists, to run from source with Python (see `App/README.md`). |
| `Data/`, `Results/`, `Reports/`, `composites_and_debug/`, `AtlasBrowserInputs/` | Used when running from source. |

## Updating the script
The apps contain copies of the `App/` and `Bin/` files. After changing one, update the apps:
- **Mac:** double-click `Build/build_mac.command` to build a new `.app`.
- **Windows:** copy the changed files over the ones in `Windows/ATXLineFinder/_internal/App` and
  `_internal/Bin`, then zip the `ATXLineFinder` folder again. `ATXLineFinder.exe` itself only needs a
  rebuild if the code starts using a Python package the app doesn't have yet.
