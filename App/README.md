# ATXLineFinder (browser app, run from source)

A point-and-click front end for `Bin/find_box.py`. Upload a raw TIF (or pick one from `Data/`),
click **Find box**, and get the confidence rating, the alignment TIF (lines painted red and green), and the
report, with downloads for the composite and debug images.
Everything runs on this Mac: images are never uploaded anywhere.

## Start it
**Mac:** double-click **`run_app.command`** in this folder.
**Windows:** double-click **`run_app.bat`** in this folder.
Your browser opens at http://localhost:8501. You need Python 3.10 or newer
(https://www.python.org/downloads/; on Windows tick **"Add python.exe to PATH"** when installing).

- **First launch** creates a private Python environment in `App/.venv` and installs the
  packages in `requirements.txt` (a few minutes, needs internet). Later launches start in seconds.
- To stop the app, close the window the launcher opened (or press Ctrl+C there).
- Double-clicking again while the app is running just reopens it in the browser.

**Mac notes**
- If macOS says the file can't be opened, right-click it, choose **Open**, then **Open** again
  (only needed once).
- If double-clicking opens it in a text editor, open Terminal and run once
  (with this folder's real location): `chmod +x /path/to/App/run_app.command`

**Windows notes**
- If Windows shows "Windows protected your PC", click **More info**, then **Run anyway** (once).
- Python must be a real install from python.org: the Microsoft Store placeholder that opens
  when you type `python` does not count.

**Without a launcher** (any system), from inside the `App` folder:
```
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # Windows: .venv\Scripts\pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py           # Windows: .venv\Scripts\python -m streamlit run app.py
```
(Use `python3` instead of `python` on a Mac.) After the first time, only the last line is needed.

**Sharing:** send the `App` and `Bin` folders together (the app runs `Bin/find_box.py`), and
leave out `App/.venv`: it only works on the computer that made it. Keep the hidden
`App/.streamlit` folder: it raises the upload limit to 2 GB (the default 200 MB is too small).

## Using it
1. Choose **Upload a TIF** (drag and drop, up to 2 GB) or **Pick a TIF from Data/**.
2. Check the settings in the left sidebar. The defaults match the usual command:
   `--composite --red-width 40 --green-width 20 --debug`, layout `auto`.
   Less common settings (downscale, z-min, box size, filter sigmas, cleaning stages) are under **Advanced**.
3. Click **Find box**. The script's progress shows live; a typical 280 MB TIF takes under a minute.
4. Results: the HIGH / MEDIUM / LOW / FAILED rating with the reasons, previews (the alignment TIF first, then the box outline,
   debug lines, red and green ridge maps), the line table, the full report and the run log.
5. Downloads: the alignment TIF, the report, and one zip with the composite and all debug images
   (or each image on its own).

If detection FAILS, a button re-runs it with "draw unconfirmed" (same as `--draw-unconfirmed`),
which draws the best-fit box rated LOW when there is one.

**Save outputs to the project folders** (on by default) writes into `Results/`,
`composites_and_debug/` and `Reports/` and updates `Reports/batch_summary.csv`, exactly like the
batch script. Turn it off to keep the outputs in a temporary folder and only download them
(the last 3 runs are kept; older ones are deleted automatically).

Separated red/green layers are used automatically from `Data/Individual_Color_Channels/` when
the sample ID matches, or can be uploaded alongside the TIF under
"Optional: separated red/green layers".

## AtlasBrowserAssistant (optional)
After a run that placed a box, **AtlasBrowserAssistant** makes a complete `spatial` folder that
AtlasXBrowser can open, so only the spots need checking there.
Row 0, column 0 is always the corner where the two green lines meet, at the top left. If your
image was entered upside down or sideways, it is turned for this step only; the line finder
results keep the orientation you entered.
1. Pick the **barcode list** for the chip. Lists are the `.txt` files in `Bin/barcode_files/`
   (one barcode per line, a square number of them); add a file there to add a list.
2. Adjust the **tissue cutoff** if the red shading does not match the tissue.

The folder is saved to `AtlasBrowserInputs/<name>/spatial/` when saving to the project folders is
on (about 0.3 GB, mostly the full-size images in `figure/`), and can be downloaded as a zip.
For the cloud version, upload the whole `spatial` folder into the sample's folder and choose
**Update**. It must include `figure/`: that is the image the cloud version shows, and without it
the page is blank with only a corner of the grid. In the desktop version use **File > Open Spatial
Folder**. The image is cropped to a square around the box, and all coordinates are
pixels of that crop, as in AtlasXBrowser. If you change a saved folder in AtlasXBrowser, this app
leaves it alone unless you press **Replace it and lose those changes**.
The layout, on/off rule and file formats are in `Bin/tissue_positions.py`.

## How it fits together
`app.py` imports `Bin/find_box.py` and calls its `process_image()`, the same function the batch
run uses, so results are identical to the command line. Settings come from
`find_box.py` itself (its `build_parser()` if it has one, otherwise the options in `main()`),
so a default changed in the script is picked up by the app.
Edits to `Bin/find_box.py` take effect on the next click, with no restart: the app reloads the
script whenever the file changes, and shows when it was last changed under the title.
The command line works exactly as before.
