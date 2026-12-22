"""
ATXLineFinder - browser interface for Bin/find_box.py

Run with the launcher (run_app.command) or:
    cd App && python -m streamlit run app.py

Everything runs on this computer: the TIF is never sent anywhere.
The detection itself is done by Bin/find_box.py (process_image); this file only
handles input, settings, showing the results and the downloads.
"""
import argparse
import contextlib
import importlib
import os
import io
import re
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
# The packaged desktop app (desktop_main.py) sets these: the project folder is then
# Documents/ATXLineFinder and the script is the copy inside the app.
PROJECT = Path(os.environ.get("BSALINE_PROJECT") or APP_DIR.parent)
BIN_DIR = Path(os.environ.get("BSALINE_BIN") or PROJECT / "Bin")
PACKAGED = bool(os.environ.get("BSALINE_PROJECT"))
sys.path.insert(0, str(BIN_DIR))
import find_box as fb  # noqa: E402

# Pick up edits to Bin/find_box.py without restarting the app: reload it whenever the file changes.
_mtime = Path(fb.__file__).stat().st_mtime
if getattr(fb, "_app_mtime", None) not in (None, _mtime):
    fb = importlib.reload(fb)
fb._app_mtime = _mtime

import tissue_positions as tp  # noqa: E402

_tp_mtime = Path(tp.__file__).stat().st_mtime
if getattr(tp, "_app_mtime", None) not in (None, _tp_mtime):
    tp = importlib.reload(tp)
tp._app_mtime = _tp_mtime


def get_parser():
    """find_box.py's own command-line options and defaults. Uses build_parser() when the script
    has it; otherwise borrows the parser that main() builds (stopping before anything runs)."""
    if hasattr(fb, "build_parser"):
        return fb.build_parser()

    class _Parser(Exception):
        pass

    def grab(self, *a, **k):
        raise _Parser(self)

    original = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = grab
    try:
        fb.main()
    except _Parser as p:
        return p.args[0]
    finally:
        argparse.ArgumentParser.parse_args = original
    raise RuntimeError("Could not read the settings from find_box.py")

DATA_DIR = PROJECT / "Data"
CHANNELS_DIR = DATA_DIR / "Individual_Color_Channels"
JOBS_ROOT = Path(tempfile.gettempdir()) / "bsaline_app_jobs"
KEEP_JOBS = 3  # temporary job folders kept on disk (older ones are deleted)

RATING_STYLE = {
    "HIGH": ("#1e7d34", "All four lines detected directly with strong signal."),
    "MEDIUM": ("#b26a00", "Usable, but check the debug overlay."),
    "LOW": ("#b3261e", "Check every line by eye before using this result."),
    "FAILED": ("#555555", "No usable box was found; no alignment TIF was written."),
}

ICON = APP_DIR / "icon.png"
st.set_page_config(page_title="ATXLineFinder", page_icon=str(ICON) if ICON.is_file() else None, layout="wide")


# ---------------------------------------------------------------- helpers
def project_dirs():
    comp = next((PROJECT / n for n in ("composites_and_debug", "composites_and_debugs")
                 if (PROJECT / n).is_dir()), PROJECT / "composites_and_debug")
    return PROJECT / "Results", comp, PROJECT / "Reports"


def new_job_dir(stem):
    JOBS_ROOT.mkdir(exist_ok=True)
    old = sorted((p for p in JOBS_ROOT.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    for p in old[:max(0, len(old) - (KEEP_JOBS - 1))]:
        shutil.rmtree(p, ignore_errors=True)
    job = JOBS_ROOT / f"{time.strftime('%Y%m%d-%H%M%S')}_{stem}"
    job.mkdir()
    return job


def save_upload(upload, folder):
    path = folder / Path(upload.name).name
    upload.seek(0)
    with open(path, "wb") as fh:
        shutil.copyfileobj(upload, fh, length=16 * 1024 * 1024)
    return path


class LiveLog(io.TextIOBase):
    """Sends everything find_box.py prints to a box on the page as it happens."""

    def __init__(self, box):
        self.box, self.text, self.last = box, "", 0.0

    def write(self, s):
        self.text += s
        if time.time() - self.last > 0.3:
            self.flush_box()
        return len(s)

    def flush_box(self):
        self.box.code(self.text[-6000:] or "...", language=None)
        self.last = time.time()


def parse_report(text):
    rating = re.search(r"^OVERALL:\s*(\w+)", text, re.M)
    why, grab = [], False
    for line in text.splitlines():
        if line.startswith("Why:"):
            grab = True
            continue
        if grab:
            if not line.strip():
                break
            why.append(line.strip().lstrip("- ").strip())
    layout = re.search(r"^Layout:\s*(.+)$", text, re.M)
    lines = re.search(r"^LINES\n(.*?)\n\n", text, re.M | re.S)
    return dict(rating=rating.group(1) if rating else "FAILED", why=why,
                layout=layout.group(1) if layout else "n/a",
                lines=lines.group(1) if lines else None)


def preview(path, max_w=1400):
    """Small JPEG of a big PNG, for showing in the page (full files stay downloadable)."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)  # works with any path on Windows
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else None


def tif_preview(path, composite, order, max_w=1400):
    """Small colour JPEG of the alignment TIF (the full TIF is far too big for a web page)."""
    try:
        import tifffile
        arr = np.squeeze(tifffile.imread(str(path)))
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.moveaxis(arr, 0, -1)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, -1)
        h, w = arr.shape[:2]
        step = max(1, w // (max_w * 2))      # cheap thinning first, then a proper resize
        arr = arr[::step, ::step]
        if composite:
            rgb = arr[..., :3]
        else:  # stack: brightfield as grey, red and green layers on top
            bf_i, red_i, green_i = order
            bf = arr[..., bf_i].astype(np.float32)
            rgb = np.stack([np.maximum(arr[..., red_i], bf * 0.5), np.maximum(arr[..., green_i], bf * 0.5),
                            bf * 0.5], -1)
        if rgb.dtype != np.uint8:
            rgb = rgb.astype(np.float32)
            for c in range(3):
                top = np.percentile(rgb[..., c], 99.9) or 1.0
                rgb[..., c] = np.clip(rgb[..., c] / top * 255, 0, 255)
            rgb = rgb.astype(np.uint8)
        nw = min(max_w, rgb.shape[1])
        img = cv2.resize(np.ascontiguousarray(rgb), (nw, int(rgb.shape[0] * nw / rgb.shape[1])),
                         interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 88])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024


def run_pipeline(args, image_path, results_dir, comp_dir, reports_dir, channels_dir, log):
    """Calls find_box.process_image exactly as the batch script does.
    Returns (error or None, box or None); box holds the corners and layout."""
    for d in (results_dir, comp_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)
    run_start = time.time() - 1
    err, box = None, None
    with contextlib.redirect_stdout(log):
        try:
            box = fb.process_image(args, image_path, results_dir, comp_dir, reports_dir, channels_dir)
        except Exception as e:  # FAILED detections end here too, after the report is written
            err = str(e)
            rp = reports_dir / f"{image_path.stem}_report.txt"
            if not rp.exists() or rp.stat().st_mtime < run_start:
                print("".join(traceback.format_exception(e)))
                fb.write_report(reports_dir, image_path, args, 1, 0, 0, None, {}, False, {}, None,
                                {}, {}, f"The script stopped with an error: {e}", [])
    log.flush_box()
    return err, box


# ---------------------------------------------------------------- sidebar: settings
defaults = get_parser().parse_args([])

with st.sidebar:
    st.header("Settings")
    composite = st.toggle("Input is a single RGB composite", value=True,
                          help="Off = 3-layer stack (brightfield, red, green). Same as --composite.")
    layout = st.selectbox("Layout", ["auto", *fb.LAYOUT_COLORS], index=0,
                          help="auto tries every way round the image can be entered and keeps the clearest.")
    c1, c2 = st.columns(2)
    red_w = c1.number_input("Red line width (px)", 1, 500, 40)
    green_w = c2.number_input("Green line width (px)", 1, 500, 20)
    use_layers = st.toggle("Use separated red/green layers if available", value=True,
                           help="Matched by sample ID (e.g. D3314_Red.tif / D3314_Green.tif).")
    draw_unconfirmed = st.toggle("Draw unconfirmed box if detection fails", value=False,
                                 help="Draws the best-fit box anyway, rated LOW. Same as --draw-unconfirmed.")
    save_project = st.toggle("Save outputs to the project folders", value=True,
                             help="Results/, composites_and_debug/, Reports/ (and batch_summary.csv) and "
                                  "AtlasBrowserInputs/, "
                                  "like the batch script. Off = temporary folder, download only.")

    with st.expander("Advanced"):
        downscale = st.number_input("Detection downscale", 1, 16, defaults.downscale)
        z_min = st.number_input("Detection cutoff (z-min)", 1.0, 200.0, float(defaults.z_min))
        b1, b2 = st.columns(2)
        box_w = b1.number_input("Box width (px)", 100.0, 50000.0, float(defaults.box_size[0]))
        box_h = b2.number_input("Box height (px)", 100.0, 50000.0, float(defaults.box_size[1]))
        s1, s2 = st.columns(2)
        red_sigma = s1.number_input("Red sigma", 0.1, 20.0, float(defaults.red_sigma), step=0.1)
        green_sigma = s2.number_input("Green sigma", 0.1, 20.0, float(defaults.green_sigma), step=0.1)
        bg_sigma = st.number_input("Background sigma", 1.0, 500.0, float(defaults.bg_sigma))
        max_tilt = st.number_input("Max tilt (deg)", 0.1, 45.0, float(defaults.max_tilt_deg))
        progressive = st.toggle("Progressive cleaning search when normal search fails", value=True)
        max_stage = st.slider("Last cleaning stage", 0, len(fb.CLEAN_LEVELS) - 1, defaults.max_stage)
        black_bf = st.toggle("Stack mode: also clear the lines in brightfield", value=False)
        order = st.text_input("Stack mode channel order (BF RED GREEN)", "0 1 2")


def make_args(unconfirmed=None):
    a = get_parser().parse_args([])
    a.composite, a.layout, a.debug = composite, layout, True
    a.red_width, a.green_width = int(red_w), int(green_w)
    a.draw_unconfirmed = draw_unconfirmed if unconfirmed is None else unconfirmed
    a.no_channels = not use_layers
    a.downscale, a.z_min = int(downscale), float(z_min)
    a.box_size = [float(box_w), float(box_h)]
    a.red_sigma, a.green_sigma, a.bg_sigma = float(red_sigma), float(green_sigma), float(bg_sigma)
    a.max_tilt_deg, a.no_progressive, a.max_stage = float(max_tilt), not progressive, int(max_stage)
    a.black_bf = black_bf
    try:
        a.order = [int(x) for x in order.split()][:3]
        assert len(a.order) == 3
    except Exception:
        a.order = [0, 1, 2]
    return a


# ---------------------------------------------------------------- main: input
BANNER = APP_DIR / "banner.png"
if BANNER.is_file():
    st.image(str(BANNER), width="stretch")
else:
    st.title("ATXLineFinder")
st.caption("Finds the box formed by the four fiducial lines, paints the lines red and green in a copy "
           "of the TIF (the alignment TIF), "
           "and writes a confidence report. Everything runs on this computer.")
if PACKAGED:
    st.caption(f"Saved files and the Data folder are in: {PROJECT}")
else:
    st.caption(f"Using Bin/find_box.py, last changed "
               f"{time.strftime('%b %d, %H:%M', time.localtime(_mtime))}")

src = st.radio("Image", ["Upload a TIF", "Pick a TIF from Data/"], horizontal=True,
               label_visibility="collapsed")
upload, picked, layer_up = None, None, None
if src == "Upload a TIF":
    upload = st.file_uploader("Raw TIF", type=["tif", "tiff"])
    if use_layers:
        with st.expander("Optional: separated red/green layers for this sample"):
            lc1, lc2 = st.columns(2)
            red_up = lc1.file_uploader("Red layer", type=["tif", "tiff"], key="red_layer")
            green_up = lc2.file_uploader("Green layer", type=["tif", "tiff"], key="green_layer")
            layer_up = (red_up, green_up) if red_up and green_up else None
else:
    tifs = sorted(p.name for p in DATA_DIR.glob("*") if p.suffix.lower() in (".tif", ".tiff")
                  and not p.name.startswith(".")) if DATA_DIR.is_dir() else []
    if tifs:
        picked = st.selectbox("TIF in Data/", tifs)
    else:
        st.info(f"No TIFs found in {DATA_DIR}")

name = upload.name if upload else picked
stem = Path(name).stem if name else None
if stem and save_project and (project_dirs()[0] / f"{stem}_alignment.tif").exists():
    st.warning(f"Results/ already has {stem}_alignment.tif; running will overwrite it and its report.")

run = st.button("Find box", type="primary", disabled=not name)


def start_run(unconfirmed=None):
    args = make_args(unconfirmed)
    job = new_job_dir(stem)
    with st.status(f"Processing {name} ...", expanded=True) as status:
        st.write("Reading the image (large TIFs take a little while) ...")
        if upload:
            image_path = save_upload(upload, job)
        else:
            image_path = DATA_DIR / picked
        channels_dir = None
        if use_layers:
            if layer_up:
                channels_dir = job / "channels"
                channels_dir.mkdir()
                sid = re.match(r"([A-Za-z]+\d+)", stem)
                sid = sid.group(1) if sid else stem
                for f, col in zip(layer_up, ("Red", "Green")):
                    (channels_dir / f"{sid}_{col}.tif").write_bytes(f.getvalue())
            elif CHANNELS_DIR.is_dir():
                channels_dir = CHANNELS_DIR
        if save_project:
            results_dir, comp_dir, reports_dir = project_dirs()
        else:
            results_dir, comp_dir, reports_dir = job / "Results", job / "composites_and_debug", job / "Reports"
        log = LiveLog(st.empty())
        t0 = time.time()
        err, box = run_pipeline(args, image_path, results_dir, comp_dir, reports_dir, channels_dir, log)
        report_path = reports_dir / f"{stem}_report.txt"
        report = report_path.read_text() if report_path.exists() else f"No report was written.\n{err}"
        info = parse_report(report)
        status.update(label=f"{name}: {info['rating']}  ({time.time() - t0:.0f} s)",
                      state="error" if info["rating"] == "FAILED" else "complete", expanded=False)

    files = dict(
        alignment=results_dir / f"{stem}_alignment.tif",
        report=report_path,
        box=comp_dir / f"{stem}_box.png",
        debug_lines=comp_dir / f"{stem}_debug_lines.png",
        red_ridge=comp_dir / f"{stem}_debug_red_ridge.png",
        green_ridge=comp_dir / f"{stem}_debug_green_ridge.png",
    )
    # only keep images written by this run (project folders may hold older ones)
    files = {k: p for k, p in files.items() if p.exists() and p.stat().st_mtime >= t0 - 1}
    pngs = [files[k] for k in ("box", "debug_lines", "red_ridge", "green_ridge") if k in files]
    if pngs:
        zp = job / f"{stem}_composite_and_debug.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for p in pngs:
                z.write(p, p.name)
        files["zip"] = zp
    st.session_state["result"] = dict(
        name=name, stem=stem, report=report, info=info, files=files, log=log.text, err=err,
        saved_to_project=save_project, unconfirmed=args.draw_unconfirmed,
        box=box, image_path=image_path, composite=args.composite, order=args.order,
        positions_dir=results_dir.parent / "AtlasBrowserInputs" / stem, run_id=job.name,
        previews={k: (tif_preview(files[k], args.composite, args.order) if k == "alignment"
                      else preview(files[k]))
                  for k in ("alignment", "box", "debug_lines", "red_ridge", "green_ridge")
                  if k in files})


def positions_section(res):
    """Optional step after a finished run: an AtlasXBrowser spatial folder for this sample."""
    st.subheader("AtlasBrowserAssistant")
    st.caption("Optional. Lays the barcode grid inside the box, marks each spot on or off tissue, and "
               "saves a spatial folder that AtlasXBrowser can open.")
    box = res["box"]
    if res["info"]["rating"] in ("LOW", "MEDIUM"):
        st.warning(f"The box is rated {res['info']['rating']}. Check the lines above before using the "
                   "positions: every spot is placed from them. If the red and green lines were put on the "
                   "wrong sides, choose the right Layout in the sidebar and run it again.")
    lists = tp.barcode_files()
    if not lists:
        st.error(f"No barcode lists found in {tp.BARCODE_DIR}")
        return
    names = list(lists)
    rid = res["run_id"]
    chosen = st.selectbox("Barcode list", names, key=f"bc_{rid}",
                          index=names.index(tp.DEFAULT_BARCODES) if tp.DEFAULT_BARCODES in names else 0,
                          help="Must match the chip. Lists are the .txt files in Bin/barcode_files.")
    if st.button("AtlasBrowserAssistant", key=f"go_{rid}"):
        st.session_state["positions_for"] = rid
    if st.session_state.get("positions_for") != rid:
        return

    try:
        barcodes, n = tp.load_barcodes(lists[chosen])
        cache = st.session_state.get("positions_cache")
        key = (rid, n)
        if not cache or cache["key"] != key:
            with st.spinner("Checking which spots are on tissue ..."):
                arr = tp.load_image(res["image_path"])
                bf, corners, turned = tp.orient(tp.brightfield(arr, res["composite"], res["order"]),
                                                box["corners"], box["layout"])
                centres = tp.spot_centres(corners, n)
                crop = tp.square_crop(corners, bf.shape)
                cache = dict(key=key, turned=turned, corners=corners, crop=crop, centres=centres,
                             scores=tp.spot_scores(bf, centres), base=tp.overlay_base(bf, centres),
                             images=tp.spatial_images(bf, crop))
                del arr, bf
            st.session_state["positions_cache"] = cache
    except Exception as e:
        st.error(f"The spatial folder could not be made: {e}")
        return
    x0, y0, side = cache["crop"]
    pts = np.array(list(cache["corners"].values())) - [x0, y0]
    if pts.min() < 0 or pts.max() > side:
        st.warning("Part of the box is outside the image, so some spots lie beyond the picture.")
    cutoff = st.slider("Tissue cutoff", 100, 250, tp.DEFAULT_CUTOFF, key=f"cut_{rid}",
                       help="Higher marks more spots as tissue. 210 is the usual AtlasXBrowser value.")
    turn_text = {90: "90° clockwise", 180: "180°", 270: "90° counterclockwise"}.get(cache["turned"], "")
    if turn_text:
        st.info(f"The image was turned {turn_text} for this step, so the green lines meet at the top left. "
                "The line finder results above keep the original orientation.")
    on = cache["scores"] <= cutoff
    tables = tp.spatial_tables(res["name"], cache["corners"], cache["crop"], cache["turned"], chosen,
                               barcodes, on, cache["centres"], cutoff)
    st.image(tp.overlay_jpeg(cache["base"], on), width="stretch")
    st.caption(f"{int(on.sum()):,} of {on.size:,} spots on tissue (red). Blue circle = row 0, column 0, "
               "where the green lines meet.")
    if res["saved_to_project"]:
        save_spatial(res, rid, {**cache["images"], **tables}, cache["crop"])
    files, crop, stem = {**cache["images"], **tables}, cache["crop"], res["stem"]

    def whole_zip():
        buf = io.BytesIO()
        with tempfile.TemporaryDirectory() as tmp:
            save_figures(res, tmp, crop)
            tp.write_files(tmp, files)
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                for f in sorted(p for p in Path(tmp).rglob("*") if p.is_file()):
                    z.write(f, f"{stem}/spatial/{f.relative_to(tmp).as_posix()}")
        buf.seek(0)
        return buf

    st.download_button("⬇ Spatial folder (.zip)", whole_zip, file_name=f"{stem}_spatial.zip",
                       mime="application/zip", on_click="ignore", key=f"dl_{rid}")
    st.caption("The whole folder, including the full-size images in spatial/figure. The zip is made when "
               "you press the button, so give it a few seconds.")


def save_figures(res, folder, crop):
    arr, box = tp.load_image(res["image_path"]), res["box"]
    bf = tp.orient(tp.brightfield(arr, res["composite"], res["order"]), box["corners"], box["layout"])[0]
    tp.write_figures(folder, bf, tp.orient(arr, box["corners"], box["layout"])[0], crop)


def save_spatial(res, rid, files, crop):
    """Save to AtlasBrowserInputs/<sample>/spatial, but never over changes made in AtlasXBrowser."""
    out = res["positions_dir"] / "spatial"
    shown = f"AtlasBrowserInputs/{res['stem']}/spatial"
    if tp.folder_state(out) == "edited":
        st.warning(f"{shown} was changed after this app saved it (for example in AtlasXBrowser), so it "
                   "was left alone.")
        if not st.button("Replace it and lose those changes", key=f"replace_{rid}"):
            return
        st.session_state.pop("figures_for", None)
    try:
        if st.session_state.get("figures_for") != rid or not (out / "figure").is_dir():
            with st.spinner("Saving the full-size images ..."):
                save_figures(res, out, crop)
            st.session_state["figures_for"] = rid
        tp.write_files(out, files)
    except Exception as e:
        st.error(f"Could not save {shown}: {e}")
        return
    st.success(f"Saved to {shown}. For the cloud AtlasXBrowser, upload that whole spatial folder, including "
               "its figure folder, into the sample's folder and choose Update.")


if run:
    start_run()

# ---------------------------------------------------------------- results
res = st.session_state.get("result")
if res:
    st.divider()
    info, files = res["info"], res["files"]
    colour, blurb = RATING_STYLE.get(info["rating"], ("#555555", ""))
    st.markdown(
        f"<div style='padding:14px 18px;border-radius:10px;background:{colour};color:white'>"
        f"<div style='font-size:13px;opacity:.85'>{res['name']} &middot; layout {info['layout']}</div>"
        f"<div style='font-size:28px;font-weight:700'>Confidence: {info['rating']}</div>"
        f"<div style='font-size:14px'>{blurb}</div></div>", unsafe_allow_html=True)
    if info["why"]:
        st.markdown("\n".join(f"- {w}" for w in info["why"]))

    if info["rating"] == "FAILED" and not res["unconfirmed"] and (upload or picked):
        if st.button("Re-run and draw the best-fit box anyway (rated LOW)"):
            start_run(unconfirmed=True)
            st.rerun()

    left, right = st.columns([3, 2], gap="large")
    with left:
        if res["previews"]:
            labels = {"alignment": "Alignment TIF", "box": "Box outline", "debug_lines": "Debug lines",
                      "red_ridge": "Red ridge", "green_ridge": "Green ridge"}
            keys = [k for k, v in res["previews"].items() if v is not None]
            for tab, k in zip(st.tabs([labels[k] for k in keys]), keys):
                with tab:
                    st.image(res["previews"][k], width="stretch")
                    if k == "alignment":
                        st.caption("The final result (shown smaller): red lines painted red, green "
                                   "lines painted green. Download the full-size TIF on the right.")
                    if k == "debug_lines":
                        st.caption("Green = detected line, magenta = predicted, red dots = visible "
                                   "stretches used in the fit.")
        if info["lines"]:
            st.subheader("Lines")
            st.code(info["lines"], language=None)
    with right:
        st.subheader("Downloads")
        dl = [("alignment", "Alignment TIF", "image/tiff"), ("report", "Report (.txt)", "text/plain"),
              ("zip", "Composite + debug images (.zip)", "application/zip")]
        for k, label, mime in dl:
            if k in files:
                p = files[k]
                with open(p, "rb") as fh:
                    st.download_button(f"⬇ {label} · {human(p.stat().st_size)}", fh, file_name=p.name,
                                       mime=mime, on_click="ignore", width="stretch",
                                       type="primary" if k == "alignment" else "secondary")
        if "alignment" not in files:
            st.caption("No alignment TIF: the box could not be placed.")
        with st.expander("Individual debug images"):
            for k in ("box", "debug_lines", "red_ridge", "green_ridge"):
                if k in files:
                    p = files[k]
                    with open(p, "rb") as fh:
                        st.download_button(f"{p.name} · {human(p.stat().st_size)}", fh, file_name=p.name,
                                           mime="image/png", on_click="ignore", width="stretch")
        if res["saved_to_project"]:
            st.success("Also saved to Results/, composites_and_debug/ and Reports/ "
                       "(batch_summary.csv updated).")

    if res.get("box"):
        st.divider()
        positions_section(res)

    with st.expander("Full report"):
        st.code(res["report"], language=None)
    with st.expander("Run log"):
        st.code(res["log"] or "(empty)", language=None)
