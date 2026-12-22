#!/usr/bin/env python3
"""
Make an AtlasXBrowser spatial folder from the box that find_box.py found.

Made for the cloud version of AtlasXBrowser (ATX Cloud on Latch; public source: branch
internalLatchBrowser of github.com/atlasxomics/atlasweb) and also opens in the desktop version.
Checked against the hand-made folders for D3098, D3065 and D3043:
    * Orientation: the corner where the two green lines meet is always the top left, and holds
      row 0 / column 0. If the image was entered upside down or sideways, it is turned for this
      step only (orient()); the line finder's own outputs keep the orientation they came in.
    * Crop: the turned image is cropped to a square around the box, as a user would do by hand.
      All coordinates are full-resolution pixels of that crop.
    * Spots: the box corners are the outside edges of the capture array. Capture channels and
      gaps are equally wide, as the cloud version draws them.
    * On/off tissue: the brightfield is adaptively thresholded, and a spot is on tissue when
      the average of that black/white image (0-255) around it is at or below a cutoff (210).

The folder:
    tissue_positions_list.csv    barcode, on tissue (1/0), row, column, y, x; no header
    metadata.json                corner points, barcode list, crop ...
    scalefactors_json.json       spot size and the scale of the two images below
    tissue_hires_image.png       the cropped brightfield, 2000 x 2000
    tissue_lowres_image.png      the same, 600 x 600
    figure/postB_BSA.tif         full-size crop. The cloud version shows THIS image on Update;
                                 without it the page is blank with a corner of the grid
    figure/postB.tif             full-size brightfield, used there by the PostB button
"""
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

BARCODE_DIR = Path(__file__).resolve().parent / "barcode_files"
DEFAULT_BARCODES = "bc220_25-APR"
DEFAULT_CUTOFF = 210
CROP_MARGIN = 0.055        # space left around the box, as a fraction of the box size
WORK_SCALE = 0.6           # brightfield is thresholded at this fraction of full resolution
# cv2.adaptiveThreshold settings. In AtlasXBrowser the user sets these per image (D3098 11 / 3,
# D3065 7 / 4, D3043 15 / 6); this pair gives about 97% agreement on all three.
BLOCK, C = 17, 6

def barcode_files():
    """{name: path} of the barcode lists in Bin/barcode_files."""
    return {p.stem: p for p in sorted(BARCODE_DIR.glob("*.txt")) if not p.name.startswith(".")}


def load_barcodes(path):
    codes = [s.strip() for s in Path(path).read_text().splitlines() if s.strip()]
    n = math.isqrt(len(codes))
    if n < 2 or n * n != len(codes):
        raise ValueError(f"{Path(path).name} has {len(codes)} barcodes, which is not a square grid.")
    if len(set(codes)) != len(codes):
        raise ValueError(f"{Path(path).name} contains repeated barcodes.")
    return codes, n


# Clockwise turn that brings the green-green corner to the top left, for each find_box layout
TURN_FOR_LAYOUT = {"rotated180": 0,      # already at the top left
                   "rotated90": 90,      # at the bottom left
                   "standard": 180,      # at the bottom right
                   "rotated270": 270}    # at the top right


def orient(bf, corners, layout):
    """Return (brightfield, corners, degrees turned clockwise) with the green-green corner at
    the top left."""
    if layout not in TURN_FOR_LAYOUT:
        raise ValueError(f"Can't tell where the green lines meet (layout: {layout}).")
    turn = TURN_FOR_LAYOUT[layout]
    names = ["top_left", "top_right", "bottom_right", "bottom_left"]      # clockwise
    pts = [corners[k] for k in names]
    for _ in range(turn // 90):          # one quarter turn clockwise at a time
        H = bf.shape[0]
        bf = cv2.rotate(bf, cv2.ROTATE_90_CLOCKWISE)
        pts = [(H - 1 - y, x) for x, y in pts]
        pts = pts[-1:] + pts[:-1]        # the old bottom left is the new top left
    return bf, dict(zip(names, pts)), turn


def spot_centres(corners, n):
    """(n, n, 2) array of full-resolution x, y; index it as [row, column]."""
    start, col_end, row_end = (np.asarray(corners[k], float)
                               for k in ("top_left", "top_right", "bottom_left"))
    f = (2 * np.arange(n) + 0.5) / (2 * n - 1)
    return (start + f[None, :, None] * (col_end - start) + f[:, None, None] * (row_end - start))


def spot_diameter(corners, n):
    """AtlasXBrowser's spot_diameter_fullres: the mean of the two diagonals of a spot."""
    tl, tr, bl = (np.asarray(corners[k], float) for k in ("top_left", "top_right", "bottom_left"))
    across, down = (tr - tl) / (2 * n - 1), (bl - tl) / (2 * n - 1)
    return float((np.hypot(*(across - down)) + np.hypot(*(across + down))) / 2)


def square_crop(corners, shape):
    """(x0, y0, side) of a square around the box, kept inside the image."""
    H, W = shape[:2]
    pts = np.array(list(corners.values()), float)
    lo, hi = pts.min(0), pts.max(0)
    side = int(min(math.ceil((hi - lo).max() * (1 + 2 * CROP_MARGIN)), H, W))
    x0, y0 = (int(np.clip(round(c - side / 2), 0, full - side)) for c, full in zip((lo + hi) / 2, (W, H)))
    return x0, y0, side


def load_image(path):
    """The TIF as height x width x 3."""
    arr = np.squeeze(tifffile.imread(str(path)))
    if arr.ndim != 3 or 3 not in (arr.shape[0], arr.shape[-1]):
        raise ValueError(f"Expected a 3-channel image, got shape {arr.shape}")
    if arr.shape[-1] != 3:
        arr = np.moveaxis(arr, 0, -1)
    return np.ascontiguousarray(arr)


def brightfield(arr, composite=True, order=(0, 1, 2)):
    """The brightfield plane. In a composite the red and green stains are only added to the red
    and green channels, so blue is the untouched brightfield (AtlasXBrowser uses it too)."""
    bf = arr[..., 2 if composite else order[0]]
    if bf.dtype != np.uint8:
        lo, hi = np.percentile(bf[::8, ::8], [0.1, 99.9])
        bf = np.clip((bf.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(bf)


def spot_scores(bf, centres):
    """(n, n) average of the black/white image around each spot, 0-255 (low = tissue).
    Spots outside the image get 255 (off tissue)."""
    n = len(centres)
    H, W = bf.shape
    small = cv2.resize(bf, None, fx=WORK_SCALE, fy=WORK_SCALE, interpolation=cv2.INTER_LINEAR)
    bw = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, BLOCK, C)
    pitch = float(np.hypot(*(centres[0, -1] - centres[0, 0]))) / (n - 1)
    k = max(1, int(round(pitch * WORK_SCALE)))
    mean = cv2.blur(bw.astype(np.float32), (k, k))
    x, y = centres[..., 0], centres[..., 1]
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    xi = np.clip((x * WORK_SCALE).astype(int), 0, small.shape[1] - 1)
    yi = np.clip((y * WORK_SCALE).astype(int), 0, small.shape[0] - 1)
    return np.where(inside, mean[yi, xi], 255.0)


def positions_csv(barcodes, on, centres):
    """The file's text, in the same order and format as AtlasXBrowser."""
    n = len(centres)
    out = io.StringIO()
    w = csv.writer(out)
    for col in range(n):
        for row in range(n):
            x, y = centres[row, col]
            w.writerow([barcodes[col * n + row], int(on[row, col]), row, col, round(y), round(x)])
    return out.getvalue()


def overlay_base(bf, centres, width=1400):
    """Small brightfield cut to the box, and the spot positions on it."""
    pitch = np.hypot(*(centres[0, 1] - centres[0, 0]))
    lo = np.maximum(centres.reshape(-1, 2).min(0) - 3 * pitch, 0).astype(int)
    hi = (centres.reshape(-1, 2).max(0) + 3 * pitch).astype(int)
    cut = bf[lo[1]:hi[1], lo[0]:hi[0]]
    s = width / cut.shape[1]
    small = cv2.resize(cut, (width, int(round(cut.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_GRAY2BGR), (centres - lo) * s, pitch * s


def overlay_jpeg(base, on):
    """JPEG bytes: on-tissue spots shaded red, spot at row 0 / column 0 marked in blue."""
    img, pts, pitch = base
    shade = img.copy()
    h = pitch / 2
    for x, y in pts[on]:
        cv2.rectangle(shade, (round(x - h), round(y - h)), (round(x + h), round(y + h)), (40, 40, 230), -1)
    out = cv2.addWeighted(shade, 0.38, img, 0.62, 0)
    x, y = pts[0, 0]
    cv2.circle(out, (round(x), round(y)), 14, (255, 90, 0), 4, cv2.LINE_AA)
    return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


# ---------------------------------------------------------------- the spatial folder
def png_bytes(img):
    return cv2.imencode(".png", img)[1].tobytes()


def spatial_images(bf, crop):
    """{file name: PNG bytes} of the two small images."""
    x0, y0, side = crop
    cut = bf[y0:y0 + side, x0:x0 + side]
    return {f"tissue_{name}_image.png": png_bytes(cv2.resize(cut, (size, size), interpolation=cv2.INTER_AREA))
            for name, size in (("hires", 2000), ("lowres", 600))}


def spatial_tables(source, corners, crop, turn, barcode_name, barcodes, on, centres, cutoff):
    """{file name: text} of the CSV and the two JSON files."""
    x0, y0, side = crop
    n = len(centres)
    text = positions_csv(barcodes, on, centres - [x0, y0])
    dia = spot_diameter(corners, n)
    run = re.match(r"[A-Za-z]+\d+", Path(source).stem)
    points = [float(v) for k in ("top_left", "top_right", "bottom_right", "bottom_left")
              for v in (corners[k][0] - x0, corners[k][1] - y0)]
    meta = {
        "points": points,
        "run": run.group(0) if run else Path(source).stem,
        "blockSize": BLOCK, "cValue": C, "threshold": int(cutoff),
        "numChannels": n, "onTissueTixels": int(on.sum()),
        "barcode_filename": f"{barcode_name}.txt",
        "crop_area": [x0, y0, x0 + side, y0 + side],
        # counterclockwise, as in AtlasXBrowser
        "orientation": {"horizontal_flip": False, "vertical_flip": False, "rotation": (360 - turn) % 360},
        # filled in by the user in the cloud version
        "species": None, "organ": None, "tissue_type": None, "assay": None, "antibody": "", "sampleID": "",
        "tissueBlockExperiment": "", "tissue_source": "",
        "comments_flowA": "", "crosses_flowA": [], "blocks_flowA": [], "leak_flowA": "",
        "comments_flowB": "", "crosses_flowB": [], "blocks_flowB": [], "leak_flowB": "",
        # needed by the desktop version only
        "numTixels": int(on.sum()), "rawHeight": side,
        "linefinder": {"source": Path(source).name, "csv_sha256": hashlib.sha256(text.encode()).hexdigest()},
    }
    scales = {"spot_diameter_fullres": dia, "tissue_hires_scalef": 2000 / side,
              "fiducial_diameter_fullres": dia * 1.6153846, "tissue_lowres_scalef": 600 / side}
    return {"tissue_positions_list.csv": text, "metadata.json": json.dumps(meta, indent=4),
            "scalefactors_json.json": json.dumps(scales, indent=4)}


def folder_state(folder):
    """"new" (nothing there), "ours" (as this app saved it) or "edited" (changed since, for
    example with Update the Spatial folder in AtlasXBrowser, or made by something else)."""
    folder = Path(folder)
    if not folder.is_dir() or not any(p for p in folder.iterdir() if not p.name.startswith(".")):
        return "new"
    try:
        saved = json.loads((folder / "metadata.json").read_text())["linefinder"]["csv_sha256"]
        now = hashlib.sha256((folder / "tissue_positions_list.csv").read_bytes()).hexdigest()
        return "ours" if now == saved else "edited"
    except Exception:
        return "edited"


def write_figures(folder, bf, arr, crop):
    """The full-size crops AtlasXBrowser keeps in figure/. `arr` must already be turned."""
    x0, y0, side = crop
    fig = Path(folder) / "figure"
    fig.mkdir(parents=True, exist_ok=True)
    # Pillow writes the same plain TIF layout as the files the cloud version saves itself
    for name, img in (("postB.tif", bf), ("postB_BSA.tif", arr)):
        Image.fromarray(np.ascontiguousarray(img[y0:y0 + side, x0:x0 + side])).save(str(fig / name))


def write_files(folder, files):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data if isinstance(data, bytes) else data.encode())
