#!/usr/bin/env python3
"""
Find the box formed by four fiducial lines in a microscope TIFF, outline it on
the brightfield image, and write a copy of the TIFF with the fiducial lines painted
in their own colours (red lines red, green lines green): the "alignment TIF".

Input styles:
    * 3-channel stack (brightfield, red, green) -> default, use --order
    * single RGB composite image                -> use --composite
      (red lines = R minus mean(G,B); green lines = G minus mean(R,B))

Layouts (--layout):
    auto (default) : tries all four layouts on each image and keeps the one whose four
                     lines stand out more clearly (the scores are shown in the report)
    standard       : top=red horiz,   left=red vert,   bottom=green horiz, right=green vert
    rotated180     : top=green horiz, left=green vert, bottom=red horiz,   right=red vert
    rotated90      : top=red horiz,   left=green vert, bottom=green horiz, right=red vert
    rotated270     : top=green horiz, left=red vert,   bottom=red horiz,   right=green vert
    (rotatedN = the standard layout turned clockwise by N degrees)

How a line is found (works even when tissue hides most of it):
    1. Flatten the background and apply a ridge filter for the thin line.
    2. SHEAR SEARCH: for every candidate tilt (+/- --max-tilt-deg), shear the
       search band so a line of that tilt becomes horizontal, then average the
       ridge response along rows. A straight line that is only visible in some
       stretches still stacks up into a strong peak, while tissue texture
       averages out. The (tilt, offset) with the strongest peak wins.
    3. REFINE: walk along the line in blocks, keep only blocks where the line is
       actually visible, and least-squares fit those. The fit is then extended
       across the hidden stretches.
    4. PREDICT: if a line is not detectable at all (peak too weak), it is
       predicted from the opposite line of the pair: same tilt, offset by the
       known box size (--box-size). Predicted lines are flagged in the output.

Separated colour layers (optional, used automatically when present):
    If Data/Individual_Color_Channels/ holds a red and a green layer for a sample (file
    names start with the sample ID, e.g. D3314_Red.tif / D3314_Green.tif), the lines are
    searched for in those layers, after cancelling the tissue glow that appears in both
    colours. The layers are registered to the merged image (a fitted shift/stretch, since the
    two were stitched separately) and the lines are mapped onto the merged image, which is
    what gets the coloured lines. The merged image's own detection is kept as a cross-check.
    If the registration is poor or the layers detect less than the merged image, the merged
    image is used instead, and the report says so. Use --no-channels to turn this off.

Detection runs on a downscaled copy (--downscale) so huge slide scans are fast;
all reported coordinates and the output TIFF are at full resolution.

Project folder layout (the "master" folder):
    Bin/                    this script
    Data/                   raw input .tif files (read only; never modified)
    Results/                alignment TIFFs, lines painted red/green  (<name>_alignment.tif)
    composites_and_debug/   box outline PNG and debug images (also accepts 'composites_and_debugs')
    Data/Individual_Color_Channels/   optional separated red/green layers (see above)
    Reports/                a confidence report per sample (<name>_report.txt) and a
                            batch_summary.csv with one row per sample
    Docs/                   not touched

Usage (every .tif in Data/ is processed):
    python Bin/find_box.py /Users/aidanc/Desktop/BSAlineProject --composite \\
        --red-width 40 --green-width 20 --debug --skip-existing
Only some files:
    python Bin/find_box.py /Users/aidanc/Desktop/BSAlineProject --only a.tif b.tif --composite ...
If the script sits in Bin/, the master folder argument can be left out.
"""
import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.ndimage import median_filter
from skimage.filters import gaussian, sato


# --------------------------------------------------------------------------
# Loading / preprocessing
# --------------------------------------------------------------------------
def downscale_img(img, d):
    img = img.astype(np.float32)
    if d <= 1:
        return img
    h, w = img.shape
    return cv2.resize(img, (w // d, h // d), interpolation=cv2.INTER_AREA)


def load_channels(path, composite, order, d):
    """Return (brightfield, red, green) as 2D float32 arrays, downscaled by d."""
    arr = np.squeeze(tifffile.imread(path))
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3-channel image, got shape {arr.shape}")
    if arr.shape[0] == 3:
        chans = [arr[i] for i in range(3)]
    elif arr.shape[-1] == 3:
        chans = [arr[..., i] for i in range(3)]
    else:
        raise ValueError(f"Can't find a size-3 channel axis in {arr.shape}")

    if composite:
        r, g, b = (c.astype(np.int16) for c in chans)
        red = np.clip(r - (g + b) // 2, 0, None)
        green = np.clip(g - (r + b) // 2, 0, None)
        bf = (r + g + b) // 3
        return tuple(downscale_img(x, d) for x in (bf, red, green))

    return tuple(downscale_img(chans[i], d) for i in order)


def normalize(img, lo=1, hi=99.5):
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / max(b - a, 1e-6), 0, 1).astype(np.float32)


def ridge_response(img, sigma, bg_sigma):
    """Background-flatten and enhance thin bright lines."""
    img = normalize(img)
    flat = img - gaussian(img, sigma=bg_sigma)
    return sato(flat, sigmas=[sigma], black_ridges=False).astype(np.float32)


# --------------------------------------------------------------------------
# Line finding: shear search + block refinement
# --------------------------------------------------------------------------
def _shear(sub, ones, t, xc):
    """Shear so that the line y = t*(x - xc) + y0 becomes the row y' = y0."""
    h, w = sub.shape
    M = np.float32([[1, 0, 0], [-t, 1, t * xc]])
    s = cv2.warpAffine(sub, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return s, m


def _local_z(prof, idx, win=6, far=40):
    """z-score of the strongest point within +/-win rows of idx, measured
    against the median/MAD of rows between win and far away. Returns
    (z, sub-pixel row)."""
    n = len(prof)
    a, b = max(0, idx - far), min(n, idx + far + 1)
    seg = prof[a:b]
    keep = np.ones(len(seg), bool)
    keep[max(0, idx - win - a):idx + win + 1 - a] = False
    ref = seg[keep]
    if len(ref) < 10:
        return 0.0, float(idx)
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826 + 1e-9
    lo, hi = max(0, idx - win), min(n, idx + win + 1)
    pk = lo + int(np.argmax(prof[lo:hi]))
    z = (prof[pk] - med) / mad
    off = 0.0
    if 0 < pk < n - 1:
        den = prof[pk - 1] - 2 * prof[pk] + prof[pk + 1]
        if den != 0:
            off = 0.5 * (prof[pk - 1] - prof[pk + 1]) / den
    return float(z), pk + off


def find_line(L, lo, hi, max_tilt, step, n_blocks, tol, edge_excl=20):
    """Find a roughly horizontal line y = a*x + b with its centre row in [lo, hi).

    For vertical lines pass L.T; the result is then x = a*y + b.
    Returns dict(a, b, z, theta, n_vis, n_blocks, method, pts).
    """
    H, W = L.shape
    xc = W / 2.0
    margin = int(np.ceil(W * np.tan(np.deg2rad(max_tilt)) / 2)) + 10
    r0, r1 = max(0, lo - margin), min(H, hi + margin)
    sub = L[r0:r1].astype(np.float32).copy()
    sub = np.minimum(sub, np.percentile(sub, 99))  # stop bright blobs dominating
    ones = np.ones_like(sub)
    h = sub.shape[0]

    thetas = np.arange(-max_tilt, max_tilt + 1e-9, step)
    profs = np.zeros((len(thetas), h), np.float32)
    valid = np.zeros((len(thetas), h), bool)
    for i, th in enumerate(thetas):
        s, m = _shear(sub, ones, np.tan(np.deg2rad(th)), xc)
        profs[i] = s.sum(1) / np.maximum(m.sum(1), 1)
        valid[i] = m.mean(1) >= 0.9

    # z-score every profile against a running-median baseline along y
    med_all = np.median(profs[valid]) if valid.any() else 0.0
    P = np.where(valid, profs, med_all)
    res = P - median_filter(P, size=(1, 61), mode="nearest")
    mad = np.array([np.median(np.abs(r[v] - np.median(r[v]))) if v.any() else 1.0
                    for r, v in zip(res, valid)]) * 1.4826 + 1e-9
    Z = res / mad[:, None]
    Z[~valid] = -np.inf

    rows = np.arange(h) + r0
    allowed = (rows >= max(lo, edge_excl)) & (rows < min(hi, H - edge_excl))
    Z[:, ~allowed] = -np.inf
    i, j = np.unravel_index(np.argmax(Z), Z.shape)
    th, z, y0 = thetas[i], float(Z[i, j]), j + r0

    # --- refine on blocks where the line is actually visible ---------------
    t = np.tan(np.deg2rad(th))
    s, m = _shear(sub, ones, t, xc)
    cols = np.linspace(0, W, n_blocks + 1).astype(int)
    pts = []
    for c0, c1 in zip(cols[:-1], cols[1:]):
        mm = m[:, c0:c1].sum(1)
        bp = s[:, c0:c1].sum(1) / np.maximum(mm, 1)
        idx = int(round(y0 - r0))
        if idx < 45 or idx > h - 46 or mm[idx] < 0.9 * (c1 - c0):
            continue
        zl, yy = _local_z(bp, idx)
        if zl >= 3.5 and abs(yy - idx) <= 4:
            pts.append(((c0 + c1) / 2.0, yy + r0, zl))
    pts = np.array(pts, float).reshape(-1, 3)

    method = "shear-search"
    a, b = t, y0 - t * xc  # fallback: the shear-search result itself
    n_vis = 0
    if len(pts) >= 8:
        x, y, w = pts[:, 0], pts[:, 1], pts[:, 2]
        keep = np.ones(len(x), bool)
        for _ in range(4):
            A = np.vstack([x[keep] - xc, np.ones(keep.sum())]).T
            sw = np.sqrt(w[keep])[:, None]
            dslope, c = np.linalg.lstsq(A * sw, y[keep] * sw[:, 0], rcond=None)[0]
            new = np.abs(y - (dslope * (x - xc) + c)) < tol
            if new.sum() < 8 or (new == keep).all():
                break
            keep = new
        if keep.sum() >= 8:
            # y' above is measured in the sheared frame -> convert to image rows
            a = t + dslope
            b = c - t * xc - dslope * xc
            n_vis = int(keep.sum())
            method = "refined"
            pts = pts[keep]
    return dict(a=a, b=b, z=z, theta=float(th), n_vis=n_vis, n_blocks=n_blocks,
                method=method, pts=pts)


def anchored_offset(L, a, b, n_blocks, win=25, z_min=5.0, min_support=4, agree=1.5):
    """Look for visible stretches of a line whose slope and approximate position are
    already known (a predicted line). Searches +/-win rows around y = a*x + b and
    returns (offset_rows, n_support) or (0.0, 0) if no consistent stretches exist.

    Each block votes for an offset only if the line is clearly visible there
    (local z >= z_min). The result must be backed by at least `min_support` blocks
    that agree within `agree` rows, so random tissue texture is not mistaken for
    the line. For vertical lines pass L.T.
    """
    H, W = L.shape
    xc = W / 2.0
    y0 = a * xc + b
    S = int(abs(a) * W / 2) + win + 70
    r0, r1 = max(0, int(y0) - S), min(H, int(y0) + S)
    if r1 - r0 < 2 * (win + 41):
        return 0.0, 0
    sub = L[r0:r1].astype(np.float32).copy()
    sub = np.minimum(sub, np.percentile(sub, 99))
    s, m = _shear(sub, np.ones_like(sub), a, xc)
    idx = int(round(y0 - r0))
    h = sub.shape[0]
    if idx - win - 41 < 0 or idx + win + 41 >= h:
        return 0.0, 0
    cols = np.linspace(0, W, n_blocks + 1).astype(int)
    offs = []
    for c0, c1 in zip(cols[:-1], cols[1:]):
        mm = m[:, c0:c1].sum(1)
        if mm[idx] < 0.9 * (c1 - c0):
            continue
        bp = s[:, c0:c1].sum(1) / np.maximum(mm, 1)
        zl, yy = _local_z(bp, idx, win=win, far=win + 40)
        if zl >= z_min:
            offs.append(yy - idx)
    offs = np.array(offs)
    if len(offs) < min_support:
        return 0.0, 0
    best, best_n = None, 0
    for o in offs:
        near = offs[np.abs(offs - o) <= agree]
        if len(near) > best_n:
            best, best_n = float(np.median(near)), len(near)
    if best_n < min_support:
        return 0.0, 0
    return best, best_n


def to_full_res(a, b, d):
    """Convert a line fitted on the d-times downscaled image to full resolution."""
    c = (d - 1) / 2.0  # centre of a downscaled pixel in full-res coordinates
    return a, d * b + c * (1.0 - a)


def intersect(h, v):
    """Intersect horizontal line y = a1*x + b1 with vertical x = a2*y + b2."""
    a1, b1 = h
    a2, b2 = v
    x = (a2 * b1 + b2) / (1.0 - a2 * a1)
    y = a1 * x + b1
    return x, y


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def save_alignment_tiff(path, out_path, composite, order, lines, widths, color_of,
                        include_bf=False):
    """Write a copy of the TIFF with the fiducial lines painted in their own colours:
    red lines pure red, green lines pure green (the "alignment TIF").

    `lines`  = dict top/bottom/left/right -> (a, b) at FULL resolution.
               Horizontal: y = a*x + b.  Vertical: x = a*y + b.
    `widths` = dict top/bottom/left/right -> line width in pixels.
    `color_of` = dict top/bottom/left/right -> "red" / "green".
    The colour is drawn at the brightest value already present in that channel, so the
    lines stand out without changing the image's contrast in viewers that auto-scale.
    Composite: red lines = (max R, 0, 0), green lines = (0, max G, 0).
    Stack: red lines = max in the red channel and 0 in the green channel, green lines the
    other way round (and 0 in brightfield too if include_bf). Shape and dtype are preserved.
    """
    raw = tifffile.imread(path)
    arr = np.ascontiguousarray(np.squeeze(raw))
    channels_first = arr.shape[0] == 3

    def draw(img, key, color):
        H, W = img.shape[:2]
        a, b = lines[key]
        if key in ("top", "bottom"):
            p1, p2 = (0, b), (W - 1, a * (W - 1) + b)
        else:
            p1, p2 = (b, 0), (a * (H - 1) + b, H - 1)
        p1 = (int(round(p1[0])), int(round(p1[1])))
        p2 = (int(round(p2[0])), int(round(p2[1])))
        cv2.line(img, p1, p2, color, thickness=int(widths[key]), lineType=cv2.LINE_8)

    def peak(ch):
        """Brightest value in a channel (at least 1), as a plain Python number."""
        v = ch.max()
        v = v.item() if hasattr(v, "item") else v
        return v if v > 0 else 1

    if composite:
        if channels_first:
            arr = np.ascontiguousarray(np.moveaxis(arr, 0, -1))
        r_max, g_max = peak(arr[..., 0]), peak(arr[..., 1])
        colour = {"red": (r_max, 0, 0), "green": (0, g_max, 0)}
        for key in ("top", "bottom", "left", "right"):
            if key in lines:
                draw(arr, key, colour[color_of[key]])
        if channels_first:
            arr = np.moveaxis(arr, -1, 0)
    else:
        bf_i, red_i, green_i = order

        def get(i):
            return np.ascontiguousarray(arr[i] if channels_first else arr[..., i])

        def put(i, ch):
            if channels_first:
                arr[i] = ch
            else:
                arr[..., i] = ch

        red_ch, green_ch = get(red_i), get(green_i)
        r_max, g_max = peak(red_ch), peak(green_ch)
        bf_ch = get(bf_i) if include_bf else None
        for key in lines:
            if color_of[key] == "red":
                draw(red_ch, key, r_max)
                draw(green_ch, key, 0)
            else:
                draw(green_ch, key, g_max)
                draw(red_ch, key, 0)
            if bf_ch is not None:
                draw(bf_ch, key, 0)
        put(red_i, red_ch)
        put(green_i, green_ch)
        if bf_ch is not None:
            put(bf_i, bf_ch)

    tifffile.imwrite(out_path, np.ascontiguousarray(arr).reshape(raw.shape),
                     photometric="minisblack" if channels_first else "rgb")


save_blacked_out_tiff = save_alignment_tiff   # old name, kept so older code still works


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Confidence reports
# --------------------------------------------------------------------------
LINE_ORDER = ("top", "bottom", "left", "right")

# Line colours for every way round the image can be entered (rotatedN = turned clockwise by N).
LAYOUT_COLORS = {
    "standard": dict(top="red", left="red", bottom="green", right="green"),
    "rotated180": dict(top="green", left="green", bottom="red", right="red"),
    "rotated90": dict(top="red", left="green", bottom="green", right="red"),
    "rotated270": dict(top="green", left="red", bottom="red", right="green"),
}
SIDEWAYS_MARGIN = 1.15     # whole-box fit only: how much better a sideways layout must score


def box_size_for(args, layout):
    """(width, height) of the box as it lies in the image: swapped for the sideways layouts."""
    w, h = args.box_size
    return (h, w) if layout in ("rotated90", "rotated270") else (w, h)


def _angle(a):
    return float(np.rad2deg(np.arctan(a)))


def line_facts(full, status, res, color_of, d, H, W):
    """Per-line facts (kind, signal strength, tilt, position) for the report."""
    lines = {}
    for k in LINE_ORDER:
        r = res[k]
        st = status.get(k, "NOT DETECTED")
        kind = "detected" if st == "detected" else (
            "predicted" if st.startswith("PREDICTED") else "not found")
        row = dict(key=k, color=color_of[k], kind=kind,
                   note="" if kind == "detected" else st,
                   z=float(r["z"]),
                   n_vis=int(r["n_vis"]) if kind == "detected" else None,
                   n_blocks=int(r["n_blocks"]), method=r["method"],
                   tilt=None, pos=None)
        if k in full:
            a, b = full[k]
            row["tilt"] = _angle(a)
            mid = (W if k in ("top", "bottom") else H) * d / 2.0
            row["pos"] = float(a * mid + b)
        lines[k] = row
    return lines


def geometry_checks(lines, box_size):
    """Consistency of the DETECTED lines only (predicted lines copy their partner)."""
    det = {k: v for k, v in lines.items() if v["kind"] == "detected"}
    hs = [v["tilt"] for k, v in det.items() if k in ("top", "bottom")]
    vs = [v["tilt"] for k, v in det.items() if k in ("left", "right")]
    # A horizontal line tilted by +t pairs with a vertical line whose x = a*y + b has
    # angle -t, so the two angles should sum to ~0 when the lines are perpendicular.
    skew = float(np.mean(hs) + np.mean(vs)) if hs and vs else None
    par = []
    if "top" in det and "bottom" in det:
        par.append(abs(det["top"]["tilt"] - det["bottom"]["tilt"]))
    if "left" in det and "right" in det:
        par.append(abs(det["left"]["tilt"] - det["right"]["tilt"]))
    parallel = float(max(par)) if par else None
    box_w, box_h = box_size
    width = height = dev_w = dev_h = None
    basis_w = basis_h = "n/a (a line is missing)"

    def basis(k1, k2):
        n = sum(lines[k]["kind"] == "predicted" for k in (k1, k2))
        return ("both lines detected" if n == 0 else
                "one line is predicted, so this number is partly assumed")

    if lines.get("left", {}).get("pos") is not None and lines.get("right", {}).get("pos") is not None:
        width = lines["right"]["pos"] - lines["left"]["pos"]
        dev_w = 100.0 * (width - box_w) / box_w
        basis_w = basis("left", "right")
    if lines.get("top", {}).get("pos") is not None and lines.get("bottom", {}).get("pos") is not None:
        height = lines["bottom"]["pos"] - lines["top"]["pos"]
        dev_h = 100.0 * (height - box_h) / box_h
        basis_h = basis("top", "bottom")
    return dict(skew=skew, parallel=parallel, width=width, height=height,
                dev_w=dev_w, dev_h=dev_h, basis_w=basis_w, basis_h=basis_h)


def rate_confidence(lines, geo, z_min, failure, layout_ambiguous, extra=None):
    """Return (rating, reasons). Rating is HIGH / MEDIUM / LOW / FAILED."""
    if failure:
        return "FAILED", [failure]
    reasons, level = [], 0

    def bump(lv, why):
        nonlocal level
        level = max(level, lv)
        reasons.append(why)

    det = [v for v in lines.values() if v["kind"] == "detected"]
    pred = [v for v in lines.values() if v["kind"] == "predicted"]
    if len(pred) >= 2:
        bump(2, f"{len(pred)} of 4 lines were predicted, not seen "
                f"({', '.join(v['key'] for v in pred)}).")
    elif len(pred) == 1:
        bump(1, f"The {pred[0]['key']} line was predicted from the opposite line, not seen.")
    for v in pred:
        if "no visible stretches" in v["note"]:
            reasons.append(f"The predicted {v['key']} line has no visible stretch confirming "
                           "its position.")
    if det:
        weakest = min(det, key=lambda v: v["z"])
        if weakest["z"] < 1.5 * z_min:
            bump(2, f"The {weakest['key']} line only just cleared the detection cutoff "
                    f"(peak {weakest['z']:.0f} vs cutoff {z_min:.0f}).")
        elif weakest["z"] < 2.5 * z_min:
            bump(1, f"The {weakest['key']} line is moderately weak "
                    f"(peak {weakest['z']:.0f}; strong lines are 2.5x the cutoff or more).")
        sparse = min(det, key=lambda v: v["n_vis"] / v["n_blocks"])
        frac = sparse["n_vis"] / sparse["n_blocks"]
        if frac < 0.2:
            bump(2, f"The {sparse['key']} line was visible in only "
                    f"{sparse['n_vis']}/{sparse['n_blocks']} blocks.")
        elif frac < 0.5:
            bump(1, f"The {sparse['key']} line was visible in only "
                    f"{sparse['n_vis']}/{sparse['n_blocks']} blocks (most of it is inferred).")
    if geo["skew"] is not None:
        if abs(geo["skew"]) > 2.0:
            bump(2, f"Horizontal and vertical lines are {abs(geo['skew']):.2f} deg away from "
                    "perpendicular.")
        elif abs(geo["skew"]) > 1.0:
            bump(1, f"Horizontal and vertical lines are {abs(geo['skew']):.2f} deg away from "
                    "perpendicular.")
    if geo["parallel"] is not None:
        if geo["parallel"] > 1.5:
            bump(2, f"Opposite lines differ in tilt by {geo['parallel']:.2f} deg.")
        elif geo["parallel"] > 0.75:
            bump(1, f"Opposite lines differ in tilt by {geo['parallel']:.2f} deg.")
    if layout_ambiguous:
        bump(1, "Automatic layout choice was not clear-cut (another layout scored similarly).")
    if extra and extra.get("force_low"):
        bump(2, "The lines were found only with weak evidence after extra cleaning "
                "(see the detection source section).")
    if extra and extra.get("xcheck"):
        worst = max(extra["xcheck"].items(), key=lambda kv: abs(kv[1]))
        if abs(worst[1]) > 20:
            bump(2, f"The separated layers and the merged image disagree by {abs(worst[1]):.0f} px "
                    f"on the {worst[0]} line.")
        elif abs(worst[1]) > 8:
            bump(1, f"The separated layers and the merged image disagree by {abs(worst[1]):.0f} px "
                    f"on the {worst[0]} line.")
    if level == 0:
        reasons = ["All four lines were detected directly with strong signal and the "
                   "geometry is consistent."]
    return ("HIGH", "MEDIUM", "LOW")[level], reasons


def line_width_for(color, args):
    """Black-out width in full-res pixels for a line of this colour (same rule as the TIFF)."""
    if color == "red" and args.red_width:
        return args.red_width
    if color == "green" and args.green_width:
        return args.green_width
    return args.line_width


def write_report(reports_dir, image_path, args, d, H, W, layout, layout_scores,
                 layout_ambiguous, color_of, res, full, status, failure, outputs, extra=None):
    """Write <name>_report.txt and update batch_summary.csv. Returns the rating."""
    lines = line_facts(full, status, res, color_of, d, H, W) if res else {}
    geo = geometry_checks(lines, box_size_for(args, layout)) if lines else dict(
        skew=None, parallel=None, width=None, height=None, dev_w=None, dev_h=None,
        basis_w="n/a", basis_h="n/a")
    if failure:  # the box can't be placed, so no spacing is reported
        geo.update(width=None, height=None, dev_w=None, dev_h=None,
                   basis_w="n/a (box not placed)", basis_h="n/a (box not placed)")
    rating, reasons = rate_confidence(lines, geo, args.z_min, failure, layout_ambiguous, extra)

    def f(x, fmt):
        return "n/a" if x is None else format(x, fmt)

    n_det = sum(v["kind"] == "detected" for v in lines.values())
    n_pred = sum(v["kind"] == "predicted" for v in lines.values())
    det_z = [v["z"] for v in lines.values() if v["kind"] == "detected"]
    det_frac = [v["n_vis"] / v["n_blocks"] for v in lines.values() if v["kind"] == "detected"]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    out = []
    out.append("CONFIDENCE REPORT")
    out.append("=" * 72)
    out.append(f"Sample:     {image_path.name}")
    out.append(f"Generated:  {now}")
    if W and H:
        out.append(f"Image size: {W * d} x {H * d} px (detection ran at 1/{d} scale)")
    out.append("")
    out.append(f"OVERALL: {rating}")
    out.append("Why:")
    for r in reasons:
        out.append(f"  - {r}")
    out.append("")
    if layout:
        if failure:
            out.append("Layout: not determined (no usable line pair was found, so no layout "
                       "could be confirmed)")
            out.append(f"  The table below shows the best-scoring layout ({layout}), which is "
                       "weak evidence only.")
        else:
            how = "chosen automatically" if args.layout == "auto" else "set by --layout"
            out.append(f"Layout: {layout} ({how})")
        if len(layout_scores) > 1:
            sc = ", ".join(f"{k} = {v:.0f}" for k, v in layout_scores.items())
            out.append(f"  Layout match scores (higher = lines stand out more): {sc}")
        out.append("")
    if extra:
        out.append("DETECTION SOURCE")
        if extra["source"] == "separated layers":
            out.append("  Separated red/green layers, mapped onto the merged image "
                       "(the coloured lines go on the merged image).")
        else:
            out.append("  Merged image" + (" (separated layers were available but not used)"
                                            if extra["layers_found"] else ""))
        if extra["layers_found"]:
            reg = extra.get("reg")
            if reg and reg["rms"] is not None:
                out.append(f"  Layer-to-image registration: {reg['n_in']} of {reg['n']} patches agree, "
                           f"fit error {reg['rms']:.1f} px.")
            if extra.get("k"):
                out.append(f"  Tissue glow cancelled: red layer minus {extra['k'][0]:.2f} x green, "
                           f"green layer minus {extra['k'][1]:.2f} x red.")
            if extra["layer_score"] is not None:
                out.append(f"  Line-strength score: merged image = {extra['comp_score']:.0f}, "
                           f"separated layers = {extra['layer_score']:.0f}.")
            if extra["xcheck"]:
                out.append("  Cross-check, layers minus merged-image detection (px, where both saw "
                           "the line): " + ", ".join(f"{k} {v:+.1f}" for k, v in extra["xcheck"].items()))
        for n in extra["notes"]:
            out.append(f"  Note: {n}")
        if extra.get("prog"):
            out.append("  Progressive search (clear lines are looked for at every cleaning stage first; "
                       "a box from weak combined evidence is only the last resort):")
            for lv, nm, txt, res_ in extra["prog"]["rows"]:
                out.append(f"    stage {lv}: {nm}: {txt} -> {res_}".replace(":  ->", " ->"))
        out.append("")
    if lines:
        out.append("LINES")
        out.append(f"  {'line':7s} {'colour':6s} {'result':10s} {'peak':>6s} {'tilt (deg)':>11s} "
                   f"{'position (px)':>14s} {'visible blocks':>15s}")
        for k in LINE_ORDER:
            v = lines[k]
            vis = f"{v['n_vis']}/{v['n_blocks']}" if v["n_vis"] is not None else "-"
            out.append(f"  {k:7s} {v['color']:6s} {v['kind']:10s} {v['z']:6.0f} "
                       f"{f(v['tilt'], '+.2f'):>11s} {f(v['pos'], '.0f'):>14s} {vis:>15s}")
        out.append(f"  (peak = how strongly the line stands out from its surroundings; the "
                   f"detection cutoff is {args.z_min:.0f}.")
        out.append("   position = where the line crosses the middle of the image.)")
        for k in LINE_ORDER:
            if lines[k]["note"]:
                out.append(f"  {k}: {lines[k]['note']}")
        out.append("")
        out.append("LINE SPACING (in full-resolution pixels, measured across the middle of the image)")

        def edge_extra(k1, k2):
            # outside edge to outside edge = centre spacing + half of each line's painted width
            return (line_width_for(color_of[k1], args) + line_width_for(color_of[k2], args)) / 2.0

        def spacing_lines(label, val, k1, k2, basis_txt):
            out.append(f"  {label}")
            out.append(f"    centre to centre:   {f(val, '.0f')} px   [{basis_txt}]")
            if val is not None:
                out.append(f"    outside edges:      {val + edge_extra(k1, k2):.0f} px   "
                           f"(adds half of each line's {line_width_for(color_of[k1], args):.0f} / "
                           f"{line_width_for(color_of[k2], args):.0f} px line width; approximate)")

        spacing_lines("Horizontal direction (left line to right line):",
                      geo["width"], "left", "right", geo["basis_w"])
        spacing_lines("Vertical direction (top line to bottom line):",
                      geo["height"], "top", "bottom", geo["basis_h"])
        ref_w, ref_h = box_size_for(args, layout)
        out.append(f"  Reference size from the example image: {ref_w:.0f} x "
                   f"{ref_h:.0f} px; this sample is off by "
                   f"{f(geo['dev_w'], '+.1f')} % (horizontal) and {f(geo['dev_h'], '+.1f')} % (vertical).")
        out.append("  The reference is shown for information only and does not affect the rating")
        out.append("  until the physical size (microns per pixel) has been confirmed. When a line is")
        out.append("  predicted, its spacing is built from that reference, so it will match it closely.")
        out.append("  Lines are slightly tilted, so spacing differs by a few px along their length.")
        out.append("")
        out.append("GEOMETRY CHECKS (detected lines only)")
        out.append(f"  Non-perpendicularity (horizontal vs vertical): {f(geo['skew'], '+.2f')} deg"
                   "   [0 is perfect]")
        out.append(f"  Opposite lines' tilt difference:               {f(geo['parallel'], '.2f')} deg"
                   "   [0 is perfect]")
        out.append("")
    if outputs:
        out.append("OUTPUT FILES")
        for o in outputs:
            out.append(f"  {o}")
        out.append("")
    out.append("HOW TO READ THIS")
    out.append("  HIGH    all four lines detected directly, strong signal, consistent geometry.")
    out.append("  MEDIUM  usable, but one line is predicted/weak or geometry is slightly off:")
    out.append("          check the debug overlay (composites_and_debug/<name>_debug_lines.png).")
    out.append("  LOW     two or more lines are predicted/weak, or geometry is clearly off:")
    out.append("          check every line before using this result.")
    out.append("  FAILED  no usable line pair was found; no Results file was written.")
    out.append("  The rating measures how much direct evidence supports the lines. It is not a")
    out.append("  measured accuracy: there is no hand-marked ground truth to compare against.")
    text = "\n".join(out) + "\n"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / f"{image_path.stem}_report.txt").write_text(text)

    row = dict(
        sample=image_path.name, confidence=rating,
        layout=("undetermined" if failure else (layout or "")),
        lines_detected=n_det, lines_predicted=n_pred,
        weakest_detected_peak=f(min(det_z) if det_z else None, ".0f"),
        min_visible_fraction=f(min(det_frac) if det_frac else None, ".2f"),
        non_perpendicular_deg=f(geo["skew"], "+.2f"),
        tilt_difference_deg=f(geo["parallel"], ".2f"),
        horizontal_spacing_px=f(geo["width"], ".0f"), vertical_spacing_px=f(geo["height"], ".0f"),
        spacing_basis=("n/a" if geo["width"] is None and geo["height"] is None else
                       "both pairs detected" if "both lines detected" == geo["basis_w"] == geo["basis_h"]
                       else "includes predicted line"),
        detection_source=(extra["source"] if extra else "merged image"),
        main_reason=reasons[0] if reasons else "", generated=now)
    csv_path = reports_dir / "batch_summary.csv"
    rows = {}
    if csv_path.exists():
        with open(csv_path, newline="") as fh:
            for r in csv.DictReader(fh):
                rows[r["sample"]] = r
    rows[row["sample"]] = row
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        w.writeheader()
        for k in sorted(rows):
            w.writerow({c: rows[k].get(c, "") for c in row.keys()})
    return rating


# --------------------------------------------------------------------------
# Detection core (works on any pair of red / green line-likelihood maps)
# --------------------------------------------------------------------------
SPACING_GATE = 0.05   # a detected pair whose spacing is >5% off the expected box size is questioned


def is_flank_echo(L, r, other, reach=10):
    """True if line `r`, found in ridge map L, is only the side of the other colour's line.

    A strong red line darkens the "green minus red" signal along its middle, which leaves two
    false green ridges, one on each side of it (and the same with the colours swapped). So `r`
    is an echo when it lies just beside `other` and has a twin at the mirrored position.
    For vertical lines pass L.T."""
    H, W = L.shape
    xc = W / 2.0
    pos, mid = r["a"] * xc + r["b"], other["a"] * xc + other["b"]
    off = pos - mid
    if not 2 <= abs(off) <= reach or abs(r["a"] - other["a"]) > 0.01:
        return False
    r0, r1 = max(0, int(mid) - 150), min(H, int(mid) + 150)
    sub = L[r0:r1].astype(np.float32)
    sub = np.minimum(sub, np.percentile(sub, 99))
    s, m = _shear(sub, np.ones_like(sub), other["a"], xc)
    prof = s.sum(1) / np.maximum(m.sum(1), 1)

    def height(y):
        k = int(round(y - r0))
        return prof[max(k - 1, 0):k + 2].max() if 0 <= k < len(prof) else 0.0
    base = float(np.median(prof))
    return bool(height(mid - off) - base >= 0.5 * (height(pos) - base) > 0)


def detect_lines(args, Lr, Lg, H, W, d):
    """Layout choice, line search, detection and prediction on one pair of ridge maps.

    Returns a dict: layout, layout_scores, layout_ambiguous, color_of, src, res, full,
    status and failure (None, or a message when no usable line pair was found).
    `full` holds the lines in full-resolution pixels of the image the maps came from."""
    bh, bw = int(args.band * H), int(args.band * W)
    kw = dict(max_tilt=args.max_tilt_deg, step=args.tilt_step,
              n_blocks=args.blocks, tol=args.tol)

    ridge = dict(red=Lr, green=Lg)
    found = {}      # (side, colour) -> line; the layouts share these, so each is searched once

    def search(key, color):
        if (key, color) not in found:
            L = ridge[color]
            if key in ("top", "bottom"):
                r = find_line(L, *((0, bh) if key == "top" else (H - bh, H)), **kw)
            else:
                r = find_line(L.T, *((0, bw) if key == "left" else (W - bw, W)), **kw)
            if r["z"] > 400:         # absurdly high values come from a flat, empty map
                r["z"] = 0.0
            found[key, color] = r
        return found[key, color]

    if args.layout == "auto":        # drop false lines that are only the edges of a real one
        for key in LINE_ORDER:
            pair = {col: search(key, col) for col in ridge}
            if min(r["z"] for r in pair.values()) >= args.z_min:
                echo = [col for col, oth in (("red", "green"), ("green", "red"))
                        if is_flank_echo(ridge[col] if key in ("top", "bottom") else ridge[col].T,
                                         pair[col], pair[oth])]
                if len(echo) == 1:
                    pair[echo[0]]["z"] = 0.0

    def strength(key, color):        # capped so one very bright line cannot decide it alone
        return min(search(key, color)["z"], 100.0)

    candidates = list(LAYOUT_COLORS) if args.layout == "auto" else [args.layout]
    # A layout's score is the summed peak strength of its four lines.
    layout_scores = {lay: float(sum(strength(k, col) for k, col in LAYOUT_COLORS[lay].items()))
                     for lay in candidates}
    layout = max(layout_scores, key=layout_scores.get)
    color_of = dict(LAYOUT_COLORS[layout])
    src = {k: ridge[color_of[k]] for k in LINE_ORDER}
    res = {k: dict(search(k, color_of[k])) for k in LINE_ORDER}
    # Clear-cut or not: compare with each other layout on the sides where the colours differ
    # (a quarter turn shares two of its four lines, which say nothing about which one is right).
    layout_ambiguous = False
    for lay in candidates:
        diff = [k for k in LINE_ORDER if LAYOUT_COLORS[lay][k] != color_of[k]]
        if diff and (sum(strength(k, LAYOUT_COLORS[lay][k]) for k in diff)
                     >= 0.7 * sum(strength(k, color_of[k]) for k in diff)):
            layout_ambiguous = True
    det = dict(layout=layout, layout_scores=layout_scores, layout_ambiguous=layout_ambiguous,
               color_of=color_of, src=src, res=res, full={}, status={}, failure=None)

    full, status = det["full"], det["status"]
    for key, r in res.items():
        detected = r["z"] >= args.z_min
        status[key] = "detected" if detected else "NOT DETECTED"
        if detected:
            full[key] = to_full_res(r["a"], r["b"], d)

    # Sanity gate: when both lines of a pair were "detected" but their spacing is far from the
    # expected box size, the one with (almost) no visible stretches is probably a tissue edge or
    # a glow, not the real line. Discard it so it is predicted from the other line instead.
    box_w, box_h = box_size_for(args, layout)
    demoted = {}
    for lo_k, hi_k, size in (("top", "bottom", box_h), ("left", "right", box_w)):
        if lo_k in full and hi_k in full:
            sp = (line_mid(hi_k, full[hi_k], W * d, H * d) - line_mid(lo_k, full[lo_k], W * d, H * d))
            off = (sp - size) / size
            if abs(off) > SPACING_GATE:
                v = {lo_k: res[lo_k]["n_vis"], hi_k: res[hi_k]["n_vis"]}
                bad = min(v, key=lambda k: (v[k], res[k]["z"]))
                good = lo_k if bad == hi_k else hi_k
                # only when the discarded line has almost no visible stretches and the other
                # one clearly does
                if v[bad] < 0.2 * args.blocks and v[good] >= 0.2 * args.blocks:
                    del full[bad]
                    status[bad] = "NOT DETECTED"
                    demoted[bad] = (f"a line found by the whole-width search only ({v[bad]} visible "
                                    f"stretches) was {100 * off:+.0f}% off the expected spacing and "
                                    "was discarded")
    det["demoted"] = demoted

    # Predict undetected lines from their detected opposite (same tilt, known spacing)
    for lo_k, hi_k, size in (("top", "bottom", box_h), ("left", "right", box_w)):
        if lo_k in full and hi_k in full:
            continue
        if lo_k not in full and hi_k not in full:
            det["failure"] = (f"Neither the {lo_k} nor the {hi_k} line was detected "
                              f"(best peaks {res[lo_k]['z']:.0f} and {res[hi_k]['z']:.0f}, cutoff "
                              f"{args.z_min:.0f}); the box cannot be placed. The lines may be "
                              "hidden by tissue, out of frame, or invisible in this image.")
            return det
        if lo_k not in full:
            a, b = full[hi_k]
            full[lo_k] = (a, b - size)
            status[lo_k] = f"PREDICTED from {hi_k} line (+/- {size:.0f}px box size)"
        else:
            a, b = full[lo_k]
            full[hi_k] = (a, b + size)
            status[hi_k] = f"PREDICTED from {lo_k} line (+/- {size:.0f}px box size)"

    # Predicted lines: use any stretch that IS visible to correct the position
    # (slope stays parallel to the opposite line; only the offset is adjusted).
    c = (d - 1) / 2.0
    for key in ("top", "bottom", "left", "right"):
        if not status[key].startswith("PREDICTED"):
            continue
        a, b_full = full[key]
        b_ds = (b_full - c * (1.0 - a)) / d
        Lk = src[key].T if key in ("left", "right") else src[key]
        off, n_sup = anchored_offset(Lk, a, b_ds, args.blocks)
        if n_sup:
            full[key] = (a, b_full + off * d)
            status[key] += (f"; position corrected by {off * d:+.1f}px using "
                            f"{n_sup} visible stretches")
        else:
            status[key] += "; no visible stretches found to confirm it"
        if key in demoted:
            status[key] += "; NOTE: " + demoted[key]
    return det


# --------------------------------------------------------------------------
# Separated colour layers: loading, tissue-glow cancelling, registration, mapping
# --------------------------------------------------------------------------
def find_layer_files(channels_dir, stem):
    """Return (red_path, green_path) for this sample, or None. Files must start with the
    sample ID (letters+digits at the start of the image name, e.g. D3314) and contain
    'red' / 'green' in their name."""
    if channels_dir is None or not channels_dir.is_dir():
        return None
    m = re.match(r"([A-Za-z]+\d+)", stem)
    if not m:
        return None
    sid = m.group(1).lower()
    red = green = None
    for f in sorted(channels_dir.iterdir()):
        n = f.name.lower()
        if f.suffix.lower() not in (".tif", ".tiff") or not n.startswith(sid) or n.startswith("."):
            continue
        if "red" in n:
            red = f
        elif "green" in n:
            green = f
    return (red, green) if red and green else None


def _planes(path):
    a = np.squeeze(tifffile.imread(str(path)))
    if a.ndim == 2:
        return [a]
    if a.shape[0] == 3 and a.shape[-1] != 3:
        return [a[i] for i in range(3)]
    return [a[..., i] for i in range(a.shape[-1])]


def load_layer_plane(path, d):
    """The signal plane of a separated colour layer (the plane with the most light in it)."""
    pl = _planes(path)
    best = max(pl, key=lambda x: float(x[::16, ::16].mean()))
    return downscale_img(best, d)


def load_composite_planes(path, d):
    pl = _planes(path)
    return downscale_img(pl[0], d), downscale_img(pl[1], d)


def unmix_layers(R, G):
    """Cancel tissue glow: it shows in both colours while a line shows in only one.
    Returns (red', green', k_red, k_green, notes)."""
    notes = []
    m = (R > np.percentile(R, 50)) & (G > np.percentile(G, 50))
    if m.sum() < 1000:
        return R, G, 0.0, 0.0, ["too little overlapping signal to fit the tissue glow; raw layers used"]
    cv = np.cov(R[m].astype(np.float64), G[m].astype(np.float64))
    kr = max(float(cv[0, 1] / cv[1, 1]), 0.0)
    kg = max(float(cv[0, 1] / cv[0, 0]), 0.0)
    Ru = np.clip(R - kr * G, 0, None).astype(np.float32)
    Gu = np.clip(G - kg * R, 0, None).astype(np.float32)
    if (Ru > 1).mean() < 0.05:   # a map that is almost all zero carries no information
        Ru, kr = R, 0.0
        notes.append("red layer left raw (cancelling removed almost everything)")
    if (Gu > 1).mean() < 0.05:
        Gu, kg = G, 0.0
        notes.append("green layer left raw (cancelling removed almost everything)")
    return Ru, Gu, kr, kg, notes


def _hp(x, s=8):
    return x - cv2.GaussianBlur(x, (0, 0), s)


def phase_shift(a, b):
    """Shift (dx, dy) such that b(p) ~ a(p - shift), and a confidence value."""
    wnd = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(_hp(a), _hp(b), wnd)
    return dx, dy, resp


def estimate_affine(pairs, d, patch=256, grid=7, min_resp=0.15):
    """Register layer planes to merged-image planes. `pairs` = [(merged_plane, layer_plane)]
    at 1/d scale. The shift is measured on a grid of patches, then a shift + stretch
    (affine) model is fitted robustly. Returns dict(A, rms, n_in, n); A maps FULL-RES layer
    (x, y) to FULL-RES merged-image (x, y) (None if there were too few usable patches)."""
    pts = []
    for comp, lay in pairs:
        H = min(comp.shape[0], lay.shape[0])
        W = min(comp.shape[1], lay.shape[1])
        comp = comp[:H, :W].astype(np.float32)
        lay = lay[:H, :W].astype(np.float32)
        for cy in np.linspace(patch // 2, H - patch // 2, grid).astype(int):
            for cx in np.linspace(patch // 2, W - patch // 2, grid).astype(int):
                sl = (slice(cy - patch // 2, cy + patch // 2), slice(cx - patch // 2, cx + patch // 2))
                a, b = comp[sl], lay[sl]
                if a.std() < 1e-3 or b.std() < 1e-3:
                    continue
                dx, dy, resp = phase_shift(a, b)
                if resp >= min_resp and abs(dx) < patch / 4 and abs(dy) < patch / 4:
                    pts.append((cx, cy, dx, dy, resp))
    if len(pts) < 8:
        return dict(A=None, rms=None, n_in=len(pts), n=len(pts))
    P = np.array(pts, float)
    X = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    tx, ty = P[:, 0] - P[:, 2], P[:, 1] - P[:, 3]        # merged-image position (downscaled px)
    keep = np.ones(len(P), bool)
    for _ in range(6):
        w = np.sqrt(P[keep, 4])[:, None]
        cxf = np.linalg.lstsq(X[keep] * w, tx[keep] * w[:, 0], rcond=None)[0]
        cyf = np.linalg.lstsq(X[keep] * w, ty[keep] * w[:, 0], rcond=None)[0]
        r = np.hypot(X @ cxf - tx, X @ cyf - ty)
        new = r < max(0.35, 2.5 * np.median(r[keep]))
        if new.sum() < 8 or (new == keep).all():
            break
        keep = new
    rms = float(np.sqrt(np.mean(r[keep] ** 2))) * d
    c = (d - 1) / 2.0
    M = np.eye(3)
    M[:2] = np.vstack([cxf, cyf])
    to_ds = np.array([[1 / d, 0, -c / d], [0, 1 / d, -c / d], [0, 0, 1]])
    to_full = np.array([[d, 0, c], [0, d, c], [0, 0, 1]])
    return dict(A=(to_full @ M @ to_ds)[:2], rms=rms, n_in=int(keep.sum()), n=len(P))


def _map_pt(A, x, y):
    return A[0, 0] * x + A[0, 1] * y + A[0, 2], A[1, 0] * x + A[1, 1] * y + A[1, 2]


def map_line(key, ab, A, wf, hf):
    """Map a line (a, b) from layer full-res coordinates onto the merged image."""
    a, b = ab
    if key in ("top", "bottom"):                      # y = a*x + b
        (X1, Y1), (X2, Y2) = [_map_pt(A, x, a * x + b) for x in (0.05 * wf, 0.95 * wf)]
        a2 = (Y2 - Y1) / (X2 - X1)
        return a2, Y1 - a2 * X1
    (X1, Y1), (X2, Y2) = [_map_pt(A, a * y + b, y) for y in (0.05 * hf, 0.95 * hf)]
    a2 = (X2 - X1) / (Y2 - Y1)                        # x = a*y + b
    return a2, X1 - a2 * Y1


def map_points(key, pts, A, d):
    """Map visible-stretch points (u along the line, v across, z) to merged 1/d coordinates."""
    out = []
    c = (d - 1) / 2.0
    for u, v, z in pts:
        x, y = (u, v) if key in ("top", "bottom") else (v, u)
        X, Y = _map_pt(A, x * d + c, y * d + c)
        X, Y = (X - c) / d, (Y - c) / d
        out.append((X, Y, z) if key in ("top", "bottom") else (Y, X, z))
    return np.array(out, float).reshape(-1, 3)


def line_mid(key, ab, wf, hf):
    """Where a line crosses the middle of the image (full-res px)."""
    a, b = ab
    return a * (wf if key in ("top", "bottom") else hf) / 2.0 + b


def try_layers(args, image_path, layer_files, d, comp_det, H, W):
    """Detect on the separated layers and map the result onto the merged image.
    Returns (detection to use, extra info for the report)."""
    extra = dict(source="merged image", notes=[], xcheck={}, reg=None, k=None,
                 comp_score=None, layer_score=None, layers_found=True)
    comp_score = max(comp_det["layout_scores"].values())
    extra["comp_score"] = comp_score
    Rl = load_layer_plane(layer_files[0], d)
    Gl = load_layer_plane(layer_files[1], d)
    Rc, Gc = load_composite_planes(image_path, d)
    reg = estimate_affine([(Rc, Rl), (Gc, Gl)], d)
    extra["reg"] = reg
    A = reg["A"]
    ok = (A is not None and reg["n_in"] >= 12 and reg["rms"] <= 3.0
          and abs(A[0, 0] - 1) < 0.02 and abs(A[1, 1] - 1) < 0.02
          and abs(A[0, 1]) < 0.02 and abs(A[1, 0]) < 0.02)
    if not ok:
        extra["notes"].append("The layers could not be registered to the merged image reliably "
                              f"({reg['n_in']} agreeing patches, fit error "
                              f"{'n/a' if reg['rms'] is None else format(reg['rms'], '.1f')} px), "
                              "so the merged image was used.")
        return comp_det, extra
    Ru, Gu, kr, kg, notes = unmix_layers(Rl, Gl)
    extra["k"] = (kr, kg)
    extra["notes"] += notes
    Hl, Wl = Rl.shape
    Lr = ridge_response(Ru, args.red_sigma, args.bg_sigma)
    Lg = ridge_response(Gu, args.green_sigma, args.bg_sigma)
    ldet = detect_lines(args, Lr, Lg, Hl, Wl, d)
    layer_score = max(ldet["layout_scores"].values())
    extra["layer_score"] = layer_score
    if ldet["failure"]:
        extra["notes"].append("The separated layers did not give a usable line pair either "
                              "(" + ldet["failure"].split(";")[0] + ").")
        return comp_det, extra
    if not comp_det["failure"] and layer_score < comp_score:
        extra["notes"].append("The merged image showed the lines more clearly than the layers, "
                              "so the merged image was used.")
        return comp_det, extra

    # Use the layers: map their lines onto the merged image
    wf, hf = Wl * d, Hl * d
    full = {k: map_line(k, ab, A, wf, hf) for k, ab in ldet["full"].items()}
    res = {}
    for k, r in ldet["res"].items():
        r2 = dict(r)
        r2["pts"] = map_points(k, r["pts"], A, d) if len(r["pts"]) else r["pts"]
        res[k] = r2
    # cross-check against the merged image's own detection (only where both saw the line)
    if not comp_det["failure"] and comp_det["layout"] == ldet["layout"]:
        for k in LINE_ORDER:
            if comp_det["status"].get(k) == "detected" and ldet["status"].get(k) == "detected":
                extra["xcheck"][k] = (line_mid(k, full[k], W * d, H * d)
                                      - line_mid(k, comp_det["full"][k], W * d, H * d))
    elif not comp_det["failure"]:
        extra["notes"].append("The merged image chose a different layout from the layers, so no "
                              "line-by-line cross-check was possible.")
    extra["source"] = "separated layers"
    return dict(ldet, full=full, res=res), extra


# --------------------------------------------------------------------------
# Progressive cleaning: last-resort search for images where the normal search fails
# --------------------------------------------------------------------------
CLEAN_LEVELS = [
    "raw channels (no cleaning)",
    "broad colour wash removed",
    "wash and haze floor removed",
    "+ red/green cross-talk cancelled",
    "+ tissue fibres/edges dimmed (moderate, from the black-and-white image)",
    "+ tissue fibres/edges dimmed (strong)",
    "+ remaining glow matched to the black-and-white image and removed",
]


def _g(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def _wash_removed(x, big):
    return np.clip(x - _g(x, big), 0, None)


def _haze_removed(x, big):
    """Remove the broad wash AND the haze floor (running minimum), padded to avoid edge effects."""
    p = int(big * 2)
    xp = cv2.copyMakeBorder(x, p, p, p, p, cv2.BORDER_REFLECT101)
    k = int(big) | 1
    floor = _g(cv2.erode(xp, np.ones((k, k), np.uint8)), big / 2)
    y = np.clip(xp - floor, 0, None)
    y = np.clip(y - _g(y, big), 0, None)
    y = np.ascontiguousarray(y[p:-p, p:-p])
    return y / (np.percentile(y, 99.5) + 1e-6)


def _structure_mask(grey, d, lo_pct=70, hi_pct=92):
    """Soft 0..1 mask of tissue fibres, edges and texture in the black-and-white image."""
    x = grey.astype(np.float32) / 255.0
    m = np.zeros_like(x)
    for s in (1.0, 2.0, 4.0):
        s = s * 4 / d
        gx = cv2.Sobel(_g(x, s), cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(_g(x, s), cv2.CV_32F, 0, 1)
        e = np.sqrt(gx ** 2 + gy ** 2)
        e = e / (np.percentile(e, 95) + 1e-6)
        t = np.sqrt(_g((x - _g(x, s)) ** 2, 2 * s))
        t = t / (np.percentile(t, 95) + 1e-6)
        m = np.maximum(m, np.clip(np.maximum(e, t), 0, 1))
    lo, hi = np.percentile(m, [lo_pct, hi_pct])
    m = np.clip((m - lo) / (hi - lo + 1e-6), 0, 1)       # only the strongest structure counts
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    return np.clip(_g(m, 1.5), 0, 1)


def _bf_features(grey, d):
    Bn = grey.astype(np.float32) / 255.0
    F = []
    for s0 in (1, 2, 4, 8, 16):
        s = s0 * 4 / d
        F.append(_g(Bn, s) - _g(Bn, 3 * s))
        gx = cv2.Sobel(_g(Bn, s), cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(_g(Bn, s), cv2.CV_32F, 0, 1)
        F.append(np.sqrt(gx ** 2 + gy ** 2))
        F.append(np.sqrt(_g((Bn - _g(Bn, s)) ** 2, 2 * s)))
    F.append(_g(Bn, 16 * 4 / d))
    F.append(np.ones_like(Bn))
    return F


def _tile_glow_fit(y, F, tile, iters=3):
    """Predict the glow in y from the black-and-white image's features, tile by tile.
    Thin lines are treated as outliers (robust weights), so they are not 'explained away'."""
    H, W = y.shape
    acc = np.zeros_like(y)
    wsum = np.zeros_like(y)
    win = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32) + 1e-3
    for y0 in range(0, max(H - tile // 2, 1), tile // 2):
        for x0 in range(0, max(W - tile // 2, 1), tile // 2):
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            if y1 - y0 < tile // 2 or x1 - x0 < tile // 2:
                continue
            A = np.stack([f[y0:y1, x0:x1].ravel() for f in F], 1)
            s = y[y0:y1, x0:x1].ravel()
            As, ss = A[::3], s[::3]
            w = np.ones(len(ss), np.float32)
            coef = np.zeros(A.shape[1], np.float32)
            for _ in range(iters):
                Aw = As * w[:, None]
                coef = np.linalg.solve(Aw.T @ As + 1e-2 * np.eye(As.shape[1]) * len(ss) * 1e-2,
                                       Aw.T @ ss)
                r = ss - As @ coef
                mad = np.median(np.abs(r)) * 1.4826 + 1e-6
                w = 1 / (1 + (np.abs(r) / (2 * mad)) ** 2)
            pred = (A @ coef).reshape(y1 - y0, x1 - x0)
            ww = win[:y1 - y0, :x1 - x0]
            acc[y0:y1, x0:x1] += pred * ww
            wsum[y0:y1, x0:x1] += ww
    return acc / np.maximum(wsum, 1e-6)


def _clean_level(level, R, G, grey, d):
    """Return the red and green planes after cleaning level `level` (0 = none)."""
    if level == 0:
        return R, G
    big = int(150 * 4 / d) | 1
    if level == 1:
        return _wash_removed(R, big), _wash_removed(G, big)
    Rc, Gc = _haze_removed(R, big), _haze_removed(G, big)
    if level == 2:
        return Rc, Gc
    Rc, Gc, _, _, _ = unmix_layers(Rc, Gc)
    Rc = Rc / (np.percentile(Rc, 99.5) + 1e-6)
    Gc = Gc / (np.percentile(Gc, 99.5) + 1e-6)
    if level == 3:
        return Rc, Gc
    if level in (4, 5):
        m = _structure_mask(grey, d)
        s = 0.6 if level == 4 else 0.9
        return Rc * (1 - s * m), Gc * (1 - s * m)
    F = _bf_features(grey, d)
    tile = int(400 * 4 / d)
    Rr = np.clip(Rc - _tile_glow_fit(Rc, F + [Gc], tile), 0, None)
    Gr = np.clip(Gc - _tile_glow_fit(Gc, F + [Rc], tile), 0, None)
    return Rr, Gr


# --------------------------------------------------------------------------
# Whole-box fit: the four lines are one rigid box of known size, so weak evidence from all
# four sides can be added up even when no single line is convincing by itself.
# --------------------------------------------------------------------------
BOX_RATIO_OK = 1.2     # accepted when the best box scores >= 1.2x the best 'wrong-size' box
BOX_RATIO_PER_STAGE = 0.03   # ...plus this much for every cleaning stage already tried


def compressed_ridge(plane, sigma, bg_sigma):
    """Ridge map after compressing the brightness range (arcsinh), so a faint line in dark glass
    is not drowned out by very bright tissue edges. This is not a cleaning step."""
    k = max(float(np.percentile(plane, 20)), 1.0)
    return ridge_response(np.arcsinh(plane / k), sigma, bg_sigma)


def _section_evidence(L, lo, hi, thetas, S=16, cap=6.0, base=61):
    """E[tilt, row]: for each tilt, the profile of every column-section is z-scored and the
    positive parts are summed, so a line visible in only a few sections still adds up."""
    H, W = L.shape
    xc = W / 2.0
    tmax = max(abs(thetas.min()), abs(thetas.max()))
    margin = int(np.ceil(W * np.tan(np.deg2rad(tmax)) / 2)) + 10
    r0, r1 = max(0, lo - margin), min(H, hi + margin)
    sub = L[r0:r1].astype(np.float32).copy()
    sub = np.minimum(sub, np.percentile(sub, 99))
    ones = np.ones_like(sub)
    h = sub.shape[0]
    cols = np.linspace(0, W, S + 1).astype(int)
    E = np.zeros((len(thetas), h), np.float32)
    for i, th in enumerate(thetas):
        s, mk = _shear(sub, ones, np.tan(np.deg2rad(th)), xc)
        num = np.stack([s[:, c0:c1].sum(1) for c0, c1 in zip(cols[:-1], cols[1:])])
        den = np.stack([mk[:, c0:c1].sum(1) for c0, c1 in zip(cols[:-1], cols[1:])])
        ok = den >= 0.9 * np.diff(cols)[:, None]
        prof = np.where(ok, num / np.maximum(den, 1), np.nan)
        for k in range(S):
            p = prof[k]
            v = ~np.isnan(p)
            if v.sum() < base * 2:
                continue
            pf = np.where(v, p, np.nanmedian(p))
            res = pf - median_filter(pf, size=base, mode="nearest")
            mad = np.median(np.abs(res[v] - np.median(res[v]))) * 1.4826 + 1e-9
            z = np.clip(res / mad, 0, cap)
            z[~v] = 0
            E[i] += z
    return E, r0


def _best_pair(E1, r0a, E2, r0b, lo1, hi1, spacing, tol):
    """For every tilt: best first-line row y0, with the second line near y0 + spacing (+/- tol)."""
    from scipy.ndimage import maximum_filter1d
    out = []
    for i in range(E1.shape[0]):
        e1 = E1[i].copy()
        rows1 = np.arange(len(e1)) + r0a
        e1[(rows1 < lo1) | (rows1 >= hi1)] = -1e9
        e2 = E2[i]
        e2m = maximum_filter1d(e2, size=2 * tol + 1, mode="constant", cval=-1e9)
        tgt = rows1 + spacing - r0b
        okk = (tgt >= 0) & (tgt < len(e2m)) & (e1 > -1e8)
        sc = np.full(len(e1), -1e9)
        sc[okk] = e1[okk] + e2m[tgt[okk]]
        j = int(np.argmax(sc))
        y1 = int(rows1[j])
        lo2, hi2 = y1 + spacing - tol - r0b, y1 + spacing + tol - r0b + 1
        lo2, hi2 = max(lo2, 0), min(hi2, len(e2))
        y2 = int(lo2 + np.argmax(e2[lo2:hi2]) + r0b) if hi2 > lo2 else y1 + spacing
        out.append((float(sc[j]), y1, y2))
    return out


def _box_solve(maps, H, W, size_scale=1.0, box=(7187.0, 7171.0), d=4, step=0.05, tmax=2.0, S=16):
    """maps = (top_map, bottom_map, left_map, right_map). Returns best box and its score."""
    thetas = np.arange(-tmax, tmax + 1e-9, step)
    bw, bh = box[0] / d * size_scale, box[1] / d * size_scale
    tolh, tolw = max(int(0.01 * bh), 2), max(int(0.01 * bw), 2)
    zt = (int(.03 * H), int(.18 * H))
    zb = (max(zt[0] + int(bh) - tolh - 5, 0), min(zt[1] + int(bh) + tolh + 5, H))
    zl = (int(.03 * W), int(.18 * W))
    zr = (max(zl[0] + int(bw) - tolw - 5, 0), min(zl[1] + int(bw) + tolw + 5, W))
    Lt, Lb, Ll, Lr_ = maps
    Et, rt = _section_evidence(Lt, *zt, thetas, S)
    Eb, rb = _section_evidence(Lb, *zb, thetas, S)
    El, rl = _section_evidence(Ll.T, *zl, thetas, S)
    Er, rr = _section_evidence(Lr_.T, *zr, thetas, S)
    Hh = _best_pair(Et, rt, Eb, rb, zt[0], zt[1], int(round(bh)), tolh)
    Vv = _best_pair(El, rl, Er, rr, zl[0], zl[1], int(round(bw)), tolw)
    best = None
    for i, (sh, _, _) in enumerate(Hh):
        for j, (sv, _, _) in enumerate(Vv):
            if abs(thetas[i] + thetas[j]) <= 0.5 and (best is None or sh + sv > best[0]):
                best = (sh + sv, i, j)
    if best is None:
        return None
    sc, i, j = best
    _, yt, yb = Hh[i]
    _, xl, xr = Vv[j]

    def support(E, r0, y, ti, lo, hi):
        row = E[ti]
        zone = row[max(lo - r0, 0):max(hi - r0, 1)]
        med = np.median(zone)
        mad = np.median(np.abs(zone - med)) * 1.4826 + 1e-6
        k = int(np.clip(y - r0, 0, len(row) - 1))
        return float((row[max(k - 3, 0):k + 4].max() - med) / mad)

    sup = dict(top=support(Et, rt, yt, i, *zt), bottom=support(Eb, rb, yb, i, *zb),
               left=support(El, rl, xl, j, *zl), right=support(Er, rr, xr, j, *zr))
    return dict(score=float(sc), th_h=float(thetas[i]), th_v=float(thetas[j]),
                top=yt, bottom=yb, left=xl, right=xr, support=sup)


def box_fit(args, Lr, Lg, H, W, d, layout):
    """Whole-box fit on compressed ridge maps for one layout. Returns dict(score, null, ratio,
    det) where det is shaped like detect_lines' result (lines are marked as box-fit)."""
    color_of = dict(LAYOUT_COLORS[layout])
    maps = tuple(Lr if color_of[k] == "red" else Lg for k in LINE_ORDER)
    box = box_size_for(args, layout)
    sol = _box_solve(maps, H, W, 1.0, box, d)
    if sol is None:
        return None
    # Null: the same fit with the wrong box size, so its 'far' lines land in empty interior
    nulls = [_box_solve(maps, H, W, sc, box, d) for sc in (0.55, 0.7)]
    null = max([n["score"] for n in nulls if n] or [1e-6])
    xc, yc = W / 2.0, H / 2.0
    res, full, status = {}, {}, {}
    mp = dict(top=maps[0], bottom=maps[1], left=maps[2], right=maps[3])
    for key in LINE_ORDER:
        vert = key in ("left", "right")
        t0 = float(np.tan(np.deg2rad(sol["th_v" if vert else "th_h"])))
        mid = yc if vert else xc
        a, b = t0, sol[key] - t0 * mid                  # position at the image centre
        zsup = sol["support"][key]
        pts, n_vis, method, note = np.zeros((0, 3)), 0, "whole-box fit", ""
        # Snap to the visible stretches: search a narrow band around the fitted line
        try:
            Lk = mp[key].T if vert else mp[key]
            ones = np.ones_like(Lk)
            sh, _ = _shear(Lk.astype(np.float32), ones, t0, mid)
            pos = int(round(sol[key]))
            r = find_line(sh, max(pos - 36, 0), min(pos + 37, sh.shape[0]), 0.4, 0.02,
                          args.blocks, args.tol)
            if r["method"] == "refined" and r["n_vis"] >= 8:
                a2, b2 = r["a"] + t0, r["b"] - t0 * mid
                shift_px = (a2 * mid + b2 - sol[key]) * d
                if abs(shift_px) <= 60:
                    a, b, n_vis, method = a2, b2, r["n_vis"], "whole-box fit + snapped"
                    p3 = r["pts"].copy()
                    p3[:, 1] += t0 * (p3[:, 0] - mid)
                    pts = p3
                    note = (f"; snapped {shift_px:+.0f}px onto {n_vis} visible stretches")
        except Exception:
            pass
        res[key] = dict(a=a, b=b, z=zsup, theta=0.0, n_vis=n_vis, n_blocks=args.blocks,
                        method=method, pts=pts)
        full[key] = to_full_res(a, b, d)
        status[key] = (f"PREDICTED by whole-box fit (side evidence z={zsup:.1f}){note}; "
                       "not seen as a clear line on its own")
    det = dict(layout=layout, layout_scores={layout: sol["score"]}, layout_ambiguous=False,
               color_of=color_of, src=dict(top=maps[0], bottom=maps[1], left=maps[2], right=maps[3]),
               res=res, full=full, status=status, failure=None)
    return dict(score=sol["score"], null=null, ratio=sol["score"] / max(null, 1e-6), det=det,
                sol=sol)


def _validate_detected(det, args, H, W, d):
    """Cleaned channels can produce strong but bogus lines (image edges, tissue borders), so a
    detection found in the progressive search must also be geometrically plausible."""
    full, status = det["full"], det["status"]
    why, ang = [], {}
    detected = [k for k in LINE_ORDER if status.get(k) == "detected"]
    for k in detected:
        pos = line_mid(k, full[k], W * d, H * d)
        frac = pos / ((H if k in ("top", "bottom") else W) * d)
        near = k in ("top", "left")
        if not ((0.03 <= frac <= 0.18) if near else (0.45 <= frac <= 0.99)):   # far line: spacing check does the rest
            why.append(f"{k} line at {100 * frac:.0f}% of the image is outside where a line can be")
        ang[k] = _angle(full[k][0])
        if abs(ang[k]) > 2.0:
            why.append(f"{k} line tilt {ang[k]:+.1f} deg is too large")
    hs = [ang[k] for k in detected if k in ("top", "bottom")]
    vs = [ang[k] for k in detected if k in ("left", "right")]
    if hs and vs and abs(np.mean(hs) + np.mean(vs)) > 1.0:
        why.append("horizontal and vertical lines are not perpendicular")
    for a_, b_ in (("top", "bottom"), ("left", "right")):
        if a_ in ang and b_ in ang and abs(ang[a_] - ang[b_]) > 0.75:
            why.append(f"{a_} and {b_} lines are not parallel")
    box_w, box_h = box_size_for(args, det["layout"])
    for lo_k, hi_k, size in (("top", "bottom", box_h), ("left", "right", box_w)):
        if lo_k in detected and hi_k in detected:
            sp = line_mid(hi_k, full[hi_k], W * d, H * d) - line_mid(lo_k, full[lo_k], W * d, H * d)
            if abs(sp - size) / size > 0.05:
                why.append(f"{lo_k}/{hi_k} spacing {sp:.0f} px is not near the expected {size:.0f}")
    return (not why), why


def progressive_detect(args, image_path, layer_files, d, H, W):
    """Search for the box without any user hints. Phase A: the normal per-line search on the
    raw channels, then on channels cleaned more and more; stops at the first clear result.
    Phase B (last resort only): whole-box fit on the combined weak evidence.
    Returns (det or None, info)."""
    info = dict(rows=[], level=None, weak=False, source="merged image", unconfirmed=None,
                ratio=None)
    arr = np.squeeze(tifffile.imread(str(image_path)))
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.moveaxis(arr, 0, -1)
    Rm, Gm, Bm = (downscale_img(arr[..., i], d) for i in range(3))
    del arr
    grey = Bm   # blue channel: the fluorescence barely reaches it, so it shows tissue shape only
    Rp = np.clip(Rm - (Gm + Bm) / 2, 0, None)
    Gp = np.clip(Gm - (Rm + Bm) / 2, 0, None)
    if layer_files:
        try:
            Rl = load_layer_plane(layer_files[0], d)
            Gl = load_layer_plane(layer_files[1], d)
            Rc, Gc = load_composite_planes(image_path, d)
            reg = estimate_affine([(Rc, Rl), (Gc, Gl)], d)
            A = reg["A"]
            if (A is not None and reg["n_in"] >= 12 and reg["rms"] <= 3.0
                    and abs(A[0, 0] - 1) < 0.02 and abs(A[1, 1] - 1) < 0.02
                    and abs(A[0, 1]) < 0.02 and abs(A[1, 0]) < 0.02):
                c = (d - 1) / 2.0
                to_full = np.array([[d, 0, c], [0, d, c], [0, 0, 1]])
                to_ds = np.linalg.inv(to_full)
                Ads = (to_ds @ np.vstack([A, [0, 0, 1]]) @ to_full)[:2]
                Rp = cv2.warpAffine(Rl.astype(np.float32), Ads, (W, H), flags=cv2.INTER_LINEAR)
                Gp = cv2.warpAffine(Gl.astype(np.float32), Ads, (W, H), flags=cv2.INTER_LINEAR)
                info["source"] = "separated layers (registered to the merged image)"
        except Exception:
            pass
    layouts = list(LAYOUT_COLORS) if args.layout == "auto" else [args.layout]
    best = None
    stages = []
    # PHASE A: real lines only. Every cleaning stage gets the normal per-line search first.
    for level, name in enumerate(CLEAN_LEVELS):
        if level > args.max_stage:
            break
        R, G = _clean_level(level, Rp, Gp, grey, d)
        stages.append((level, name, R, G))
        Lr = ridge_response(R, args.red_sigma, args.bg_sigma)
        Lg = ridge_response(G, args.green_sigma, args.bg_sigma)
        strong = detect_lines(args, Lr, Lg, H, W, d)
        if not strong["failure"]:
            ok, why = _validate_detected(strong, args, H, W, d)
            if ok:
                info["rows"].append((level, name, "", "line pair found strongly (normal criteria)"))
                info.update(level=level, weak=False)
                return strong, info
            info["rows"].append((level, name, "per-line search",
                                 "rejected as implausible: " + "; ".join(why[:2])))
            continue
        info["rows"].append((level, name, "per-line search", "no usable line pair"))
    # PHASE B (last resort): no stage showed the lines clearly, so fall back to fitting a rigid box
    # to the combined weak evidence of all four sides.
    for level, name, R, G in stages:
        Cr = compressed_ridge(R, args.red_sigma, args.bg_sigma)
        Cg = compressed_ridge(G, args.green_sigma, args.bg_sigma)
        fits = [f for f in (box_fit(args, Cr, Cg, H, W, d, lay) for lay in layouts) if f]
        if not fits:
            info["rows"].append((level, name, "whole-box fit (last resort)", "no box could be fitted"))
            continue
        # Faint lines rarely show which way round the image is, so a sideways layout must beat the
        # upright (standard / rotated180) ones by a clear margin to be chosen here.
        upright = [t for t in fits if t["det"]["layout"] in ("standard", "rotated180")]
        side = [t for t in fits if t not in upright]
        f = max(upright or side, key=lambda t: t["ratio"])
        if upright and side:
            s = max(side, key=lambda t: t["score"])
            if s["score"] >= SIDEWAYS_MARGIN * max(t["score"] for t in upright):
                f = s
        need = BOX_RATIO_OK + BOX_RATIO_PER_STAGE * level   # more stages tried = more chances for luck
        txt = (f"whole-box fit (last resort): score {f['score']:.0f} vs wrong-size-box score "
               f"{f['null']:.0f} (ratio {f['ratio']:.2f}; accepted at >= {need:.2f})")
        ok = f["ratio"] >= need
        info["rows"].append((level, name, txt, ("ACCEPTED" if ok else "not convincing")
                             + f" ({f['det']['layout']} layout)"))
        if best is None or f["ratio"] > best[0]["ratio"]:
            best = (f, level)
        if ok:
            info.update(level=level, weak=True, ratio=f["ratio"])
            return f["det"], info
    if best:
        f, level = best
        info.update(level=level, ratio=f["ratio"], unconfirmed=f["det"])
    return None, info


def process_image(args, image_path, results_dir, comp_dir, reports_dir, channels_dir=None):
    """Run the full pipeline on one image. Reads image_path, writes the alignment TIFF
    to results_dir, other images to comp_dir and the confidence report to reports_dir.
    Returns dict(corners, layout, rating); corners are full-resolution (x, y) pixels."""
    d = max(1, args.downscale)
    bf, red, green = load_channels(image_path, args.composite, args.order, d)
    H, W = bf.shape

    Lr = ridge_response(red, args.red_sigma, args.bg_sigma)
    Lg = ridge_response(green, args.green_sigma, args.bg_sigma)

    det = detect_lines(args, Lr, Lg, H, W, d)
    extra = dict(source="merged image", notes=[], xcheck={}, reg=None, k=None,
                 comp_score=max(det["layout_scores"].values()), layer_score=None,
                 layers_found=False)
    layer_files = find_layer_files(channels_dir, image_path.stem) if (
        channels_dir and args.composite) else None
    if layer_files:
        try:
            det, extra = try_layers(args, image_path, layer_files, d, det, H, W)
        except Exception as e:  # never let the optional layer step break the normal path
            extra["layers_found"] = True
            extra["notes"].append(f"Separated layers were found but could not be used ({e}); "
                                  "the merged image was used.")
    extra["prog"] = None
    if det["failure"] and not args.no_progressive and args.composite:
        print("Normal search failed; trying progressively cleaned channels, then (last resort) a whole-box fit ...")
        pdet, pinfo = None, None
        try:
            pdet, pinfo = progressive_detect(args, image_path, layer_files, d, H, W)
        except Exception as e:
            extra["notes"].append(f"Progressive search could not run ({e}).")
        if pinfo:
            extra["prog"] = pinfo
            for lv, nm, txt, out in pinfo["rows"]:
                print(f"  stage {lv} ({nm}): {txt} {out}")
        if pdet is None and pinfo and pinfo.get("unconfirmed") is not None:
            uc = pinfo["unconfirmed"]
            msg = (f"Best whole-box fit (stage {pinfo['level']}) scored only {pinfo['ratio']:.2f}x the "
                   f"wrong-size-box score, below the {BOX_RATIO_OK + BOX_RATIO_PER_STAGE * pinfo['level']:.2f} "
                   "needed to accept it.")
            if args.draw_unconfirmed:
                pdet = uc
                pinfo["weak"] = True
                pinfo["unconfirmed_used"] = True
                extra["notes"].append("UNCONFIRMED: " + msg + " It was drawn because --draw-unconfirmed "
                                      "was set. Do not rely on it without checking by eye.")
            else:
                det["failure"] = det["failure"] + " " + msg + (
                    " Use --draw-unconfirmed to draw the best-fit box anyway (rated LOW).")
        if pdet is not None:
            det = pdet
            extra["source"] = ("progressive search, stage %d: %s; %s" % (
                pinfo["level"], CLEAN_LEVELS[pinfo["level"]], pinfo["source"]))
            if pinfo["weak"]:
                extra["force_low"] = True
                if pinfo.get("ratio") and not pinfo.get("unconfirmed_used"):
                    extra["notes"].append(
                        "The four lines were not individually strong. The box was placed by fitting a "
                        "rigid box of the expected size to the combined weak evidence from all four "
                        f"sides (score {pinfo['ratio']:.2f}x a wrong-size box). Check by eye.")
    layout, layout_scores = det["layout"], det["layout_scores"]
    layout_ambiguous, color_of = det["layout_ambiguous"], det["color_of"]
    res, full, status = det["res"], det["full"], det["status"]
    how = "auto" if args.layout == "auto" else "set by --layout"
    print(f"Layout: {layout} ({how}; "
          + ", ".join(f"{k}={v:.0f}" for k, v in layout_scores.items()) + ")")
    print(f"Detection source: {extra['source']}")
    for n in extra["notes"]:
        print(f"  note: {n}")
    report_args = (reports_dir, image_path, args, d, H, W, layout, layout_scores,
                   layout_ambiguous, color_of, res)
    if det["failure"]:
        write_report(*report_args, full, status, det["failure"], [], extra=extra)
        print("Report saved (FAILED)")
        raise RuntimeError(det["failure"])

    print("Line summary:")
    for key in ("top", "bottom", "left", "right"):
        r = res[key]
        detail = ""
        if status[key] == "detected":
            detail = (f"  peak z={r['z']:.0f}, tilt={np.rad2deg(np.arctan(full[key][0])):+.2f} deg, "
                      f"visible blocks={r['n_vis']}/{r['n_blocks']} ({r['method']})")
        else:
            detail = f"  (best peak z={r['z']:.0f} < {args.z_min:.0f})"
        print(f"  {key:7s} [{color_of[key]:5s}] {status[key]}{detail}")

    T, B, L_, R_ = full["top"], full["bottom"], full["left"], full["right"]
    corners = {
        "top_left": intersect(T, L_),
        "top_right": intersect(T, R_),
        "bottom_right": intersect(B, R_),
        "bottom_left": intersect(B, L_),
    }
    print("Corners (full-resolution pixel coordinates):")
    for k, (x, y) in corners.items():
        print(f"  {k:13s} x={x:9.2f}  y={y:9.2f}")

    # Box drawn on the (downscaled) brightfield image
    bf8 = (normalize(bf) * 255).astype(np.uint8)
    canvas = cv2.cvtColor(bf8, cv2.COLOR_GRAY2BGR)
    c = (d - 1) / 2.0
    poly = np.array([corners[k] for k in
                     ("top_left", "top_right", "bottom_right", "bottom_left")])
    poly_ds = (poly - c) / d
    cv2.polylines(canvas, [np.round(poly_ds).astype(np.int32).reshape(-1, 1, 2)],
                  True, tuple(args.color), args.thickness, cv2.LINE_AA)

    stem = image_path.stem
    out = comp_dir / f"{stem}_box.png"
    cv2.imwrite(str(out), canvas)
    print(f"Saved {out}  (downscaled {d}x)")

    widths = {}
    for key in full:
        w = args.line_width
        if color_of[key] == "red" and args.red_width:
            w = args.red_width
        if color_of[key] == "green" and args.green_width:
            w = args.green_width
        widths[key] = w

    out_tif = results_dir / f"{stem}_alignment.tif"
    save_alignment_tiff(str(image_path), str(out_tif), args.composite, args.order,
                          full, widths, color_of, include_bf=args.black_bf)
    print(f"Saved {out_tif}")

    if args.debug:
        dbg = cv2.cvtColor(bf8, cv2.COLOR_GRAY2BGR)
        for key in ("top", "bottom", "left", "right"):
            a, b = full[key]
            predicted = status[key] != "detected"
            col = (255, 0, 255) if predicted else (0, 255, 0)
            if key in ("top", "bottom"):
                p1, p2 = (0, b), (W * d - 1, a * (W * d - 1) + b)
            else:
                p1, p2 = (b, 0), (a * (H * d - 1) + b, H * d - 1)
            p1 = (int((p1[0] - c) / d), int((p1[1] - c) / d))
            p2 = (int((p2[0] - c) / d), int((p2[1] - c) / d))
            cv2.line(dbg, p1, p2, col, 1, cv2.LINE_AA)
            # visible stretches that were used for the fit
            pts = res[key]["pts"]
            tr = key in ("left", "right")
            for u, v, _ in pts:
                x, y = (v, u) if tr else (u, v)
                cv2.circle(dbg, (int(x), int(y)), 3, (0, 0, 255), -1)
        cv2.imwrite(str(comp_dir / f"{stem}_debug_lines.png"), dbg)
        cv2.imwrite(str(comp_dir / f"{stem}_debug_red_ridge.png"), (normalize(Lr) * 255).astype(np.uint8))
        cv2.imwrite(str(comp_dir / f"{stem}_debug_green_ridge.png"), (normalize(Lg) * 255).astype(np.uint8))
        print("Saved debug images (green line = detected, magenta = predicted, "
              "red dots = visible stretches used in the fit)")

    outputs = [f"Results/{out_tif.name}", f"composites_and_debug/{out.name}"]
    if args.debug:
        outputs += [f"composites_and_debug/{stem}_debug_lines.png",
                    f"composites_and_debug/{stem}_debug_red_ridge.png",
                    f"composites_and_debug/{stem}_debug_green_ridge.png"]
    rating = write_report(*report_args, full, status, None, outputs, extra=extra)
    print(f"Confidence: {rating}  (report: Reports/{image_path.stem}_report.txt)")
    return dict(corners={k: (float(x), float(y)) for k, (x, y) in corners.items()},
                layout=layout, rating=rating)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("master", nargs="?", default=None,
                    help="Master project folder containing Data/, Results/ and "
                         "composites_and_debugs/. Defaults to the folder one level above "
                         "this script (i.e. the project folder when the script lives in Bin/).")
    ap.add_argument("--channels-dir", default=None,
                    help="Folder with separated red/green layers (default: "
                         "Data/Individual_Color_Channels inside the master folder, if it exists)")
    ap.add_argument("--no-progressive", action="store_true",
                    help="Do not try the progressive-cleaning search when the normal search fails")
    ap.add_argument("--max-stage", type=int, default=len(CLEAN_LEVELS) - 1,
                    help="Last progressive cleaning stage to try (0 = raw channels only)")
    ap.add_argument("--draw-unconfirmed", action="store_true",
                    help="If no convincing box is found, still draw the best-fit box (rated LOW)")
    ap.add_argument("--no-channels", action="store_true",
                    help="Ignore separated layers and always use the merged image")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip images that already have a <name>_alignment.tif in Results/")
    ap.add_argument("--only", nargs="+", default=None, metavar="FILE",
                    help="Only process these file names from Data/ (default: every .tif/.tiff)")
    ap.add_argument("--composite", action="store_true",
                    help="Input is a single RGB composite instead of a 3-layer stack")
    ap.add_argument("--layout", choices=["auto", *LAYOUT_COLORS], default="auto",
                    help="Where the red/green lines are (see top of file). 'auto' tries all four "
                         "for every image and keeps the best match.")
    ap.add_argument("--order", type=int, nargs=3, default=[0, 1, 2],
                    metavar=("BF", "RED", "GREEN"),
                    help="Stack mode: channel indices of brightfield, red, green")
    ap.add_argument("--downscale", type=int, default=4,
                    help="Integer downscale factor used for detection only")
    ap.add_argument("--red-sigma", type=float, default=1.5,
                    help="Ridge filter scale for red lines (downscaled px, ~half line width)")
    ap.add_argument("--green-sigma", type=float, default=1.0,
                    help="Ridge filter scale for green lines (downscaled px)")
    ap.add_argument("--bg-sigma", type=float, default=25,
                    help="Gaussian sigma for background subtraction (downscaled px)")
    ap.add_argument("--band", type=float, default=0.25,
                    help="Fraction of image from each edge to search for a line")
    ap.add_argument("--max-tilt-deg", type=float, default=3.0,
                    help="Maximum allowed line tilt from axis-aligned")
    ap.add_argument("--tilt-step", type=float, default=0.02,
                    help="Tilt search step in degrees")
    ap.add_argument("--blocks", type=int, default=50,
                    help="Blocks along each line used to find the visible stretches")
    ap.add_argument("--tol", type=float, default=1.5,
                    help="Refinement inlier tolerance in downscaled pixels")
    ap.add_argument("--z-min", type=float, default=20.0,
                    help="Minimum shear-search peak strength for a line to count as "
                         "detected; weaker lines are predicted instead")
    ap.add_argument("--box-size", type=float, nargs=2, default=[7187, 7171],
                    metavar=("WIDTH", "HEIGHT"),
                    help="Known box size in FULL-RES pixels (distance between the left/right "
                         "lines and between the top/bottom lines). Used only to predict a "
                         "line that cannot be detected.")
    ap.add_argument("--color", type=int, nargs=3, default=[0, 255, 255],
                    help="Box color as B G R")
    ap.add_argument("--thickness", type=int, default=3)
    ap.add_argument("--line-width", type=int, default=5,
                    help="Black line width in FULL-RES pixels in the TIFF copy")
    ap.add_argument("--red-width", type=int, default=None,
                    help="Override the line width for the red lines")
    ap.add_argument("--green-width", type=int, default=None,
                    help="Override the line width for the green lines")
    ap.add_argument("--black-bf", action="store_true",
                    help="Stack mode: also clear the lines (set to 0) in the brightfield channel")
    ap.add_argument("--debug", action="store_true",
                    help="Also save an overlay of the fitted lines and the ridge maps")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    master = Path(args.master).expanduser().resolve() if args.master else script_dir.parent
    data_dir = master / "Data"
    results_dir = master / "Results"
    # The debug-image folder has been spelled both ways; use whichever already exists.
    comp_dir = next((master / n for n in ("composites_and_debug", "composites_and_debugs")
                     if (master / n).is_dir()), master / "composites_and_debug")
    if not data_dir.is_dir():
        sys.exit(f"Error: no 'Data' folder found inside {master}\n"
                 "Pass the master project folder as the first argument.")
    reports_dir = master / "Reports"
    if args.no_channels:
        channels_dir = None
    elif args.channels_dir:
        channels_dir = Path(args.channels_dir).expanduser().resolve()
    else:
        channels_dir = data_dir / "Individual_Color_Channels"
        channels_dir = channels_dir if channels_dir.is_dir() else None
    results_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)
    comp_dir.mkdir(exist_ok=True)

    if args.only:
        images = [data_dir / n for n in args.only]
        missing = [p.name for p in images if not p.is_file()]
        if missing:
            sys.exit(f"Error: not found in {data_dir}: {', '.join(missing)}")
    else:
        images = sorted(p for p in data_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
                        and not p.name.startswith("."))
    if not images:
        sys.exit(f"No .tif/.tiff files found in {data_dir}")

    run_start = datetime.now().timestamp() - 1
    print(f"Master folder: {master}")
    print(f"Found {len(images)} image(s) in Data/")
    failed = []
    for n, img in enumerate(images, 1):
        print(f"\n=== [{n}/{len(images)}] {img.name} ===")
        if args.skip_existing and (results_dir / f"{img.stem}_alignment.tif").exists():
            print("Already in Results/, skipping (--skip-existing; its report is not regenerated)")
            continue
        try:
            process_image(args, img, results_dir, comp_dir, reports_dir, channels_dir)
        except Exception as e:  # keep going so one bad image doesn't stop the batch
            print(f"FAILED on {img.name}: {e}")
            failed.append(img.name)
            rp = reports_dir / f"{img.stem}_report.txt"
            if not rp.exists() or rp.stat().st_mtime < run_start:
                # the failure happened before a report could be written: record it anyway
                write_report(reports_dir, img, args, 1, 0, 0, None, {}, False, {}, None,
                             {}, {}, f"The script stopped with an error: {e}", [])
    print(f"\nDone. {len(images) - len(failed)} of {len(images)} succeeded.")
    if failed:
        print("Failed: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
