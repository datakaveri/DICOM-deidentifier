"""
face_select.py - mask a patient's face in a CT/MR scan by drawing boxes.

HOW TO USE
  Run this file with the Python in your DICOM-deidentifier .venv
  (for example:  python face_select.py   or the Run button in VS Code).

  1. A window asks you to pick the folder that holds the scan's slice files.
  2. You see the 3-D head from the FRONT and from the SIDE.
     Drag a box around the face in each picture. Include the ears in the
     front box if you want them removed too.
  3. Choose how deep to cut with the "Depth (mm)" slider. Only skin and the
     soft tissue within that depth of the surface is removed, so bone, brain
     and sinuses deeper than that stay untouched.
  4. Click PREVIEW to see the result from several angles.
  5. Click SAVE. The masked scan goes to a new folder next to the original,
     ending in "_masked", with a before/after picture and a report.json.

WHAT IT DOES NOT DO (yet)
  - Only a folder of single-slice files (not one big multi-frame file).
  - It does not clean header text (patient name etc.); the main
    DICOM-deidentifier pipeline does that afterwards.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# ----------------------------------------------------------------------------
# Settings you may change
# ----------------------------------------------------------------------------
INPUT_FOLDER = ""        # leave empty to pick the folder in a window
DEFAULT_DEPTH_MM = 15    # starting value of the depth slider


# ----------------------------------------------------------------------------
# Install anything missing (runs once)
# ----------------------------------------------------------------------------
def _ensure(pkg: str, module: str | None = None) -> None:
    try:
        importlib.import_module(module or pkg)
    except ImportError:
        print(f"Installing {pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


for _pkg, _mod in [("numpy", None), ("scipy", None), ("pydicom", None),
                   ("nibabel", None), ("matplotlib", None),
                   ("scikit-image", "skimage")]:
    _ensure(_pkg, _mod)

import matplotlib  # noqa: E402

if "--headless" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pydicom  # noqa: E402
from matplotlib.widgets import Button, RectangleSelector, Slider  # noqa: E402
from nibabel.orientations import (apply_orientation, axcodes2ornt,  # noqa: E402
                                  io_orientation, ornt_transform)
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402
from scipy import ndimage  # noqa: E402
from skimage.filters import threshold_otsu  # noqa: E402


# ----------------------------------------------------------------------------
# 1. Load the scan
# ----------------------------------------------------------------------------
class Scan:
    """One series of slices, held both as files and as a 3-D array."""

    def __init__(self, folder: Path):
        self.folder = folder
        slices = []
        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            try:
                ds = pydicom.dcmread(p)
            except Exception:
                continue
            if "PixelData" not in ds or "ImagePositionPatient" not in ds:
                continue
            if int(getattr(ds, "NumberOfFrames", 1) or 1) > 1:
                raise SystemExit("This file is multi-frame; this tool handles folders of slices only.")
            slices.append((p, ds))
        if len(slices) < 10:
            raise SystemExit(f"Found only {len(slices)} image slices in {folder}.")

        # keep the biggest series only
        series: dict[str, list] = {}
        for p, ds in slices:
            series.setdefault(ds.SeriesInstanceUID, []).append((p, ds))
        slices = max(series.values(), key=len)

        iop = np.array(slices[0][1].ImageOrientationPatient, float)
        row_dir, col_dir = iop[:3], iop[3:]
        normal = np.cross(row_dir, col_dir)
        slices.sort(key=lambda s: float(np.dot(normal, np.array(s[1].ImagePositionPatient, float))))
        pos = [float(np.dot(normal, np.array(s[1].ImagePositionPatient, float))) for s in slices]
        steps = np.diff(pos)
        if np.any(steps <= 0) or steps.max() - steps.min() > 0.1 * np.median(steps):
            raise SystemExit("Slices are missing, duplicated or unevenly spaced; refusing this scan.")

        self.files = [p for p, _ in slices]
        self.datasets = [ds for _, ds in slices]
        self.modality = str(getattr(self.datasets[0], "Modality", "CT"))
        ds0 = self.datasets[0]
        self.rows, self.cols = int(ds0.Rows), int(ds0.Columns)
        ps_r, ps_c = (float(v) for v in ds0.PixelSpacing)

        # values in Hounsfield units (CT) or raw intensity (MR), shape (slice, row, col)
        vol = np.empty((len(slices), self.rows, self.cols), np.float32)
        for k, ds in enumerate(self.datasets):
            slope = float(getattr(ds, "RescaleSlope", 1) or 1)
            inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
            vol[k] = ds.pixel_array.astype(np.float32) * slope + inter

        # voxel (col, row, slice) -> patient position (LPS), then to RAS
        aff = np.eye(4)
        aff[:3, 0] = row_dir * ps_c
        aff[:3, 1] = col_dir * ps_r
        aff[:3, 2] = normal * float(np.median(steps))
        aff[:3, 3] = np.array(self.datasets[0].ImagePositionPatient, float)
        aff = np.diag([-1, -1, 1, 1]) @ aff

        native = vol.transpose(2, 1, 0)  # (col, row, slice)
        self._ornt = io_orientation(aff)
        self._back = ornt_transform(axcodes2ornt(("R", "A", "S")), self._ornt)
        self.ras = apply_orientation(native, self._ornt)  # (x: L->R, y: P->A, z: I->S)
        zooms = np.array([ps_c, ps_r, float(np.median(steps))])
        self.spacing = np.empty(3)
        for i, (ax, _) in enumerate(self._ornt):
            self.spacing[int(ax)] = zooms[i]
        assert np.array_equal(self.to_native(self.ras), vol), "orientation round-trip failed"

    def to_native(self, ras_array: np.ndarray) -> np.ndarray:
        """RAS array back to (slice, row, col) order."""
        return apply_orientation(ras_array, self._back).transpose(2, 1, 0)


# ----------------------------------------------------------------------------
# 2. Skin surface and pictures
# ----------------------------------------------------------------------------
def body_mask(arr: np.ndarray, modality: str) -> np.ndarray:
    if modality == "CT":
        m = arr > -400
    else:
        sample = arr[::4, ::4, ::4]
        m = arr > 0.35 * threshold_otsu(sample[sample > np.percentile(sample, 5)])
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return m


def shade(depth: np.ndarray, valid: np.ndarray, px: tuple[float, float]) -> np.ndarray:
    gy, gx = np.gradient(np.where(valid, depth, np.nan), px[0], px[1])
    gy, gx = np.nan_to_num(gy), np.nan_to_num(gx)
    nrm = np.stack([-gx, -gy, np.ones_like(depth)])
    nrm /= np.linalg.norm(nrm, axis=0)
    light = np.array([0.2, 0.4, 1.0])
    light /= np.linalg.norm(light)
    return (40 + 215 * np.clip(np.tensordot(light, nrm, axes=1), 0, 1)) * valid


def front_view(body: np.ndarray, sp) -> np.ndarray:
    """Looking at the face. Image is (z, x)."""
    hit = body.any(axis=1)
    first = body.shape[1] - 1 - np.argmax(body[:, ::-1, :], axis=1)
    return shade((first * sp[1]).T, hit.T, (sp[2], sp[0]))


def side_view(body: np.ndarray, sp) -> np.ndarray:
    """From the patient's left. Image is (z, y), face on the right."""
    hit = body.any(axis=0)
    first = np.argmax(body, axis=0)
    return shade((-(first * sp[0])).T, hit.T, (sp[2], sp[1]))


def angled_view(body: np.ndarray, sp, angle: float) -> np.ndarray:
    b = body
    if abs(sp[0] - sp[1]) > 1e-3:
        b = ndimage.zoom(b, (sp[0] / sp[1], 1, 1), order=0)
    if angle:
        b = ndimage.rotate(b, angle, axes=(0, 1), reshape=True, order=0)
    return front_view(b, (sp[1], sp[1], sp[2]))


# ----------------------------------------------------------------------------
# 3. The mask: skin-deep tissue inside the boxes
# ----------------------------------------------------------------------------
def solid_body(body: np.ndarray) -> np.ndarray:
    """Body with its inner air (airway, sinuses, nasal cavity) filled in, slice by slice.

    Depth is then measured from the OUTER skin only. Without this, tissue
    around the throat and sinuses would count as 'near the surface' and the
    mask would reach the spine and arteries next to the airway.
    """
    out = np.empty_like(body)
    for k in range(body.shape[2]):
        out[:, :, k] = ndimage.binary_fill_holes(body[:, :, k])
    return out


def make_mask(body: np.ndarray, sp, box_mm: dict, depth_mm: float) -> np.ndarray:
    """box_mm has x, y, z ranges in mm (any may be None = whole extent).

    `body` should be solid_body(...) so inner air does not count as surface.
    """
    shape = np.array(body.shape)
    lo = np.zeros(3, int)
    hi = shape.copy()
    for i, key in enumerate("xyz"):
        r = box_mm.get(key)
        if r is not None:
            a, b = sorted(r)
            lo[i] = max(0, int(np.floor(a / sp[i])))
            hi[i] = min(shape[i], int(np.ceil(b / sp[i])) + 1)
    if np.any(hi <= lo):
        return np.zeros_like(body)
    pad = np.ceil(depth_mm / np.asarray(sp)).astype(int) + 1
    plo, phi = np.maximum(lo - pad, 0), np.minimum(hi + pad, shape)
    crop = body[plo[0]:phi[0], plo[1]:phi[1], plo[2]:phi[2]]
    # Pad with air only at the sides and front/back, never at the top or
    # bottom slice: where the scan simply stops (mid-head), that is not skin.
    crop = np.pad(crop, ((1, 1), (1, 1), (0, 0)))
    dist = ndimage.distance_transform_edt(crop, sampling=sp)[1:-1, 1:-1, :]
    near_surface = crop[1:-1, 1:-1, :] & (dist <= depth_mm)
    mask = np.zeros_like(body)
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    inner = tuple(slice(l - p, h - p) for l, h, p in zip(lo, hi, plo))
    mask[sl] = near_surface[inner]
    return mask


def apply_mask(scan: Scan, mask: np.ndarray) -> np.ndarray:
    out = scan.ras.copy()
    fill = -1000.0 if scan.modality == "CT" else float(np.percentile(scan.ras, 1))
    out[mask] = fill
    return out


# ----------------------------------------------------------------------------
# 4. Save
# ----------------------------------------------------------------------------
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(scan: Scan, masked_ras: np.ndarray, mask: np.ndarray, settings: dict,
         preview_png: Path | None) -> Path:
    out_dir = scan.folder.parent / (scan.folder.name + "_masked")
    out_dir.mkdir(exist_ok=True)
    native = scan.to_native(masked_ras)
    changed = scan.to_native(mask)
    series_uid = generate_uid()
    records = []
    for k, (src, ds) in enumerate(zip(scan.files, scan.datasets)):
        ds = pydicom.dcmread(src)
        if changed[k].any():
            slope = float(getattr(ds, "RescaleSlope", 1) or 1)
            inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
            dtype = np.int16 if int(ds.PixelRepresentation) == 1 else np.uint16
            info = np.iinfo(dtype)
            stored = np.round((native[k] - inter) / slope)
            original = ds.pixel_array.astype(np.float64)
            stored = np.where(changed[k], stored, original)  # untouched voxels stay bit-identical
            ds.PixelData = np.clip(stored, info.min, info.max).astype(dtype).tobytes()
            ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
            ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SeriesInstanceUID = series_uid
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.RecognizableVisualFeatures = "NO"
        ds.PatientIdentityRemoved = getattr(ds, "PatientIdentityRemoved", "NO")
        note = "face_select.py: manual face box, skin-deep mask"  # max 64 chars
        prev = ds.get("DeidentificationMethod", [])
        prev = [prev] if isinstance(prev, str) else list(prev)
        ds.DeidentificationMethod = [v for v in prev if v] + [note]
        dst = out_dir / src.name
        ds.save_as(dst, enforce_file_format=True)
        records.append({"file": src.name, "slice_changed": bool(changed[k].any()),
                        "sha256_before": sha256(src), "sha256_after": sha256(dst)})
    report = {
        "tool": "face_select.py",
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_folder": str(scan.folder),
        "modality": scan.modality,
        "settings": settings,
        "voxels_masked": int(mask.sum()),
        "slices_changed": int(sum(r["slice_changed"] for r in records)),
        "slices_total": len(records),
        "files": records,
    }
    report_dir = out_dir.parent / (out_dir.name + "_report")
    report_dir.mkdir(exist_ok=True)
    (report_dir / "report.json").write_text(json.dumps(report, indent=2))
    if preview_png is not None and preview_png.exists():
        preview_png.replace(report_dir / "before_after.png")
    return out_dir


# ----------------------------------------------------------------------------
# 5. The window
# ----------------------------------------------------------------------------
def pick_folder() -> Path:
    if INPUT_FOLDER:
        return Path(INPUT_FOLDER).expanduser()
    if sys.platform == "darwin":
        r = subprocess.run(["osascript", "-e",
                            'POSIX path of (choose folder with prompt "Pick the folder with the scan slices")'],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return Path(r.stdout.strip())
    return Path(input("Folder with the scan slices: ").strip()).expanduser()


def preview_figure(scan: Scan, body: np.ndarray, masked_body: np.ndarray) -> plt.Figure:
    angles = [-90, -45, 0, 45, 90]
    fig, axes = plt.subplots(2, len(angles), figsize=(3 * len(angles), 6.5))
    for row, (b, label) in enumerate([(body, "Before"), (masked_body, "After")]):
        for col, a in enumerate(angles):
            ax = axes[row, col]
            img = angled_view(b, scan.spacing, a)
            ext = [0, img.shape[1] * scan.spacing[1], 0, img.shape[0] * scan.spacing[2]]
            ax.imshow(img, cmap="gray", origin="lower", extent=ext, aspect="equal")
            ax.invert_xaxis()
            ax.set_title(f"{label}, {a} deg", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    return fig


def run_window(scan: Scan) -> None:
    sp = scan.spacing
    body = body_mask(scan.ras, scan.modality)
    solid = solid_body(body)
    X, Y, Z = (np.array(body.shape) * sp)
    fig = plt.figure(figsize=(12, 7.5))
    fig.canvas.manager.set_window_title("Face masking - draw a box on each view")
    ax_f = fig.add_axes([0.04, 0.22, 0.44, 0.72])
    ax_s = fig.add_axes([0.53, 0.22, 0.44, 0.72])
    ax_f.imshow(front_view(body, sp), cmap="gray", origin="lower", extent=[0, X, 0, Z])
    ax_f.invert_xaxis()  # patient's right on your left, as when facing them
    ax_f.set_title("FRONT: drag a box over the face (add the ears if wanted)")
    ax_s.imshow(side_view(body, sp), cmap="gray", origin="lower", extent=[0, Y, 0, Z])
    ax_s.set_title("SIDE: drag a box over the face (face is on the right)")
    for a in (ax_f, ax_s):
        a.set_xticks([]), a.set_yticks([])
    # Zoom in on the head: wide scans (e.g. 50 cm field of view) otherwise show
    # a tiny head, and boxes drawn on it easily cover the whole head and neck.
    ix, iy, iz = np.nonzero(body)
    head_top = iz.max()
    keep = iz >= head_top - int(160 / sp[2])        # top 16 cm: the head
    def lim(i, axis):
        lo, hi = i[keep].min() * sp[axis], (i[keep].max() + 1) * sp[axis]
        pad = 0.08 * (hi - lo)
        return lo - pad, hi + pad
    (x0, x1), (y0, y1), (z0, z1) = lim(ix, 0), lim(iy, 1), lim(iz, 2)
    ax_f.set_xlim(x1, x0), ax_f.set_ylim(z0, z1)
    ax_s.set_xlim(y0, y1), ax_s.set_ylim(z0, z1)

    box = {"x": None, "y": None, "zf": None, "zs": None}

    def on_front(e1, e2):
        box["x"] = (e1.xdata, e2.xdata)
        box["zf"] = (e1.ydata, e2.ydata)

    def on_side(e1, e2):
        box["y"] = (e1.xdata, e2.xdata)
        box["zs"] = (e1.ydata, e2.ydata)

    style = dict(facecolor="red", edgecolor="red", alpha=0.25, fill=True)
    sel_f = RectangleSelector(ax_f, on_front, interactive=True, props=style, useblit=True)
    sel_s = RectangleSelector(ax_s, on_side, interactive=True, props=style, useblit=True)

    ax_depth = fig.add_axes([0.15, 0.12, 0.5, 0.03])
    depth = Slider(ax_depth, "Depth (mm)", 3, 40, valinit=DEFAULT_DEPTH_MM, valstep=1)
    status = fig.text(0.04, 0.04, "Draw one box on each picture, then click PREVIEW.", fontsize=11)
    b_prev = Button(fig.add_axes([0.70, 0.10, 0.12, 0.06]), "PREVIEW")
    b_save = Button(fig.add_axes([0.84, 0.10, 0.12, 0.06]), "SAVE")
    state: dict = {}

    def current():
        if box["x"] is None or box["y"] is None:
            status.set_text("Please draw a box on BOTH pictures first.")
            fig.canvas.draw_idle()
            return None
        zf, zs = sorted(box["zf"]), sorted(box["zs"])
        z = (max(zf[0], zs[0]), min(zf[1], zs[1]))  # height where both boxes agree
        if z[1] <= z[0]:
            status.set_text("The two boxes don't overlap in height. Redraw one of them.")
            fig.canvas.draw_idle()
            return None
        box_mm = {"x": box["x"], "y": box["y"], "z": z}
        mask = make_mask(solid, sp, box_mm, float(depth.val)) & body
        settings = {"box_mm_ras": {k: [round(float(v), 1) for v in sorted(r)] for k, r in box_mm.items()},
                    "depth_mm": float(depth.val)}
        return mask, settings

    def on_preview(_):
        status.set_text("Working ...")
        fig.canvas.draw_idle()
        plt.pause(0.01)
        res = current()
        if res is None:
            return
        mask, settings = res
        masked = apply_mask(scan, mask)
        masked_body = body & ~mask
        pf = preview_figure(scan, body, masked_body)
        png = scan.folder.parent / ".face_select_preview.png"
        pf.savefig(png, dpi=110)
        state.update(mask=mask, settings=settings, masked=masked, png=png)
        status.set_text(f"{int(mask.sum()):,} voxels will be masked. Check the preview, then SAVE "
                        f"(or adjust boxes / depth and PREVIEW again).")
        fig.canvas.draw_idle()
        pf.show()

    def on_save(_):
        if "mask" not in state:
            on_preview(None)
            if "mask" not in state:
                return
        status.set_text("Saving ...")
        fig.canvas.draw_idle()
        plt.pause(0.01)
        out = save(scan, state["masked"], state["mask"], state["settings"], state["png"])
        status.set_text(f"Saved to {out}  (report in {out.name}_report). You can close the window.")
        fig.canvas.draw_idle()
        print("Saved to", out)

    b_prev.on_clicked(on_preview)
    b_save.on_clicked(on_save)
    fig._keep = (sel_f, sel_s, b_prev, b_save, depth)  # keep widgets alive
    plt.show()


def main() -> None:
    folder = pick_folder()
    print("Loading", folder, "...")
    scan = Scan(folder)
    print(f"{scan.modality}, {len(scan.files)} slices, voxel size {np.round(scan.spacing, 2)} mm")
    run_window(scan)


if __name__ == "__main__":
    main()
