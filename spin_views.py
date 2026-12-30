"""Render a CT/MR head's skin surface from many angles, like an attacker would.

Usage (from the DICOM-deidentifier folder, with .venv active):
    python spin_views.py ~/ct_data/neck_ct ~/ct_data/neck_ct_defaced

Writes spin_views.png next to the first folder: one row per scan,
one column per viewing angle (0 = straight at the face, 90 = side).
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from deface3d.render import _canonical, _iso, _shade, _skin
from deface3d.volume import discover, load_pixels

ANGLES = [-90, -60, -30, 0, 30, 60, 90, 180]


def views(folder: Path) -> list[np.ndarray]:
    vols, _ = discover(folder)
    if not vols:
        sys.exit(f"No usable scan found in {folder}")
    vol = max(vols, key=lambda v: len(v.frames))
    load_pixels(vol)
    arr, zooms, _ = _canonical(vol)  # x: L->R, y: P->A, z: I->S
    skin = _skin(arr, vol.modality)
    # Make x and y spacing equal so rotation keeps the head's shape.
    if abs(zooms[0] - zooms[1]) > 1e-3:
        skin = ndimage.zoom(skin, (zooms[0] / zooms[1], 1, 1), order=0)
    px = zooms[1]
    out = []
    for a in ANGLES:
        s = ndimage.rotate(skin, a, axes=(0, 1), reshape=True, order=0) if a else skin
        hit = s.any(axis=1)
        first = s.shape[1] - 1 - np.argmax(s[:, ::-1, :], axis=1)
        img = _shade((first * px).T[::-1, ::-1], hit.T[::-1, ::-1], (zooms[2], px))
        img = _iso(img, (zooms[2], px))
        cv2.putText(img, f"{a} deg", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        out.append(img)
    return out


def row(imgs: list[np.ndarray], h: int) -> np.ndarray:
    return np.hstack([cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in imgs])


def main() -> None:
    folders = [Path(p).expanduser() for p in sys.argv[1:]]
    if not folders:
        sys.exit(__doc__)
    rows = []
    for f in folders:
        print("Rendering", f)
        rows.append(row(views(f), 300))
    w = max(r.shape[1] for r in rows)
    grid = np.vstack([np.pad(r, ((0, 0), (0, w - r.shape[1]))) for r in rows])
    dst = folders[0].parent / "spin_views.png"
    cv2.imwrite(str(dst), grid)
    print("Saved", dst)


if __name__ == "__main__":
    main()
