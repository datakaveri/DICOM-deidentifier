"""Decide which voxels are face.

Two engines:

* ``shear`` (licence-free, CT and MR). TotalSegmentator's free `total` (CT)
  or `total_mr` (MR) model gives a brain mask. As in quickshear (Schimke &
  Hale 2011), the anterior-inferior edge of the brain's convex hull, seen from
  the side, defines a plane; everything in front of and below that plane,
  down to the chin, is face. The cut is limited to the head so a whole-body
  scan keeps its neck and chest.
* ``ts-face`` (licensed). TotalSegmentator's `face` (CT) or `face_mr` (MR)
  model segments the face region directly. Free for non-commercial use, but
  needs a licence number from https://backend.totalsegmentator.com/license-academic/.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from .volume import Volume

log = logging.getLogger(__name__)


@dataclass
class FaceRegion:
    mask: np.ndarray  # (slices, rows, cols) bool: voxels to blank
    engine: str
    brain: np.ndarray | None  # brain mask when the engine computed one
    notes: dict


def _nifti(vol: Volume) -> nib.Nifti1Image:
    # Volume data is (k, i, j); NIfTI wants (j, i, k) with the RAS affine.
    return nib.Nifti1Image(
        np.ascontiguousarray(vol.data.transpose(2, 1, 0)), vol.affine_ras()
    )


def _from_nifti(img: nib.Nifti1Image) -> np.ndarray:
    return np.asanyarray(img.dataobj).transpose(2, 1, 0)


def _no_usage_stats() -> None:
    """TotalSegmentator posts run stats to stats.totalsegmentator.com by default."""
    import json

    from totalsegmentator.config import get_totalseg_dir, setup_totalseg

    setup_totalseg()
    cfg_file = get_totalseg_dir() / "config.json"
    cfg = json.loads(cfg_file.read_text())
    if cfg.get("send_usage_stats", True):
        cfg["send_usage_stats"] = False
        cfg_file.write_text(json.dumps(cfg, indent=4))


def _totalseg(vol: Volume, task: str, roi_subset=None, fast=False) -> np.ndarray:
    _no_usage_stats()
    from totalsegmentator.python_api import totalsegmentator

    threads = int(os.environ.get("DEFACE_THREADS", os.cpu_count() or 1))
    img = totalsegmentator(
        _nifti(vol),
        None,
        task=task,
        roi_subset=roi_subset,
        fast=fast,
        device="cpu",
        quiet=True,
        nr_thr_resamp=threads,
        nr_thr_saving=1,
    )
    return _from_nifti(img)


def brain_mask(vol: Volume) -> np.ndarray:
    from totalsegmentator.map_to_binary import class_map

    task = "total_mr" if vol.modality == "MR" else "total"
    labels = _totalseg(vol, task, roi_subset=["brain"], fast=True)
    brain_id = next(k for k, v in class_map[task].items() if v == "brain")
    m = labels == brain_id
    # Keep the largest blob: a few stray voxels would bend the hull.
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return m


def _anterior_superior(vol: Volume):
    """Per-voxel anterior (mm) and superior (mm) coordinates as functions."""
    aff = vol.affine_lps()
    # LPS: +y is posterior, +z is superior.
    ant = -aff[1]  # coefficients over (j, i, k, 1)
    sup = aff[2]
    return ant, sup


def neck_profile(vol: Volume, brain: np.ndarray, band_mm: float = 35.0) -> dict | None:
    """Find the throat and the underside of the chin on the midline skin profile.

    Looking from the side, the front of the skin below the brain runs nose,
    lips, chin, then recedes to the throat. The throat is the most posterior
    point of that front between 60 and 160 mm below the brain; the chin's
    underside is the lowest level above it that still sticks out 15 mm in
    front of the throat. Returns None when the scan stops above the neck.
    """
    from .render import _skin

    can = nib.as_closest_canonical(
        nib.Nifti1Image(vol.data.transpose(2, 1, 0), vol.affine_ras())
    )
    arr, aff = np.asanyarray(can.dataobj), can.affine
    b = (
        np.asanyarray(
            nib.as_closest_canonical(
                nib.Nifti1Image(
                    brain.transpose(2, 1, 0).astype(np.uint8), vol.affine_ras()
                )
            ).dataobj
        )
        > 0
    )
    xs, ys, zs = (aff[d, d] * np.arange(arr.shape[d]) + aff[d, 3] for d in range(3))
    bx = xs[np.nonzero(b.any(axis=(1, 2)))[0]].mean()
    bz_min = zs[np.nonzero(b.any(axis=(0, 1)))[0]].min()

    skin = _skin(arr, vol.modality)[np.abs(xs - bx) <= band_mm]
    hit = skin.any(axis=0)  # (y, z)
    has = hit.any(axis=0)
    front = np.where(has, ys[hit.shape[0] - 1 - np.argmax(hit[::-1], axis=0)], np.nan)

    neck = (zs >= bz_min - 160) & (zs <= bz_min - 60) & has
    if neck.sum() < 10:
        return None
    iz = np.nanargmin(np.where(neck, front, np.nan))
    a_neck, z_neck = float(front[iz]), float(zs[iz])
    chin = (zs > z_neck) & (zs <= bz_min) & has & (front > a_neck + 15)
    if not chin.any():
        return None
    return {
        "a_neck_mm": round(a_neck, 1),
        "z_neck_mm": round(z_neck, 1),
        "chin_underside_mm": round(float(zs[chin].min()), 1),
    }


def shear_region(
    vol: Volume,
    brain: np.ndarray,
    buffer_mm: float = 8.0,
    chin_mm: float = 75.0,
    keep_posterior_mm: float = 20.0,
) -> FaceRegion:
    ant, sup = _anterior_superior(vol)
    k, i, j = np.nonzero(brain)
    if k.size < 1000:
        return FaceRegion(
            np.zeros_like(brain),
            "shear",
            brain,
            {"status": "no_brain", "brain_voxels": int(k.size)},
        )

    sel = slice(None, None, max(1, k.size // 200000))
    idx = np.stack([j[sel], i[sel], k[sel], np.ones_like(k[sel])]).astype(np.float64)
    pa, ps = ant @ idx, sup @ idx
    hull = ConvexHull(np.c_[pa, ps])
    # hull.equations rows: [nx, ny, c] with n.p + c <= 0 inside; n is the unit outward normal.
    target = np.array([1.0, -1.0]) / np.sqrt(2)  # anterior and inferior
    eq = hull.equations[np.argmax(hull.equations[:, :2] @ target)]
    n_a, n_s, c = eq
    h = -c  # the line n.p = h touches the brain

    profile = neck_profile(vol, brain)
    if profile:
        # Down to just under the chin, and never behind the front of the neck.
        s_floor = profile["chin_underside_mm"] - 5
        a_floor = profile["a_neck_mm"] + 3
    else:
        # The scan stops above the neck: a fixed depth below the brain.
        s_floor = float(ps.min()) - chin_mm
        a_floor = (
            float(pa.mean()) + keep_posterior_mm
        )  # never the back half of the head

    mask = np.zeros(brain.shape, bool)
    jj, ii = np.meshgrid(np.arange(vol.cols), np.arange(vol.rows))
    for kk in range(brain.shape[0]):
        a = ant[0] * jj + ant[1] * ii + ant[2] * kk + ant[3]
        s = sup[0] * jj + sup[1] * ii + sup[2] * kk + sup[3]
        mask[kk] = (n_a * a + n_s * s > h + buffer_mm) & (s >= s_floor) & (a >= a_floor)

    notes = {
        "status": "ok",
        "plane_normal_ant_sup": [round(float(n_a), 3), round(float(n_s), 3)],
        "brain_voxels": int(k.size),
        "brain_sup_range_mm": [round(float(ps.min()), 1), round(float(ps.max()), 1)],
        "buffer_mm": buffer_mm,
        "floor": "neck profile" if profile else f"{chin_mm} mm below brain",
        "neck_profile": profile,
        "s_floor_mm": round(s_floor, 1),
        "a_floor_mm": round(a_floor, 1),
    }
    return FaceRegion(mask, "shear", brain, notes)


def ts_face_region(vol: Volume, dilate_mm: float = 4.0) -> FaceRegion:
    from totalsegmentator.registry import requires_license
    from totalsegmentator.config import has_valid_license_offline

    task = "face_mr" if vol.modality == "MR" else "face"
    if requires_license(task) and has_valid_license_offline()[0] != "valid_license":
        raise RuntimeError(
            f"TotalSegmentator task '{task}' needs a licence number (free for non-commercial use): "
            "https://backend.totalsegmentator.com/license-academic/ then `totalseg_set_license -l <key>`."
        )
    m = _totalseg(vol, task) > 0
    if dilate_mm > 0 and m.any():
        dr, dc = vol.pixel_spacing
        dk = float(np.linalg.norm(vol.slice_step))
        it = (
            max(1, round(dilate_mm / dk)),
            max(1, round(dilate_mm / dr)),
            max(1, round(dilate_mm / dc)),
        )
        m = ndimage.binary_dilation(m, structure=np.ones([2 * x + 1 for x in it], bool))
    status = "ok" if m.sum() > 100 else "no_face"
    return FaceRegion(
        m,
        "ts-face",
        None,
        {"status": status, "face_voxels": int(m.sum()), "dilate_mm": dilate_mm},
    )


def fill_value(vol: Volume) -> float:
    if vol.modality == "CT":
        return -1000.0  # air
    return float(np.percentile(vol.data, 1))  # MR background


def apply(vol: Volume, region: FaceRegion) -> np.ndarray:
    """Blank the region in place; return a per-slice 'changed' flag."""
    fv = fill_value(vol)
    hit = region.mask & (vol.data > fv)  # leave padding darker than air alone
    vol.data[hit] = fv
    region.notes["voxels_blanked"] = int(hit.sum())
    region.notes["fill_value"] = fv
    return hit.any(axis=(1, 2))
