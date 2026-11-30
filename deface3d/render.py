"""Verification: render the skin surface and look for a face in it.

A face is identifiable from a CT/MR because the skin surface can be
reconstructed. So the check reconstructs it the same way an attacker would:
threshold the skin, cast rays from the front (and the side), shade the depth
map, and run a photo face detector on the picture. Before defacing the
detector should fire on a scan of the head; after, it must not.
"""

from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

from .volume import Volume

log = logging.getLogger(__name__)

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
MODEL_DIR = Path(
    os.environ.get("DEFACE3D_MODEL_DIR", Path(__file__).resolve().parent / "models")
)


@dataclass
class ViewCheck:
    view: str
    image: np.ndarray
    faces: list  # [(score, x, y, w, h)]


def _canonical(vol: Volume) -> tuple[np.ndarray, tuple, np.ndarray]:
    img = nib.Nifti1Image(vol.data.transpose(2, 1, 0), vol.affine_ras())
    can = nib.as_closest_canonical(img)
    return np.asanyarray(can.dataobj), can.header.get_zooms()[:3], can.affine


def _skin(arr: np.ndarray, modality: str) -> np.ndarray:
    if modality == "CT":
        m = arr > -400
    else:
        sample = arr[::4, ::4, ::4]
        thr = threshold_otsu(sample[sample > np.percentile(sample, 5)])
        m = arr > 0.35 * thr
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return m


def _shade(
    depth: np.ndarray, valid: np.ndarray, px_mm: tuple[float, float]
) -> np.ndarray:
    gy, gx = np.gradient(np.where(valid, depth, np.nan), px_mm[0], px_mm[1])
    gy, gx = np.nan_to_num(gy), np.nan_to_num(gx)
    nrm = np.stack([-gx, -gy, np.ones_like(depth)])
    nrm /= np.linalg.norm(nrm, axis=0)
    light = np.array([0.2, -0.4, 1.0])
    light /= np.linalg.norm(light)
    lam = np.clip(np.tensordot(light, nrm, axes=1), 0, 1)
    img = (40 + 215 * lam) * valid
    return img.astype(np.uint8)


def _iso(
    img: np.ndarray, px_mm: tuple[float, float], mm_per_px: float = 0.8
) -> np.ndarray:
    h = max(1, int(round(img.shape[0] * px_mm[0] / mm_per_px)))
    w = max(1, int(round(img.shape[1] * px_mm[1] / mm_per_px)))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


def render_views(
    vol: Volume, sup_range_mm: tuple[float, float] | None = None
) -> dict[str, np.ndarray]:
    """Shaded skin renders from the front and from the patient's left."""
    arr, zooms, aff = _canonical(vol)  # x: L->R, y: P->A, z: I->S
    if sup_range_mm is not None:
        zmm = aff[2, 2] * np.arange(arr.shape[2]) + aff[2, 3]
        keep = (zmm >= sup_range_mm[0]) & (zmm <= sup_range_mm[1])
        if keep.sum() > 10:
            arr = arr[:, :, keep]
    skin = _skin(arr, vol.modality)
    views = {}

    # Front: rays travel from anterior (+y) to posterior.
    hit = skin.any(axis=1)  # (x, z)
    first = skin.shape[1] - 1 - np.argmax(skin[:, ::-1, :], axis=1)
    depth = first * zooms[1]  # height towards the viewer
    img = _shade(depth.T[::-1, ::-1], hit.T[::-1, ::-1], (zooms[2], zooms[0]))
    views["front"] = _iso(img, (zooms[2], zooms[0]))

    # Patient's left side (-x): the face points to the right of the picture.
    hit = skin.any(axis=0)  # (y, z)
    first = np.argmax(skin, axis=0)
    depth = -(first * zooms[0])
    img = _shade(depth.T[::-1, :], hit.T[::-1, :], (zooms[2], zooms[1]))
    views["left"] = _iso(img, (zooms[2], zooms[1]))
    return views


class FaceDetector:
    def __init__(self, score_threshold: float = 0.6):
        MODEL_DIR.mkdir(exist_ok=True)
        model = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
        if not model.exists():
            log.info("downloading YuNet face detector (Apache-2.0, OpenCV Zoo)")
            urllib.request.urlretrieve(YUNET_URL, model)
        self.det = cv2.FaceDetectorYN.create(
            str(model), "", (320, 320), score_threshold, 0.3, 50
        )

    def detect(self, gray: np.ndarray) -> list:
        # Pad and scale: the detector expects a photo-like framing.
        pad = max(gray.shape) // 4
        img = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        scale = 640 / max(img.shape)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = self.det.detect(bgr)
        out = []
        if faces is not None:
            for f in faces:
                x, y, w, h = (f[:4] / scale - pad).round(1).tolist()
                out.append((round(float(f[-1]), 3), x, y, w, h))
        return out


def check(vol: Volume, detector: FaceDetector, sup_range_mm=None) -> list[ViewCheck]:
    return [
        ViewCheck(v, img, detector.detect(img))
        for v, img in render_views(vol, sup_range_mm).items()
    ]


def save_panel(
    before: list[ViewCheck], after: list[ViewCheck] | None, path: Path
) -> None:
    """One PNG: before (top row) and after (bottom row), detections boxed."""

    def boxed(vc: ViewCheck):
        img = cv2.cvtColor(vc.image, cv2.COLOR_GRAY2BGR)
        for score, x, y, w, h in vc.faces:
            cv2.rectangle(
                img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), 2
            )
            cv2.putText(
                img,
                f"{score:.2f}",
                (int(x), max(12, int(y) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )
        return img

    rows = [before] + ([after] if after else [])
    h = max(vc.image.shape[0] for r in rows for vc in r)
    tiles = []
    for r in rows:
        row = [
            cv2.copyMakeBorder(
                boxed(vc), 0, h - vc.image.shape[0], 4, 4, cv2.BORDER_CONSTANT
            )
            for vc in r
        ]
        tiles.append(np.hstack(row))
    w = max(t.shape[1] for t in tiles)
    tiles = [
        cv2.copyMakeBorder(t, 4, 4, 0, w - t.shape[1], cv2.BORDER_CONSTANT)
        for t in tiles
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(tiles))
