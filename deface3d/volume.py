"""Turn DICOM files into 3-D volumes and write edited voxels back.

Two input shapes end up as the same `Volume`:

* a folder of single-frame instances (classic CT/MR Image Storage), one
  slice per file;
* one multi-frame file (Enhanced or Legacy Converted Enhanced CT/MR), where
  every frame's geometry lives in the Per-frame Functional Groups.

A `Volume` keeps a `FrameRef` per slice: which file, which frame, and the
rescale that turns stored values into modality units (HU for CT). The
defacer edits the volume; `write_back` puts each changed slice into the same
frame of the same file, so the output mirrors the input layout.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import ExplicitVRLittleEndian

log = logging.getLogger(__name__)

# Spacing between consecutive slices may vary this much from the median
# before the stack counts as irregular (a missing slice, or two series mixed).
SPACING_TOLERANCE = 0.10
# Largest angle between the slice normal and the step between slice
# positions: more than this is a tilted gantry or a sheared stack.
MAX_TILT_DEG = 1.0


@dataclass
class FrameRef:
    path: Path
    frame: int | None  # None: single-frame file
    position: np.ndarray  # ImagePositionPatient, LPS mm
    slope: float
    intercept: float


@dataclass
class Volume:
    key: str
    modality: str
    series_uid: str
    description: str
    rows: int
    cols: int
    row_cos: np.ndarray  # direction of increasing column index (IOP[0:3])
    col_cos: np.ndarray  # direction of increasing row index (IOP[3:6])
    pixel_spacing: tuple[float, float]  # (between rows, between columns)
    frames: list[FrameRef] = field(default_factory=list)
    data: np.ndarray | None = None  # (slices, rows, cols) float32, modality units

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.row_cos, self.col_cos)
        return n / np.linalg.norm(n)

    @property
    def slice_step(self) -> np.ndarray:
        """Mean vector between consecutive slice positions (mm, LPS)."""
        if len(self.frames) < 2:
            return self.normal * 1.0
        return (self.frames[-1].position - self.frames[0].position) / (
            len(self.frames) - 1
        )

    def affine_lps(self) -> np.ndarray:
        """Map an index (col j, row i, slice k) to LPS mm."""
        dr, dc = self.pixel_spacing
        a = np.eye(4)
        a[:3, 0] = self.row_cos * dc
        a[:3, 1] = self.col_cos * dr
        a[:3, 2] = self.slice_step
        a[:3, 3] = self.frames[0].position
        return a

    def affine_ras(self) -> np.ndarray:
        return np.diag([-1, -1, 1, 1]) @ self.affine_lps()

    @property
    def is_multiframe(self) -> bool:
        return self.frames[0].frame is not None


@dataclass
class Skipped:
    path: Path
    reason: str


# ---------------------------------------------------------------- discovery


def _iter_files(root: Path):
    if root.is_file():
        yield root
        return
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            yield p


def _fg(item: Dataset, shared: Dataset | None, seq: str):
    """Functional group `seq` for one frame: per-frame first, then shared."""
    if seq in item:
        return item[seq].value[0]
    if shared is not None and seq in shared:
        return shared[seq].value[0]
    return None


def _rescale(ds_or_group) -> tuple[float, float]:
    if ds_or_group is None:
        return 1.0, 0.0
    slope = float(ds_or_group.get("RescaleSlope", 1) or 1)
    intercept = float(ds_or_group.get("RescaleIntercept", 0) or 0)
    return slope, intercept


def _orientation_key(iop) -> tuple:
    return tuple(np.round(np.asarray(iop, float), 3))


def discover(root: Path) -> tuple[list[Volume], list[Skipped]]:
    """Group the image files under `root` into volumes (headers only)."""
    groups: dict[tuple, dict] = {}
    skipped: list[Skipped] = []

    for path in _iter_files(root):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception as exc:  # not DICOM, or truncated
            skipped.append(
                Skipped(path, f"not readable as DICOM: {exc.__class__.__name__}")
            )
            continue
        if "Rows" not in ds or "SOPClassUID" not in ds:
            skipped.append(
                Skipped(
                    path, "no image pixel data (report, SR, presentation state, ...)"
                )
            )
            continue
        image_type = [str(v).upper() for v in ds.get("ImageType", [])]
        if "LOCALIZER" in image_type:
            skipped.append(
                Skipped(path, "localizer/scout image (can show the face in profile)")
            )
            continue
        if int(ds.get("SamplesPerPixel", 1)) != 1:
            skipped.append(
                Skipped(path, "colour image (secondary capture or 3-D render?)")
            )
            continue

        modality = str(ds.get("Modality", ""))
        series_uid = str(ds.get("SeriesInstanceUID", ""))
        nframes = int(ds.get("NumberOfFrames", 1) or 1)

        if "PerFrameFunctionalGroupsSequence" in ds:
            shared = (
                ds.SharedFunctionalGroupsSequence[0]
                if "SharedFunctionalGroupsSequence" in ds
                else None
            )
            for f, item in enumerate(ds.PerFrameFunctionalGroupsSequence):
                pos = _fg(item, shared, "PlanePositionSequence")
                ori = _fg(item, shared, "PlaneOrientationSequence")
                meas = _fg(item, shared, "PixelMeasuresSequence")
                if pos is None or ori is None or meas is None:
                    skipped.append(
                        Skipped(path, f"frame {f} has no plane position/orientation")
                    )
                    break
                content = _fg(item, shared, "FrameContentSequence")
                stack = str(content.get("StackID", "")) if content is not None else ""
                temporal = (
                    str(content.get("TemporalPositionIndex", ""))
                    if content is not None
                    else ""
                )
                slope, intercept = _rescale(
                    _fg(item, shared, "PixelValueTransformationSequence")
                )
                key = (
                    series_uid,
                    str(path),
                    stack,
                    temporal,
                    _orientation_key(ori.ImageOrientationPatient),
                    ds.Rows,
                    ds.Columns,
                )
                g = groups.setdefault(
                    key,
                    {
                        "ds": ds,
                        "iop": ori.ImageOrientationPatient,
                        "spacing": meas.PixelSpacing,
                        "frames": [],
                    },
                )
                g["frames"].append(
                    FrameRef(
                        path,
                        f,
                        np.asarray(pos.ImagePositionPatient, float),
                        slope,
                        intercept,
                    )
                )
            continue

        if nframes > 1:
            skipped.append(
                Skipped(
                    path,
                    "multi-frame without functional groups (no per-frame geometry)",
                )
            )
            continue
        if (
            "ImagePositionPatient" not in ds
            or "ImageOrientationPatient" not in ds
            or "PixelSpacing" not in ds
        ):
            skipped.append(
                Skipped(
                    path, "no patient geometry (projection image, not a cross-section)"
                )
            )
            continue
        slope, intercept = _rescale(ds)
        key = (
            series_uid,
            "",
            str(ds.get("AcquisitionNumber", "")),
            str(ds.get("EchoNumbers", "")),
            _orientation_key(ds.ImageOrientationPatient),
            ds.Rows,
            ds.Columns,
        )
        g = groups.setdefault(
            key,
            {
                "ds": ds,
                "iop": ds.ImageOrientationPatient,
                "spacing": ds.PixelSpacing,
                "frames": [],
            },
        )
        g["frames"].append(
            FrameRef(
                path, None, np.asarray(ds.ImagePositionPatient, float), slope, intercept
            )
        )

    volumes: list[Volume] = []
    for key, g in groups.items():
        ds, iop = g["ds"], np.asarray(g["iop"], float)
        vol = Volume(
            key=f"{key[0]}|{Path(key[1]).name}|{'|'.join(map(str, key[2:4]))}",
            modality=str(ds.get("Modality", "")),
            series_uid=key[0],
            description=str(ds.get("SeriesDescription", "")),
            rows=int(ds.Rows),
            cols=int(ds.Columns),
            row_cos=iop[:3] / np.linalg.norm(iop[:3]),
            col_cos=iop[3:] / np.linalg.norm(iop[3:]),
            pixel_spacing=(float(g["spacing"][0]), float(g["spacing"][1])),
            frames=g["frames"],
        )
        problem = _sort_and_check(vol)
        if problem:
            for fr in vol.frames:
                skipped.append(Skipped(fr.path, f"series {vol.series_uid}: {problem}"))
            continue
        volumes.append(vol)
    return volumes, skipped


def _sort_and_check(vol: Volume) -> str | None:
    """Sort slices along the normal; return why the stack is unusable, if it is."""
    if len(vol.frames) < 10:
        return f"only {len(vol.frames)} slices, not a volume"
    n = vol.normal
    vol.frames.sort(key=lambda fr: float(np.dot(fr.position, n)))
    d = np.array([np.dot(fr.position, n) for fr in vol.frames])
    gaps = np.diff(d)
    if np.any(gaps < 1e-3):
        return "two slices share a position (mixed echoes/phases in one series)"
    med = float(np.median(gaps))
    if np.any(np.abs(gaps - med) > SPACING_TOLERANCE * med):
        return f"irregular slice spacing ({gaps.min():.2f}-{gaps.max():.2f} mm): missing slices?"
    step = vol.frames[-1].position - vol.frames[0].position
    cosang = abs(np.dot(step / np.linalg.norm(step), n))
    if np.degrees(np.arccos(min(1.0, cosang))) > MAX_TILT_DEG:
        return "slices are sheared (gantry tilt): not supported yet"
    return None


# ------------------------------------------------------------- pixel access


def load_pixels(vol: Volume) -> None:
    """Fill `vol.data` with modality values, slice by slice in sorted order."""
    out = np.empty((len(vol.frames), vol.rows, vol.cols), np.float32)
    cache: dict[Path, np.ndarray] = {}
    for k, fr in enumerate(vol.frames):
        if fr.frame is None:
            arr = pydicom.dcmread(fr.path).pixel_array
        else:
            if fr.path not in cache:
                cache = {fr.path: pydicom.dcmread(fr.path).pixel_array}
            arr = cache[fr.path][fr.frame]
        out[k] = arr.astype(np.float32) * fr.slope + fr.intercept
    vol.data = out


def _stored_range(ds: Dataset) -> tuple[int, int]:
    bits = int(ds.BitsStored)
    if int(ds.PixelRepresentation) == 1:
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return 0, (1 << bits) - 1


def to_stored(values: np.ndarray, fr: FrameRef, ds: Dataset, dtype) -> np.ndarray:
    lo, hi = _stored_range(ds)
    stored = np.rint((values - fr.intercept) / fr.slope)
    return np.clip(stored, lo, hi).astype(dtype)


def write_back(
    vol: Volume, changed: np.ndarray, out_path_for, tag_editor
) -> list[Path]:
    """Write every file of `vol` to `out_path_for(src)`, with edited slices.

    `changed` is a boolean per slice: only those slices' pixels are replaced.
    Every file is still passed through `tag_editor(ds)`, so the whole series
    carries the same de-identification attributes.
    """
    by_file: dict[Path, list[int]] = defaultdict(list)
    for k, fr in enumerate(vol.frames):
        by_file[fr.path].append(k)

    written = []
    for path, ks in by_file.items():
        ds = pydicom.dcmread(path)
        if any(changed[k] for k in ks):
            if ds.file_meta.TransferSyntaxUID.is_compressed:
                ds.decompress()  # decodes and switches to Explicit VR Little Endian
            arr = ds.pixel_array.copy()
            for k in ks:
                if not changed[k]:
                    continue
                fr = vol.frames[k]
                if fr.frame is None:
                    arr[...] = to_stored(vol.data[k], fr, ds, arr.dtype)
                else:
                    arr[fr.frame] = to_stored(vol.data[k], fr, ds, arr.dtype)
            ds.PixelData = arr.tobytes()
            ds["PixelData"].VR = "OW" if int(ds.BitsAllocated) > 8 else "OB"
            ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        tag_editor(ds)
        dst = out_path_for(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        ds.save_as(dst, enforce_file_format=True)
        written.append(dst)
    return written
