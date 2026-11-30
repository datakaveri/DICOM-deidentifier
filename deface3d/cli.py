"""python -m deface3d INPUT OUTPUT: remove faces from CT/MR volumes stored as DICOM.

INPUT is a folder of DICOM files (any nesting; one or more series, each a
folder of single-slice files or a multi-frame file) or a single multi-frame
file. OUTPUT mirrors INPUT's layout. Reports (manifest.json and before/after
renders) go to --report-dir, which defaults to OUTPUT/../<name>_report so the
output folder holds only DICOM.

A volume's files are written only when the face check passes. Files that
are not part of a usable volume are dropped and listed in the manifest
(--keep-unprocessed copies them unchanged instead).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import secrets
import shutil
import time
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.uid import generate_uid

from . import engines, render
from .volume import Volume, discover, load_pixels, write_back

log = logging.getLogger("deface3d")

# CID 7050: 113101 is Clean Pixel Data, 113102 is Clean Recognizable Visual Features.
CODE_CLEAN_VISUAL = ("113102", "DCM", "Clean Recognizable Visual Features Option")
UID_TAGS = (
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "FrameOfReferenceUID",
)


def tag_editor(method_text: str, uid_key: bytes | None):
    def edit(ds: Dataset) -> None:
        ds.RecognizableVisualFeatures = "NO"
        raw = ds.get("DeidentificationMethod")
        methods = [] if not raw else [raw] if isinstance(raw, str) else list(raw)
        if method_text not in methods:
            methods.append(method_text)
        ds.DeidentificationMethod = methods
        seq = ds.get("DeidentificationMethodCodeSequence") or Sequence()
        if not any(
            getattr(it, "CodeValue", None) == CODE_CLEAN_VISUAL[0] for it in seq
        ):
            item = Dataset()
            item.CodeValue, item.CodingSchemeDesignator, item.CodeMeaning = (
                CODE_CLEAN_VISUAL
            )
            seq.append(item)
        ds.DeidentificationMethodCodeSequence = seq
        if uid_key is not None:
            for kw in UID_TAGS:
                if kw in ds:
                    new = generate_uid(
                        entropy_srcs=[
                            hmac.new(
                                uid_key, str(ds[kw].value).encode(), hashlib.sha256
                            ).hexdigest()
                        ]
                    )
                    ds[kw].value = new
                    if kw == "SOPInstanceUID":
                        ds.file_meta.MediaStorageSOPInstanceUID = new

    return edit


def process_volume(
    vol: Volume, args, detector, out_path_for, report_dir: Path, uid_key
) -> dict:
    t0 = time.time()
    rec = {
        "series": vol.series_uid,
        "description": vol.description,
        "modality": vol.modality,
        "shape": [len(vol.frames), vol.rows, vol.cols],
        "multiframe": vol.is_multiframe,
        "files": len({f.path for f in vol.frames}),
    }
    load_pixels(vol)
    original = vol.data.copy()

    if vol.modality not in ("CT", "MR"):
        rec["status"] = "skipped_modality"
        return rec

    engine = args.engine
    if engine == "auto":
        engine = "ts-face" if _has_ts_licence() else "shear"

    t = time.time()
    if engine == "ts-face":
        region = engines.ts_face_region(vol, dilate_mm=args.dilate_mm)
        sup_range = None
    else:
        brain = engines.brain_mask(vol)
        region = engines.shear_region(
            vol, brain, buffer_mm=args.buffer_mm, chin_mm=args.chin_mm
        )
        br = region.notes.get("brain_sup_range_mm")
        floor = region.notes.get("s_floor_mm", br[0] - args.chin_mm) if br else None
        sup_range = (min(floor, br[0] - args.chin_mm) - 40, br[1] + 15) if br else None
    rec["segment_s"] = round(time.time() - t, 1)
    rec["engine"] = engine
    rec["engine_notes"] = region.notes

    # Before: what an attacker could render from the original pixels.
    vol.data = original
    before = render.check(vol, detector, sup_range)
    vol.data = original.copy()

    if region.notes.get("status") != "ok":
        # No head or no face found. Pass through only if the original shows no face.
        rec["face_before"] = {v.view: v.faces for v in before}
        render.save_panel(before, None, report_dir / f"{_safe(vol)}.png")
        if any(v.faces for v in before):
            rec["status"] = "FAILED_face_visible_but_not_segmented"
            return rec
        rec["status"] = "passthrough_no_head"
        changed = np.zeros(len(vol.frames), bool)
        write_back(
            vol, changed, out_path_for, tag_editor("no face in field of view", uid_key)
        )
        rec["seconds"] = round(time.time() - t0, 1)
        return rec

    changed = engines.apply(vol, region)
    after = render.check(vol, detector, sup_range)
    render.save_panel(before, after, report_dir / f"{_safe(vol)}.png")
    rec["face_before"] = {v.view: v.faces for v in before}
    rec["face_after"] = {v.view: v.faces for v in after}
    rec["slices_changed"] = int(changed.sum())

    if any(v.faces for v in after) and not args.force:
        rec["status"] = "FAILED_face_still_detected"
        rec["seconds"] = round(time.time() - t0, 1)
        return rec
    if not any(v.faces for v in before):
        rec["warning"] = (
            "detector found no face before defacing either: the check proves little here"
        )

    method = f"Face removed ({engine}, deface3d 0.1)"
    write_back(vol, changed, out_path_for, tag_editor(method, uid_key))
    rec["status"] = "defaced"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def _safe(vol: Volume) -> str:
    return hashlib.sha1(vol.key.encode()).hexdigest()[:12]


def _has_ts_licence() -> bool:
    try:
        from totalsegmentator.config import has_valid_license_offline

        return has_valid_license_offline()[0] == "valid_license"
    except Exception:
        return False


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--report-dir", type=Path)
    p.add_argument("--engine", choices=["auto", "shear", "ts-face"], default="auto")
    p.add_argument(
        "--buffer-mm",
        type=float,
        default=8.0,
        help="shear: margin in front of the brain",
    )
    p.add_argument(
        "--chin-mm",
        type=float,
        default=75.0,
        help="shear: how far below the brain to cut",
    )
    p.add_argument(
        "--dilate-mm", type=float, default=4.0, help="ts-face: grow the face mask"
    )
    p.add_argument(
        "--remap-uids",
        action="store_true",
        help="consistent new Study/Series/SOP/FoR UIDs",
    )
    p.add_argument("--keep-unprocessed", action="store_true")
    p.add_argument(
        "--force",
        action="store_true",
        help="write even if a face is still detected (debug)",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    root = args.input.resolve()
    out = args.output.resolve()
    report_dir = (args.report_dir or out.parent / f"{out.name}_report").resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    base = root if root.is_dir() else root.parent

    def out_path_for(src: Path) -> Path:
        return out / src.resolve().relative_to(base)

    uid_key = secrets.token_bytes(32) if args.remap_uids else None
    t0 = time.time()
    volumes, skipped = discover(root)
    log.info(
        "%d volume(s), %d file(s) not usable as a volume", len(volumes), len(skipped)
    )
    detector = render.FaceDetector()

    results = []
    for vol in volumes:
        log.info(
            "volume %s %s: %d slices (%s)",
            vol.modality,
            vol.description,
            len(vol.frames),
            "multi-frame" if vol.is_multiframe else "files",
        )
        try:
            rec = process_volume(vol, args, detector, out_path_for, report_dir, uid_key)
        except Exception as exc:
            log.exception("volume failed")
            rec = {
                "series": vol.series_uid,
                "status": "ERROR",
                "error": f"{exc.__class__.__name__}: {exc}",
            }
        log.info("  -> %s", rec.get("status"))
        results.append(rec)
        vol.data = None

    for s in skipped:
        if args.keep_unprocessed:
            dst = out_path_for(s.path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s.path, dst)

    manifest = {
        "input": str(root),
        "output": str(out),
        "seconds": round(time.time() - t0, 1),
        "volumes": results,
        "unprocessed": [
            {
                "file": str(s.path.relative_to(base)),
                "reason": s.reason,
                "action": "copied" if args.keep_unprocessed else "dropped",
            }
            for s in skipped
        ],
    }
    (report_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str)
    )
    ok = all(
        r.get("status") in ("defaced", "passthrough_no_head", "skipped_modality")
        for r in results
    )
    log.info("done in %.1fs; report: %s", time.time() - t0, report_dir)
    return 0 if ok and results else 1


if __name__ == "__main__":
    raise SystemExit(main())
