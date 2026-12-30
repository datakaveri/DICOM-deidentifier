"""
check_utility.py - did the face mask hit anything medically important?

Run it with the Python in your DICOM-deidentifier .venv
(python check_utility.py, or the Run button in VS Code).
Keep it in the same folder as face_select.py.

It asks for two folders:
  1. the ORIGINAL scan            e.g. ct_data/neck_ct
  2. the MASKED scan              e.g. ct_data/neck_ct_masked

Then it:
  A. finds exactly which voxels the mask changed (original vs masked);
  B. labels every organ in the ORIGINAL scan with TotalSegmentator
     (the free "total" model, run on your own computer, nothing is uploaded);
  C. prints, for each organ the mask touched, what % of it was masked,
     and flags important structures (brain, spinal cord, thyroid, vessels ...);
  D. (optional) labels the MASKED scan too and compares the outlines
     organ by organ with a Dice score (1.00 = identical), to show that
     AI analysis still works after masking.

Results are printed and saved as utility_report.json and utility_report.csv
in the masked scan's _report folder.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# Settings you may change
# ----------------------------------------------------------------------------
ORIGINAL_FOLDER = ""   # leave empty to pick in a window
MASKED_FOLDER = ""     # leave empty to pick in a window
COMPARE_AFTER = True   # step D: also segment the masked scan (takes as long again)
FAST = True            # True = 3 mm model (about 1 min on a laptop); False = 1.5 mm, slower

# Structures where ANY masking deserves a warning (TotalSegmentator names).
CRITICAL = [
    "brain", "spinal_cord", "thyroid_gland", "trachea", "esophagus",
    "common_carotid_artery_left", "common_carotid_artery_right",
    "brachiocephalic_trunk", "subclavian_artery_left", "subclavian_artery_right",
    "brachiocephalic_vein_left", "brachiocephalic_vein_right",
    "vertebrae_C1", "vertebrae_C2", "vertebrae_C3", "vertebrae_C4",
    "vertebrae_C5", "vertebrae_C6", "vertebrae_C7",
]

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import face_select as fs  # reuse its scan loader and folder picker
except ImportError:
    raise SystemExit("Put check_utility.py in the same folder as face_select.py.")

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402


def pick(prompt: str, preset: str) -> Path:
    if preset:
        return Path(preset).expanduser()
    fs.INPUT_FOLDER = ""
    if sys.platform == "darwin":
        import subprocess
        r = subprocess.run(["osascript", "-e", f'POSIX path of (choose folder with prompt "{prompt}")'],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return Path(r.stdout.strip())
    return Path(input(prompt + ": ").strip()).expanduser()


def no_usage_stats() -> None:
    """TotalSegmentator sends usage statistics online by default; switch that off."""
    from totalsegmentator.config import get_totalseg_dir, setup_totalseg
    setup_totalseg()
    cfg_file = get_totalseg_dir() / "config.json"
    cfg = json.loads(cfg_file.read_text())
    if cfg.get("send_usage_stats", True):
        cfg["send_usage_stats"] = False
        cfg_file.write_text(json.dumps(cfg, indent=4))


def segment(ras: np.ndarray, spacing) -> np.ndarray:
    """Label every voxel with an organ number (0 = none)."""
    from totalsegmentator.python_api import totalsegmentator
    img = nib.Nifti1Image(ras.astype(np.float32), np.diag([*spacing, 1.0]))
    out = totalsegmentator(img, None, task="total", fast=FAST, ml=True,
                           device="cpu", quiet=True, nr_thr_resamp=os.cpu_count() or 1,
                           nr_thr_saving=1)
    return np.asanyarray(out.dataobj).astype(np.int16)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * np.logical_and(a, b).sum() / s)


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)  # avoid repeated lines when TotalSegmentator forks
    try:
        import totalsegmentator  # noqa: F401
    except ImportError:
        raise SystemExit("TotalSegmentator is missing. Run this with the DICOM-deidentifier .venv.")
    from totalsegmentator.map_to_binary import class_map
    names = class_map["total"]

    orig_dir = pick("Pick the ORIGINAL scan folder", ORIGINAL_FOLDER)
    mask_dir = pick("Pick the MASKED scan folder", MASKED_FOLDER)
    print("Loading", orig_dir)
    orig = fs.Scan(orig_dir)
    print("Loading", mask_dir)
    masked = fs.Scan(mask_dir)
    if orig.ras.shape != masked.ras.shape:
        raise SystemExit("The two scans have different sizes; are they the same scan?")

    # A. what changed
    changed = orig.ras != masked.ras
    vox_ml = float(np.prod(orig.spacing)) / 1000.0
    print(f"\nA. The mask changed {int(changed.sum()):,} voxels ({changed.sum() * vox_ml:.0f} ml).")
    if not changed.any():
        raise SystemExit("Nothing changed between the two scans.")

    # B. organs in the original
    no_usage_stats()
    print("\nB. Labelling organs in the ORIGINAL scan with TotalSegmentator (about a minute) ...")
    seg = segment(orig.ras, orig.spacing)

    # C. how much of each organ was masked
    rows = []
    for lab in np.unique(seg[changed]):
        if lab == 0:
            continue
        organ = seg == lab
        hit = int(np.logical_and(organ, changed).sum())
        name = names.get(int(lab), f"label_{lab}")
        rows.append({"organ": name, "organ_ml": round(organ.sum() * vox_ml, 1),
                     "masked_ml": round(hit * vox_ml, 2),
                     "masked_pct": round(100.0 * hit / organ.sum(), 2),
                     "critical": name in CRITICAL})
    rows.sort(key=lambda r: (not r["critical"], -r["masked_pct"]))
    outside = int(np.logical_and(changed, seg == 0).sum())

    print("\nC. Organs the mask touched (% of that organ removed):")
    if not rows:
        print("   none - the mask only removed skin, fat and muscle that TotalSegmentator does not label.")
    for r in rows:
        flag = "  <-- CRITICAL" if r["critical"] else (
            "  (includes face bones: jaw, nose, cheekbones)" if r["organ"] == "skull" else "")
        print(f"   {r['organ']:<34} {r['masked_pct']:6.2f} %   ({r['masked_ml']} of {r['organ_ml']} ml){flag}")
    print(f"   (skin, fat, muscle and other unlabelled tissue: {outside * vox_ml:.0f} ml)")
    crit_hits = [r for r in rows if r["critical"]]
    print("\n   VERDICT:", "WARNING - critical structures were masked: "
          + ", ".join(r["organ"] for r in crit_hits) if crit_hits
          else "OK - no critical structure was masked.")

    # D. does AI analysis still work after masking?
    dice_rows = []
    if COMPARE_AFTER:
        print("\nD. Labelling organs in the MASKED scan to compare ...")
        seg2 = segment(masked.ras, masked.spacing)
        for lab in np.unique(seg):
            if lab == 0:
                continue
            a, b = seg == lab, seg2 == lab
            if a.sum() * vox_ml < 0.5:      # ignore tiny fragments
                continue
            dice_rows.append({"organ": names.get(int(lab), f"label_{lab}"),
                              "dice": round(dice(a, b), 3),
                              "critical": names.get(int(lab)) in CRITICAL})
        dice_rows.sort(key=lambda r: r["dice"])
        print("   Organ outlines before vs after (1.00 = identical); lowest first:")
        for r in dice_rows[:15]:
            flag = "  <-- CRITICAL" if r["critical"] and r["dice"] < 0.95 else ""
            print(f"   {r['organ']:<34} {r['dice']:.3f}{flag}")
        ok = [r for r in dice_rows if r["dice"] >= 0.95]
        print(f"   {len(ok)} of {len(dice_rows)} organs are segmented the same (Dice >= 0.95).")

    # save
    report_dir = mask_dir.parent / (mask_dir.name + "_report")
    report_dir.mkdir(exist_ok=True)
    report = {"original": str(orig_dir), "masked": str(mask_dir),
              "masked_ml": round(changed.sum() * vox_ml, 1),
              "unlabelled_tissue_ml": round(outside * vox_ml, 1),
              "organs_touched": rows, "critical_touched": [r["organ"] for r in crit_hits],
              "dice_before_after": dice_rows, "fast_model": FAST}
    (report_dir / "utility_report.json").write_text(json.dumps(report, indent=2))
    with open(report_dir / "utility_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["organ", "organ_ml", "masked_ml", "masked_pct", "critical"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved utility_report.json and utility_report.csv in {report_dir}")


if __name__ == "__main__":
    main()
