"""
compare_methods.py - the existing plane cut vs your guided mask, on the same scan.

Run it with the Python in your DICOM-deidentifier .venv
(python compare_methods.py, or the Run button in VS Code).
Keep it in the same folder as face_select.py and check_utility.py.

It needs three folders of the SAME scan:
  1. ORIGINAL                          e.g. ct_data/neck_ct
  2. made by the existing tool         e.g. ct_data/neck_ct_defaced   (python -m deface3d ...)
  3. made by face_select.py            e.g. ct_data/neck_ct_masked

It writes to ct_data/comparison/:
  comparison_views.png   3 rows (original / plane cut / guided mask) x 5 angles
  comparison.csv         one row per organ: % masked and Dice for each method
  comparison.txt         the summary printed below
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# Settings you may change
# ----------------------------------------------------------------------------
ORIGINAL_FOLDER = "~/ct_data/neck_ct"
PLANE_CUT_FOLDER = "~/ct_data/neck_ct_defaced"
GUIDED_FOLDER = "~/ct_data/neck_ct_masked"
OUT_FOLDER = "~/ct_data/comparison"
RUN_ORGAN_CHECK = True     # False = pictures and volumes only (fast, no TotalSegmentator)
ANGLES = [-90, -45, 0, 45, 90]

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import check_utility as cu
    import face_select as fs
except ImportError:
    raise SystemExit("Put compare_methods.py next to face_select.py and check_utility.py.")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

def main() -> None:
    compare(ORIGINAL_FOLDER, PLANE_CUT_FOLDER, GUIDED_FOLDER, OUT_FOLDER)


def compare(original, plane_cut, guided, out_folder) -> dict:
    """Compare both methods on one scan. Returns a summary per method."""
    global METHODS
    METHODS = [("Plane cut (existing)", plane_cut), ("Guided mask (mine)", guided)]
    sys.stdout.reconfigure(line_buffering=True)
    out = Path(out_folder).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print("Loading original ...")
    orig = fs.Scan(Path(original).expanduser())
    sp = orig.spacing
    vox_ml = float(np.prod(sp)) / 1000.0
    body0 = fs.body_mask(orig.ras, orig.modality)

    scans, changed = {}, {}
    for name, folder in METHODS:
        print(f"Loading {name} ...")
        s = fs.Scan(Path(folder).expanduser())
        if s.ras.shape != orig.ras.shape:
            raise SystemExit(f"{folder} is not the same scan as the original (different size).")
        scans[name] = s
        changed[name] = s.ras != orig.ras

    # ---- 1. pictures -------------------------------------------------------
    print("Rendering pictures ...")
    rows = [("Original", body0)] + [(n, body0 & ~changed[n]) for n, _ in METHODS]
    fig, axes = plt.subplots(len(rows), len(ANGLES), figsize=(3 * len(ANGLES), 3.3 * len(rows)))
    for r, (label, body) in enumerate(rows):
        for c, a in enumerate(ANGLES):
            img = fs.angled_view(body, sp, a)
            ext = [0, img.shape[1] * sp[1], 0, img.shape[0] * sp[2]]
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", origin="lower", extent=ext, aspect="equal")
            ax.invert_xaxis()
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{a} deg")
            if c == 0:
                ax.set_ylabel(label, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "comparison_views.png", dpi=110)
    plt.close(fig)

    # ---- 2. how much each removed -----------------------------------------
    lines = ["", "VOLUME REMOVED"]
    for n, _ in METHODS:
        lines.append(f"  {n:<24} {changed[n].sum() * vox_ml:8.0f} ml")

    # ---- 3. organs hit, and does AI analysis still work -------------------
    organ_rows = []
    if RUN_ORGAN_CHECK:
        from totalsegmentator.map_to_binary import class_map
        names = class_map["total"]
        cu.no_usage_stats()
        print("Labelling organs in the original (about a minute) ...")
        seg0 = cu.segment(orig.ras, sp)
        segs = {}
        for n, _ in METHODS:
            print(f"Labelling organs after {n} (about a minute) ...")
            segs[n] = cu.segment(scans[n].ras, sp)
        for lab in np.unique(seg0):
            if lab == 0:
                continue
            organ = seg0 == lab
            if organ.sum() * vox_ml < 0.5:
                continue
            name = names.get(int(lab), f"label_{lab}")
            row = {"organ": name, "critical": name in cu.CRITICAL,
                   "organ_ml": round(organ.sum() * vox_ml, 1)}
            for n, _ in METHODS:
                row[f"{n} % masked"] = round(100.0 * (organ & changed[n]).sum() / organ.sum(), 2)
                row[f"{n} Dice"] = round(cu.dice(organ, segs[n] == lab), 3)
            organ_rows.append(row)
        organ_rows.sort(key=lambda r: -max(r[f"{n} % masked"] for n, _ in METHODS))

        a, b = (n for n, _ in METHODS)
        lines += ["", "ORGANS TOUCHED (% of organ removed)",
                  f"  {'organ':<30} {'plane cut':>10} {'guided':>10}"]
        for r in organ_rows:
            if r[f"{a} % masked"] == 0 and r[f"{b} % masked"] == 0:
                continue
            flag = "  <-- critical" if r["critical"] else ""
            lines.append(f"  {r['organ']:<30} {r[f'{a} % masked']:9.2f}% {r[f'{b} % masked']:9.2f}%{flag}")
        lines += ["", "AI ANALYSIS STILL WORKS? organs segmented the same after masking (Dice >= 0.95)"]
        for n, _ in METHODS:
            ok = sum(r[f"{n} Dice"] >= 0.95 for r in organ_rows)
            crit = [r["organ"] for r in organ_rows if r["critical"] and r[f"{n} % masked"] > 0]
            lines.append(f"  {n:<24} {ok} of {len(organ_rows)} organs;  critical structures masked: "
                         + (", ".join(crit) if crit else "none"))
        with open(out / "comparison.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(organ_rows[0].keys()))
            w.writeheader()
            w.writerows(organ_rows)

    summary = {}
    for n, _ in METHODS:
        summary[n] = {"removed_ml": round(float(changed[n].sum() * vox_ml), 1)}
        if organ_rows:
            summary[n]["critical_masked"] = [r["organ"] for r in organ_rows
                                             if r["critical"] and r[f"{n} % masked"] > 0]
            summary[n]["organs_same"] = sum(r[f"{n} Dice"] >= 0.95 for r in organ_rows)
            summary[n]["organs_total"] = len(organ_rows)
            summary[n]["face_bones_pct"] = next((r[f"{n} % masked"] for r in organ_rows
                                                 if r["organ"] == "skull"), 0.0)
    text = "\n".join(lines)
    print(text)
    (out / "comparison.txt").write_text(text + "\n")
    print(f"\nSaved comparison_views.png, comparison.txt"
          f"{' and comparison.csv' if organ_rows else ''} in {out}")
    return summary


if __name__ == "__main__":
    main()
