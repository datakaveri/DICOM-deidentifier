"""
mask_and_segment.py - select the face, mask it, then run TotalSegmentator
on the original and on the masked scan and show both side by side.

Run it with the Python in your DICOM-deidentifier .venv
(python mask_and_segment.py, or the Run button in VS Code).
Keep it next to face_select.py and check_utility.py.

  1. Pick the scan folder (e.g. ct_data/test_scans/tcga_thca/TCGA-DE-A4MC_2004-07-21).
  2. The face_select window opens: draw the two boxes, PREVIEW, SAVE,
     then CLOSE the window.
  3. TotalSegmentator labels every organ in the ORIGINAL scan and in your
     MASKED scan (about a minute each, on your computer, nothing uploaded).
  4. A window shows the two results side by side, organs in colour,
     with your mask outlined in red. The organ table is printed.

Saved in <scan>_masked_report/:
  segmentation_comparison.png   the side-by-side picture
  seg_original.nii.gz           TotalSegmentator labels for the original
  seg_masked.nii.gz             TotalSegmentator labels for the masked scan
  segmentation_table.csv        per organ: size, % masked, Dice before/after
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

INPUT_FOLDER = ""   # leave empty to pick in a window

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import check_utility as cu
    import face_select as fs
except ImportError:
    raise SystemExit("Put mask_and_segment.py next to face_select.py and check_utility.py.")

import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402


def label_colours(n: int = 200) -> ListedColormap:
    rng = np.random.default_rng(7)
    cols = rng.uniform(0.25, 1.0, size=(n, 4))
    cols[:, 3] = 0.55
    cols[0] = (0, 0, 0, 0)          # background transparent
    return ListedColormap(cols)


def show_slices(ax, ct, seg, mask, axis, index, sp, title, names, cmap):
    take = lambda a: np.take(a, index, axis=axis)
    img, lab, m = take(ct), take(seg), take(mask)
    # put the patient's head up and the face to the right / towards you
    if axis == 0:        # sagittal: rows z, cols y
        img, lab, m = img.T, lab.T, m.T
        ext = [0, ct.shape[1] * sp[1], 0, ct.shape[2] * sp[2]]
    elif axis == 1:      # coronal: rows z, cols x
        img, lab, m = img.T, lab.T, m.T
        ext = [ct.shape[0] * sp[0], 0, 0, ct.shape[2] * sp[2]]
    else:                # axial: rows y, cols x
        img, lab, m = img.T, lab.T, m.T
        ext = [ct.shape[0] * sp[0], 0, 0, ct.shape[1] * sp[1]]
    ax.imshow(np.clip(img, -200, 400), cmap="gray", origin="lower", extent=ext)
    ax.imshow(lab, cmap=cmap, vmin=0, vmax=cmap.N - 1, origin="lower", extent=ext,
              interpolation="nearest")
    if m.any():
        ax.contour(m.astype(float), levels=[0.5], colors="red", linewidths=1.2,
                   origin="lower", extent=ext)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]), ax.set_yticks([])


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    from totalsegmentator.map_to_binary import class_map
    names = class_map["total"]

    # 1-2. select and mask ---------------------------------------------------
    folder = Path(INPUT_FOLDER).expanduser() if INPUT_FOLDER else fs.pick_folder()
    print("Loading", folder, "...")
    orig = fs.Scan(folder)
    started = time.time()
    print("Draw the two boxes, PREVIEW, SAVE, then CLOSE the window.")
    fs.run_window(orig)
    masked_dir = folder.parent / (folder.name + "_masked")
    saved = masked_dir.parent / (masked_dir.name + "_report") / "report.json"
    if not saved.exists() or saved.stat().st_mtime < started - 1:
        raise SystemExit("The window was closed without SAVE. Nothing to compare.")
    masked = fs.Scan(masked_dir)
    sp = orig.spacing
    mask = orig.ras != masked.ras
    vox_ml = float(np.prod(sp)) / 1000.0

    # 3. TotalSegmentator on both ------------------------------------------
    cu.no_usage_stats()
    print("TotalSegmentator on the ORIGINAL scan (about a minute) ...")
    seg_o = cu.segment(orig.ras, sp)
    print("TotalSegmentator on the MASKED scan (about a minute) ...")
    seg_m = cu.segment(masked.ras, sp)

    report_dir = masked_dir.parent / (masked_dir.name + "_report")
    report_dir.mkdir(exist_ok=True)
    aff = np.diag([*sp, 1.0])
    nib.save(nib.Nifti1Image(seg_o, aff), report_dir / "seg_original.nii.gz")
    nib.save(nib.Nifti1Image(seg_m, aff), report_dir / "seg_masked.nii.gz")

    # table ----------------------------------------------------------------
    rows = []
    for lab in np.unique(seg_o):
        if lab == 0:
            continue
        a = seg_o == lab
        if a.sum() * vox_ml < 0.5:
            continue
        name = names.get(int(lab), f"label_{lab}")
        rows.append({"organ": name, "critical": name in cu.CRITICAL,
                     "size_ml": round(a.sum() * vox_ml, 1),
                     "masked_pct": round(100.0 * (a & mask).sum() / a.sum(), 2),
                     "dice_before_after": round(cu.dice(a, seg_m == lab), 3)})
    rows.sort(key=lambda r: (-r["masked_pct"], r["dice_before_after"]))
    with open(report_dir / "segmentation_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nMask removed {mask.sum() * vox_ml:.0f} ml.")
    print(f"{'organ':<32} {'size ml':>8} {'% masked':>9} {'Dice':>6}")
    for r in rows:
        if r["masked_pct"] > 0 or r["dice_before_after"] < 0.95:
            flag = "  <-- critical" if r["critical"] and r["masked_pct"] > 0 else ""
            print(f"{r['organ']:<32} {r['size_ml']:>8} {r['masked_pct']:>8.2f}% {r['dice_before_after']:>6.3f}{flag}")
    same = sum(r["dice_before_after"] >= 0.95 for r in rows)
    crit = [r["organ"] for r in rows if r["critical"] and r["masked_pct"] > 0]
    print(f"\n{same} of {len(rows)} organs are segmented the same after masking (Dice >= 0.95).")
    print("Critical structures masked:", ", ".join(crit) if crit else "none")

    # 4. side-by-side picture ------------------------------------------------
    idx = np.argwhere(mask)
    cx = orig.ras.shape[0] // 2                       # midline, for the side view
    cy = int(np.median(idx[:, 1]))                    # through the masked face region
    cz = int(np.median(idx[:, 2]))
    cmap = label_colours()
    views = [(0, cx, "Side (midline)"), (1, cy, "Front (through the face)"),
             (2, cz, "Top-down (through the face)")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    for c, (axis, i, vname) in enumerate(views):
        show_slices(axes[0, c], orig.ras, seg_o, np.zeros_like(mask), axis, i, sp,
                    f"ORIGINAL + TotalSegmentator\n{vname}", names, cmap)
        show_slices(axes[1, c], masked.ras, seg_m, mask, axis, i, sp,
                    f"MASKED + TotalSegmentator (red = your mask)\n{vname}", names, cmap)
    fig.suptitle(f"{folder.name}:  {same}/{len(rows)} organs unchanged;  critical masked: "
                 f"{', '.join(crit) if crit else 'none'}", fontsize=12)
    fig.tight_layout()
    out_png = report_dir / "segmentation_comparison.png"
    fig.savefig(out_png, dpi=110)
    print(f"\nSaved in {report_dir}:\n  segmentation_comparison.png, seg_original.nii.gz, "
          "seg_masked.nii.gz, segmentation_table.csv")
    plt.show()


if __name__ == "__main__":
    main()
