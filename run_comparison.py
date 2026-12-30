"""
run_comparison.py - existing tool vs your guided mask, on every downloaded scan.

Run it with the Python in your DICOM-deidentifier .venv
(python run_comparison.py, or the Run button in VS Code).
Keep it in the DICOM-deidentifier folder next to face_select.py,
check_utility.py and compare_methods.py.

For each scan in ~/ct_data/test_scans (downloaded by get_test_scans.py):
  1. EXISTING TOOL  runs automatically (python -m deface3d), which uses
                    TotalSegmentator to find the brain and cuts in front of it.
                    Output: <scan>_defaced
  2. YOUR TOOL      the face_select window opens: draw the two boxes,
                    PREVIEW, SAVE, then close the window.
                    Output: <scan>_masked
  3. COMPARE        TotalSegmentator labels the organs in the original and in
                    both outputs, and the two methods are compared.
                    Output: ~/ct_data/comparison/<scan>/

Steps already done are skipped, so you can stop and re-run any time.
At the end, ~/ct_data/comparison/summary.csv has one row per scan.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# Settings you may change
# ----------------------------------------------------------------------------
SCANS_FOLDER = Path.home() / "ct_data" / "test_scans"
OUT_FOLDER = Path.home() / "ct_data" / "comparison"
ONLY = []          # e.g. ["TCGA-DE-A4MC_2004-07-21"] to do just these; empty = all

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import compare_methods as cm
    import face_select as fs
except ImportError:
    raise SystemExit("Put run_comparison.py next to face_select.py, check_utility.py and compare_methods.py.")

SUFFIXES = ("_defaced", "_masked", "_report")


def find_scans() -> list[Path]:
    scans = []
    for d in sorted(SCANS_FOLDER.rglob("*")):
        if not d.is_dir() or d.name.endswith(SUFFIXES) or "_defaced_" in d.name or "_masked_" in d.name:
            continue
        if any(f.is_file() for f in d.iterdir()):
            if not ONLY or d.name in ONLY:
                scans.append(d)
    return scans


def run_existing_tool(scan: Path) -> Path | None:
    out = scan.parent / (scan.name + "_defaced")
    if out.exists() and any(out.iterdir()):
        print("   existing tool: already done")
        return out
    print("   existing tool: running deface3d (30-60 s) ...")
    r = subprocess.run([sys.executable, "-m", "deface3d", str(scan), str(out)], cwd=HERE)
    if r.returncode != 0 or not out.exists() or not any(out.iterdir()):
        print(f"   existing tool REFUSED or failed on this scan; see {out}_report/manifest.json")
        return None
    return out


def run_your_tool(scan: Path) -> Path | None:
    out = scan.parent / (scan.name + "_masked")
    if out.exists() and any(out.iterdir()):
        print("   your tool: already done")
        return out
    print("   your tool: draw the two boxes, PREVIEW, SAVE, then CLOSE the window ...")
    s = fs.Scan(scan)
    fs.run_window(s)          # returns when you close the window
    if not out.exists():
        print("   your tool: window closed without SAVE; skipping this scan")
        return None
    return out


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    scans = find_scans()
    if not scans:
        raise SystemExit(f"No scans found in {SCANS_FOLDER}. Run get_test_scans.py first.")
    print(f"Found {len(scans)} scans.\n")
    results = []
    for i, scan in enumerate(scans, 1):
        print(f"[{i}/{len(scans)}] {scan.parent.name} / {scan.name}")
        try:
            defaced = run_existing_tool(scan)
            masked = run_your_tool(scan) if defaced is not None else None
            if defaced is None or masked is None:
                results.append({"scan": scan.name, "note": "skipped"})
                continue
            print("   comparing with TotalSegmentator (3-5 min) ...")
            summary = cm.compare(scan, defaced, masked, OUT_FOLDER / scan.name)
        except SystemExit as e:          # e.g. a scan the loader refuses
            print("   skipped:", e)
            results.append({"scan": scan.name, "note": f"skipped: {e}"})
            continue
        row = {"scan": scan.name, "collection": scan.parent.name, "note": ""}
        for method, key in [("Plane cut (existing)", "plane"), ("Guided mask (mine)", "guided")]:
            m = summary[method]
            row[f"{key}_removed_ml"] = m["removed_ml"]
            row[f"{key}_face_bones_pct"] = m.get("face_bones_pct")
            row[f"{key}_critical_masked"] = "; ".join(m.get("critical_masked", [])) or "none"
            row[f"{key}_organs_same"] = f"{m.get('organs_same')}/{m.get('organs_total')}"
        results.append(row)
        print()

    OUT_FOLDER.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in results for k in r}, key=lambda k: (k not in ("scan", "collection"), k))
    with open(OUT_FOLDER / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    print("\n================ SUMMARY ================")
    print(f"{'scan':<36} {'removed ml (plane / guided)':>28} {'critical hit (plane / guided)':>32}")
    for r in results:
        if r.get("note"):
            print(f"{r['scan']:<36} {r['note']}")
            continue
        print(f"{r['scan']:<36} {r['plane_removed_ml']:>12} / {r['guided_removed_ml']:<12} "
              f"{r['plane_critical_masked']:>15} / {r['guided_critical_masked']}")
    print(f"\nPer-scan pictures and tables: {OUT_FOLDER}/<scan>/")
    print(f"All scans in one table:       {OUT_FOLDER / 'summary.csv'}")


if __name__ == "__main__":
    main()
