"""
get_test_scans.py - download public CT scans that still show the face.

Run it with the Python in your DICOM-deidentifier .venv
(python get_test_scans.py, or the Run button in VS Code).

Scans come from the NCI Imaging Data Commons (free, CC BY licences) and are
saved as one folder per scan under ~/ct_data/test_scans/<collection>/,
ready to open in face_select.py.
"""

import subprocess
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# Settings you may change
# ----------------------------------------------------------------------------
SCANS_PER_COLLECTION = 5          # how many scans to fetch from each collection
DEST = Path.home() / "ct_data" / "test_scans"

# collection id in IDC  ->  (what it is, extra SQL filter on the series)
COLLECTIONS = {
    "lung_pet_ct_dx": ("Whole-body PET-CT, head included (CC BY 4.0)",
                       "lower(SeriesDescription) LIKE '%wb%' AND lower(SeriesDescription) NOT LIKE '%range%'"),
    "acrin_nsclc_fdg_pet": ("Whole-body PET-CT, head included; many patients scanned twice (CC BY 3.0)",
                            "SeriesDescription LIKE 'CT Atten Cor Head In%'"),
    "tcga_thca": ("Neck CT of thyroid patients, face included (CC BY 3.0)",
                  "lower(SeriesDescription) LIKE '%neck%' AND lower(SeriesDescription) NOT LIKE '%sag%' "
                  "AND lower(SeriesDescription) NOT LIKE '%cor%'"),
}

try:
    from idc_index import index
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "idc-index"])
    from idc_index import index


def main() -> None:
    client = index.IDCClient()
    total = 0
    for coll, (about, where) in COLLECTIONS.items():
        print(f"\n== {coll}: {about}")
        q = f"""
            SELECT PatientID, StudyDate, SeriesInstanceUID, instanceCount, series_size_MB
            FROM index
            WHERE collection_id = '{coll}' AND Modality = 'CT'
              AND instanceCount BETWEEN 80 AND 400 AND {where}
            QUALIFY row_number() OVER (PARTITION BY PatientID, StudyDate ORDER BY instanceCount) = 1
            ORDER BY PatientID, StudyDate
            LIMIT {SCANS_PER_COLLECTION}
        """
        df = client.sql_query(q)
        for r in df.itertuples():
            name = f"{r.PatientID}_{r.StudyDate}"
            out = DEST / coll / name
            if out.exists() and any(out.iterdir()):
                print(f"   already have {name}")
                continue
            out.mkdir(parents=True, exist_ok=True)
            print(f"   downloading {name}  ({r.instanceCount} slices, {r.series_size_MB:.0f} MB)")
            client.download_from_selection(seriesInstanceUID=[r.SeriesInstanceUID],
                                           downloadDir=str(out), dirTemplate="",
                                           show_progress_bar=False)
            total += 1
    print(f"\nDone. {total} new scans in {DEST}")


if __name__ == "__main__":
    main()
