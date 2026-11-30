"""Convert a folder of single-slice CT/MR files into ONE multi-frame file.

Uses highdicom's Legacy Converted Enhanced CT/MR Image IODs, the standard
way to pack a classic series into a multi-frame object. Used to test the
"one big DICOM" input shape when no native Enhanced data is at hand.

    python scripts/to_multiframe.py SERIES_DIR OUT_FILE
"""

import sys
from pathlib import Path

import highdicom as hd
import pydicom
from pydicom.uid import generate_uid

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
slices = [pydicom.dcmread(p) for p in sorted(src.iterdir()) if p.is_file()]
modality = slices[0].Modality
cls = {
    "CT": hd.legacy.LegacyConvertedEnhancedCTImage,
    "MR": hd.legacy.LegacyConvertedEnhancedMRImage,
}[modality]
mf = cls(
    legacy_datasets=slices,
    series_instance_uid=generate_uid(),
    series_number=999,
    sop_instance_uid=generate_uid(),
    instance_number=1,
)
dst.parent.mkdir(parents=True, exist_ok=True)
mf.save_as(dst)
print(dst, mf.NumberOfFrames, "frames")
