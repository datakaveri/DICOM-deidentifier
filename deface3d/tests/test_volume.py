"""Volume assembly and write-back on synthetic CT, for both input shapes."""

import random
from pathlib import Path

import highdicom as hd
import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from deface3d.volume import discover, load_pixels, write_back

N, R, C = 16, 24, 20
SPACING = 2.5


def make_series(folder: Path, n=N, gap_at=None) -> list[Path]:
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    paths = []
    order = list(range(n))
    random.Random(0).shuffle(order)  # file names say nothing about order
    for name_idx, k in enumerate(order):
        if gap_at is not None and k == gap_at:
            continue
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = (
            CTImageStorage,
            meta.MediaStorageSOPInstanceUID,
        )
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = (
            study,
            series,
            frame,
        )
        ds.Modality, ds.PatientName, ds.PatientID = "CT", "Test^Patient", "123"
        ds.SeriesDescription = "synthetic"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.ImagePositionPatient = [-30.0, -25.0, -100.0 + k * SPACING]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [0.8, 0.9]
        ds.SliceThickness = SPACING
        ds.InstanceNumber = name_idx + 1
        ds.Rows, ds.Columns = R, C
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = (
            16,
            12,
            11,
            0,
        )
        ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType = 1, -1024, "HU"
        ds.AcquisitionNumber = 1
        arr = np.full((R, C), 1024 + k * 10, np.uint16)  # HU = 10 * slice index
        ds.PixelData = arr.tobytes()
        p = folder / f"IM{name_idx:04d}.dcm"
        ds.save_as(p, enforce_file_format=True)
        paths.append(p)
    return paths


def test_slices_sorted_by_position_not_name(tmp_path):
    make_series(tmp_path)
    vols, skipped = discover(tmp_path)
    assert len(vols) == 1 and not skipped
    v = vols[0]
    load_pixels(v)
    assert v.data.shape == (N, R, C)
    assert np.allclose(v.data[:, 0, 0], np.arange(N) * 10)  # HU follows position
    assert np.allclose(v.slice_step, [0, 0, SPACING])
    # index (j, i, k) -> LPS: column j moves along x by 0.9 mm, row i along y by 0.8 mm
    a = v.affine_lps()
    assert np.allclose(
        a @ [2, 3, 4, 1], [-30 + 2 * 0.9, -25 + 3 * 0.8, -100 + 4 * SPACING, 1]
    )


def test_missing_slice_is_refused(tmp_path):
    make_series(tmp_path, gap_at=7)
    vols, skipped = discover(tmp_path)
    assert not vols
    assert all("irregular slice spacing" in s.reason for s in skipped)


def _edit_slice(v, k):
    changed = np.zeros(len(v.frames), bool)
    v.data[k] = -1000.0
    changed[k] = True
    return changed


def test_write_back_single_frame_files(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    make_series(src)
    v = discover(src)[0][0]
    load_pixels(v)
    target = v.frames[5].path
    changed = _edit_slice(v, 5)
    write_back(
        v,
        changed,
        lambda p: out / p.name,
        lambda ds: setattr(ds, "RecognizableVisualFeatures", "NO"),
    )
    edited = pydicom.dcmread(out / target.name)
    assert np.all(edited.pixel_array.astype(float) - 1024 == -1000)
    assert edited.RecognizableVisualFeatures == "NO"
    other = pydicom.dcmread(out / v.frames[6].path.name)
    assert np.all(other.pixel_array.astype(float) - 1024 == 60)


def test_multiframe_file_round_trip(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    paths = make_series(src)
    mf = hd.legacy.LegacyConvertedEnhancedCTImage(
        legacy_datasets=[pydicom.dcmread(p) for p in paths],
        series_instance_uid=generate_uid(),
        series_number=9,
        sop_instance_uid=generate_uid(),
        instance_number=1,
    )
    mf_dir = tmp_path / "mf"
    mf_dir.mkdir()
    mf.save_as(mf_dir / "volume.dcm")

    vols, skipped = discover(mf_dir)
    assert len(vols) == 1 and not skipped
    v = vols[0]
    assert v.is_multiframe and len(v.frames) == N
    load_pixels(v)
    assert np.allclose(v.data[:, 0, 0], np.arange(N) * 10)

    changed = _edit_slice(v, 3)
    frame_index = v.frames[3].frame
    out = tmp_path / "out"
    write_back(v, changed, lambda p: out / p.name, lambda ds: None)
    arr = pydicom.dcmread(out / "volume.dcm").pixel_array
    assert arr.shape[0] == N
    hu = arr.astype(float) - 1024
    assert np.all(hu[frame_index] == -1000)
    untouched = [f for f in range(N) if f != frame_index]
    assert not np.any(hu[untouched] == -1000)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
