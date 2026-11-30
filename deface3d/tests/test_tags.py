from pydicom.dataset import Dataset, FileMetaDataset

from deface3d.cli import tag_editor


def _ds(**kw):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.SOPInstanceUID = "1.2.3.4"
    ds.SeriesInstanceUID = "1.2.3"
    for k, v in kw.items():
        setattr(ds, k, v)
    return ds


def test_single_method_string_is_appended_not_split():
    ds = _ds(DeidentificationMethod="Per DICOM PS 3.15 AnnexE")
    tag_editor("Face removed (shear)", None)(ds)
    assert list(ds.DeidentificationMethod) == [
        "Per DICOM PS 3.15 AnnexE",
        "Face removed (shear)",
    ]
    assert ds.RecognizableVisualFeatures == "NO"
    assert [i.CodeValue for i in ds.DeidentificationMethodCodeSequence] == ["113102"]


def test_code_not_duplicated():
    ds = _ds()
    edit = tag_editor("x", None)
    edit(ds)
    edit(ds)
    assert [i.CodeValue for i in ds.DeidentificationMethodCodeSequence] == ["113102"]
    assert list(ds.DeidentificationMethod) == ["x"]


def test_uids_remapped_consistently():
    a, b = _ds(), _ds()
    b.SOPInstanceUID = "1.2.3.5"
    edit = tag_editor("x", b"k" * 32)
    edit(a)
    edit(b)
    assert (
        a.SeriesInstanceUID == b.SeriesInstanceUID != "1.2.3"
    )  # same series stays one series
    assert a.SOPInstanceUID != b.SOPInstanceUID
    assert a.file_meta.MediaStorageSOPInstanceUID == a.SOPInstanceUID
