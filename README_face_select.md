# Guided face masking for 3-D CT/MR DICOM

A CT or MR scan of the head can be rendered in 3-D, and the patient's face becomes visible. In this tool, a person draws a box around the face on a front view and a side view. Only the skin and soft tissue inside that box, down to a chosen depth, is masked.

The other scripts check the result and compare it with the plane cut in [`deface3d/`](deface3d/README.md).

**Status:** prototype for research, tested on a few public scans. Not for clinical use.

## Files

| File | What it does |
|---|---|
| `face_select_mask.py` | Main tool. Draw the boxes, preview, and save the masked scan. |
| `face_select.py` | Earlier version of the main tool. Keep it: the other scripts import its scan loader and 3-D views. |
| `check_utility.py` | Runs TotalSegmentator to show which organs the mask touched, and whether organs are still segmented the same afterwards. |
| `mask_segment.py` | Does masking and the organ check in one go, with a side-by-side picture. It opens the window of the earlier version, `face_select.py`. |
| `comparison.py` | Compares the plane cut and the guided mask on one scan. Set the folder paths at the top of the file first. |
| `spin_views.py` | Renders a scan from eight angles to see what is still recognisable. |
| `get_scans.py` | Downloads public test scans from the NCI Imaging Data Commons. |

Keep all the scripts in the repository root. Some of them import each other, and `spin_views.py` also needs the `deface3d` package.

## Setup

Follow the install steps in [`deface3d/README.md`](deface3d/README.md) and use the same `.venv`. `face_select_mask.py`, `face_select.py` and `get_scans.py` install any missing packages of their own on first run.

TotalSegmentator downloads its model weights the first time it is used. Segmentation then runs on your own computer.

## How to use

1. Get test scans: `python get_scans.py`. They are saved in `~/ct_data/test_scans/`.
2. Start the tool: `python face_select_mask.py`, and choose a scan folder.
3. Drag a box around the face in the **front** view and in the **side** view. Include the ears in the front box if they should be masked.
4. Set the depth with the slider (default 15 mm).
5. Click **PREVIEW** and check the result from five angles.
6. Click **SAVE**.
7. Check the result: `python check_utility.py`, and choose the original and the masked folder.

You can also run these files with the Run button in VS Code. `spin_views.py` needs the scan folders typed after its name: `python spin_views.py ORIGINAL MASKED`.

## Output

For a scan folder called `scan`:

- `scan_masked/`: the masked DICOM files. The original files are not changed.
- `scan_masked_report/report.json`: the box, depth, number of voxels masked, and SHA-256 of every file before and after.
- `scan_masked_report/before_after.png`: the preview picture.
- `scan_masked_report/utility_report.json` and `.csv`: the organ check, if you ran it.

## How it works

This describes `face_select_mask.py`.

1. Load the slices, sort them by position, and build a 3-D volume.
2. Find the body (for CT, everything above -400 HU).
3. Fill the inner air spaces, so that depth is measured from the outer skin only.
4. Mask the voxels that are inside both boxes and within the chosen depth of the skin. In CT they are set to -1000 HU (air).
5. Write the masked values back to DICOM. Pixels outside the mask keep their original values.

## Result so far

On one public neck CT, with a face-only box and a depth of 12 mm, 43 of 44 organs were segmented the same before and after masking (Dice of at least 0.95), and no structure on the critical list was masked.

## Limitations

- A person has to draw the boxes. A box that is too large can mask important anatomy, so check the preview and run `check_utility.py`.
- Re-identification risk has not been measured yet, for this method or for the plane cut.
- It reads folders of single-slice files only, not multi-frame DICOM.
- It does not clean header tags such as the patient's name. The main pipeline in `app/` does that afterwards.

## Data

Never commit scans, masked output or reports to this repository. Test scans come from the NCI Imaging Data Commons under CC BY licences.
