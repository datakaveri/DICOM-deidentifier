# deface3d: remove faces from 3-D CT/MR DICOM

Proof of concept, 2026-11-30. It takes either input shape:

- a **folder of single-slice files** that together form a scan (classic CT/MR Image Storage), or
- **one multi-frame file** (Enhanced or Legacy Converted Enhanced CT/MR).

It finds the face in 3-D, blanks it, and writes the pixels back into the same files and frames, so the output layout mirrors the input.

```bash
python -m deface3d INPUT OUTPUT [--engine auto|shear|ts-face] [--remap-uids] [--keep-unprocessed]
```

Reports go to `OUTPUT_report/`:
- `manifest.json`, with the status per volume and every file that was skipped, and why;
- one before/after PNG per volume.

## Where it sits in this repo

`deface3d/` is a separate package next to `app/`, not part of the 2-D pipeline:
- **Its own dependencies:** pydicom 3, numpy 2, torch and TotalSegmentator ([requirements.txt](requirements.txt)). The 2-D pipeline's `requirements.lock` pins pydicom 2 and numpy 1.
- **Not in the skald-dicom image:** `.dockerignore` only lets `app/` in. A separate image is planned (see Known gaps).
- **Intended order in a job:** deface3d on the whole series first, then the existing `app/` pipeline per file for tags and burned-in text. That stage must remap UIDs consistently across the series (the `uid_key` work on `feat/anamika-compute`), or it splits the series apart.

## Install

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r deface3d/requirements.txt
python -m deface3d INPUT OUTPUT
```

The first run downloads TotalSegmentator weights (~450 MB, to `~/.totalsegmentator`) and the YuNet face detector (to `deface3d/models/`, or `DEFACE3D_MODEL_DIR`). An offline TEE image must bake both in.

## How it works

1. **Find volumes** ([volume.py](volume.py)).
   - Group files by series, orientation and acquisition. For multi-frame files, group frames by stack and temporal position.
   - Sort slices by their position along the slice normal, never by file name or frame order.
   - Refuse a volume when slices share a position, when spacing is irregular (a missing slice) or when the gantry is tilted.
   - Drop localizers, colour images (likely 3-D renders) and projection images, and list them in the manifest.
2. **Find the face** ([engines.py](engines.py)):
   - `shear` (the default, licence-free, CT and MR):
     - The free TotalSegmentator `total` or `total_mr` model (fast, 3 mm) gives a brain mask.
     - Seen from the side, the anterior-inferior edge of the brain's convex hull defines a cut plane, as in quickshear.
     - The midline skin profile locates the throat and the underside of the chin. The cut stops just under the chin and never goes behind the front of the neck, so a whole-body scan keeps its neck and chest.
   - `ts-face` (licensed): TotalSegmentator `face` (CT) or `face_mr` (MR). `auto` picks it once a licence is set.
3. **Blank** the region: CT becomes −1000 HU (air), MR becomes background. Padding darker than air is left alone.
4. **Verify** ([render.py](render.py)):
   - Rebuild the skin surface the way an attacker would and render it from the front and the left.
   - Run the YuNet face detector (OpenCV Zoo, Apache-2.0) on the renders.
   - A volume whose "after" render still shows a face is **not written**.
5. **Write back**:
   - Edited slices are decompressed and saved as Explicit VR Little Endian.
   - Every file of the series gets `RecognizableVisualFeatures = NO`, a `DeidentificationMethod` entry and code `113102` (Clean Recognizable Visual Features Option).
   - `--remap-uids` gives consistent HMAC-derived Study/Series/SOP/FoR UIDs, so the series stays one series.

The other header tags (patient name and so on) are left for the existing skald-dicom tag stage in `app/`, which must run after this one.

## Results on public data (Anon-ImageTest, D8as_v5, 8 vCPU, CPU only)

Data from NCI Imaging Data Commons, CC BY.

| Input | Shape | Face before → after | Time | Peak RAM |
|---|---|---|---|---|
| Whole-body PET-CT attenuation CT (ACRIN-NSCLC-FDG-PET), 195 × 512² | folder | detected 0.90 → none | 50 s | 5.6 GB |
| Soft-tissue neck CT (TCGA-THCA), 108 × 512² | folder | detected 0.86 → none | 30 s (42 s on 2 CPUs) | 4.8 GB |
| Same neck CT | **one multi-frame file** | detected 0.86 → none; same voxels as the folder run | 30 s | 4.8 GB |
| 3-D T1 MR, 160 × 512² (vestibular schwannoma) | folder | none → none (TCIA had already masked the face) | 37 s | 4.1 GB |
| Same MR | **one multi-frame file** | identical to the folder run | 37 s | 4.1 GB |
| 3-D T1 MR, 120 × 512² | folder | none → none (already masked) | 33 s | 3.6 GB |

Output checks:
- Same file count and paths as the input, one series.
- Unchanged pixels are bit-identical.
- Multi-frame in gives multi-frame out.
- Tests: `python -m pytest deface3d/tests` from the repo root (7 tests, synthetic data, both input shapes). CI runs them in their own job (`deface3d`).

The multi-frame inputs were made with [scripts/to_multiframe.py](scripts/to_multiframe.py) (highdicom Legacy Converted Enhanced), because IDC has no native Enhanced CT/MR of the head.

## Known gaps (POC → product)

- **Licences.**
  - TotalSegmentator 2.18 marks **both** `face` and `face_mr` as licence-required: free for non-commercial use, and someone has to apply at backend.totalsegmentator.com/license-academic.
  - The free `total`/`total_mr` models used by `shear` need no licence.
  - TotalSegmentator posts usage stats to stats.totalsegmentator.com by default. `engines._no_usage_stats()` turns that off; it must stay off in the TEE.
- **Ears survive** the plane cut. Ears can be identifying. Options: the licensed face model, or an added ear mask.
- **The verifier is weak evidence.** YuNet is a photo detector. It fired on both CTs that had a face, but it is frontal only and never fired on a profile view. A "no face detected" result on a scan without a face proves nothing; the manifest warns about this. Next: also measure how much of the face-region skin survives (a geometric check, not just a detector).
- **MR with no neck**: head-only scans fall back to a fixed 75 mm below the brain. Not yet tested on an MR that includes the chin.
- **Not supported yet**: tilted-gantry CT, which needs resampling (it is refused now), and 4-D or multi-echo series mixed in one series (also refused).
- **Not handled**:
  - burned-in text: the existing skald-dicom OCR stage does that, and on multi-frame data it only looks at frame 0;
  - 3-D renders stored as secondary captures: dropped, not defaced;
  - localizers: dropped.
- **No image yet**: needs a Dockerfile, a hashed lock, and both sets of weights baked in. Then the SPIDEr job config and UI switch.
- **Image size**: torch CPU + nnU-Net + about 450 MB of weights must be baked in for offline TEEs. About 5–6 GB of RAM is needed for a 512² × 200 volume, which fits the 8 GiB TEE VMs with little headroom.
