# Preprocessing

Two generators turn labeled 4-chamber segmentations into the inputs Bi-PT trains
on. Together they produce the layout described in [`../../data/README.md`](../../data/README.md).

| Script | Input | Output | Consumed as |
|--------|-------|--------|-------------|
| `generate_spc.py`     | 4-chamber label maps (`.nii`/`.nii.gz`) | per-case `.npz` (`pcs`, `pairs`) | `data/*/spc_ds/` |
| `generate_gt_mesh.py` | a segmentation (`.nii`/`.nii.gz`)       | labeled `.vtp` (`VertexBoundaryLabels`) | `data/*/gt_ds_5632_vtp/` and the atlas |

## Label convention

Background `0`, and (matching the training `LABEL_IDS = [2,3,4,5,6]`):

| id | 1 | 2 | 3 | 4 | 5 | 6 |
|----|---|---|---|---|---|---|
| structure | Aorta | LA | RA | MYO | LV | RV |

**Forbidden pairs** are label pairs that must not share a boundary (e.g. LA–RA
`2 3`). Both scripts can (a) *carve* a thin gap band between them in voxel space
before boundary extraction, and (b) *collapse* the pair if it still appears after
labeling. `--forbidden_pair` is repeatable.

## 1. Sparse point clouds — `generate_spc.py`

Self-contained (needs only `SimpleITK`, `numpy`, `scipy`). Slices each label map
into 11 short-axis (SAX) planes + 3 long-axis (LAX: 4CH/3CH/2CH) planes derived
from cardiac landmarks, extracts sub-pixel boundary midpoints, and farthest-point
samples `--num-points` per plane. Output per case: `pcs` `(S, P, 3)` and `pairs`
`(S, P, 2)` with `S = 14`.

```bash
python scripts/preprocess/generate_spc.py \
  --src-root /path/to/label_maps \
  --dst-root data/train/spc_ds \
  --name-contains merge \
  --num-points 400 \
  --forbidden_pair 2 3 \
  --forbidden_band_vox 2 \
  --seed 42
```

It recurses `--src-root` for files whose name contains `--name-contains`
(default `merge`) ending in `.nii`/`.nii.gz`; the output name is the filename's
first `_`-separated token (`case001_merge.nii.gz → case001.npz`). Label IDs are
configurable via `--rv-id/--ra-id/--la-id/--myo-id/--lv-id/--ao-id`.

> **Verified** on the two bundled label maps in [`../../data/sample/labels_id/`](../../data/sample/labels_id/):
> ```bash
> python scripts/preprocess/generate_spc.py \
>   --src-root data/sample/labels_id --dst-root /tmp/spc_demo \
>   --name-contains merge --num-points 400 --forbidden_pair 2 3 --forbidden_band_vox 2
> ```
> produces `101.npz` / `102.npz` with `pcs (14, 400, 3)` / `pairs (14, 400, 2)` and the
> forbidden `(2,3)` LA–RA pair correctly carved out.

## 2. Ground-truth meshes — `generate_gt_mesh.py`

Runs SurfaceNets on the segmentation, smooths/decimates to a triangle mesh, then
labels every vertex with its boundary pair (`VertexBoundaryLabels`, a 2-vector)
via a normal-marching + neighbor-vote scheme (endo fixed to MYO–LV `(4,5)`, epi
forbidden from carrying LV).

**Dependencies (vendored).** This script reuses a few helpers by Fanwei Kong,
all vendored under [`thirdparty/`](thirdparty/): `pre_process.py` + `utils.py`
(Apache-2.0) and `vtk_utils/vtk_utils.py` (MIT). The script adds `thirdparty/` to
`sys.path` automatically, so no configuration is needed — just `pip install vtk
SimpleITK scipy`. (To use an external HeartDeformNet checkout instead, set
`BIPT_MESH_EXTERNAL` / `BIPT_MESH_SRC`.)

Then, per case:

```bash
python scripts/preprocess/generate_gt_mesh.py \
  --seg_fn /path/to/case001_seg.nii.gz \
  --output data/train/gt_ds_5632_vtp/case001.vtp \
  --keep_labels 1 2 3 4 5 6 \
  --target_node_num 5632 \
  --forbidden_pair 2 3 \
  --forbidden_band_vox 2
```

`--target_node_num` controls the decimated vertex count (the paper uses meshes of
~5632 vertices — hence the `gt_ds_5632_vtp` folder name). The **atlas** is one
such mesh (see `../../data/README.md`); generate it the same way and place it at
`data/atlas.vtp`.

> **Verified** on a bundled label map:
> ```bash
> python scripts/preprocess/generate_gt_mesh.py \
>   --seg_fn data/sample/labels_id/101_merge_4ch_stack_id_affine.nii.gz \
>   --output /tmp/101_gt.vtp --keep_labels 1 2 3 4 5 6 \
>   --target_node_num 5632 --forbidden_pair 2 3 --forbidden_band_vox 2
> ```
> produces a ~5.4k-vertex `.vtp` whose `VertexBoundaryLabels (N,2)` point array matches
> what the training loader (`bipt/data/dataset.py`) reads (forbidden `(2,3)` absent).
> Needs VTK ≥ 9.3 for `vtkSurfaceNets3D`.

## Dependencies

See [`../../requirements-preprocess.txt`](../../requirements-preprocess.txt):
`SimpleITK`, `scipy`, `numpy`, and `vtk` (the mesh script additionally needs the
external Berkeley modules noted above).
