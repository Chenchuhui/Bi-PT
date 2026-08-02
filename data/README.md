# Data

Datasets and meshes are **not** committed to this repository (see `.gitignore`).
This document describes the directory layout and file formats the training and
evaluation code expects, so you can point the scripts at your own prepared data.

## Source data

Bi-PT was developed on a public cardiac CT collection segmented with
[TotalSegmentator V2](https://github.com/wasserth/TotalSegmentator) into the
four cardiac chambers plus myocardium (RA, LA, RV, LV, MYO) and major vessels.
Each case is standardized from the patient coordinate space to a cardiac
coordinate space, and a **sparse point cloud (SPC)** with semantic labels is
generated to mimic the slices acquired in a routine CMR protocol. Labeled
ground-truth meshes are constructed from the segmentation masks.

> See the paper (Sec. 3.1) for the full preprocessing description. The scripts
> that produce the files below live in [`../scripts/preprocess/`](../scripts/preprocess/).

## Expected layout

```
data/
├── atlas.vtp                     # shared atlas mesh (2-label variant), VertexBoundaryLabels
├── atlas_3lab.vtp                # optional: atlas for the 3-label ablation, VertexLabels3
├── train/
│   ├── spc_ds/                   # sparse point clouds (one .npz per case)
│   │   ├── case_0001.npz
│   │   └── ...
│   └── gt_ds_5632_vtp/           # ground-truth meshes (one .vtp per case)
│       ├── case_0001.vtp
│       └── ...
├── val/
│   ├── spc_ds/
│   └── gt_ds_5632_vtp/
└── test/
    ├── spc_ds/
    └── gt_ds_5632_vtp/
```

The subject-level split used in the paper is 800 / 100 / 100 (train / val / test).

## File formats

### Sparse point cloud — `.npz`
Each file contains a sampled sparse point cloud for one case:

| key      | shape    | dtype   | meaning                                             |
|----------|----------|---------|-----------------------------------------------------|
| `pcs`    | `(N, 3)` | float   | 3D point coordinates                                |
| `pairs`  | `(N, 2)` | int     | per-point **boundary-pair** semantic label `(a, b)` |

(The default key names `pcs` / `pairs` can be overridden with
`--sparse-pcs-key` / `--sparse-pairs-key`.)

### Ground-truth / atlas mesh — `.vtp`
VTK PolyData with triangular faces and per-point label arrays:

| array name             | components | used for                                  |
|------------------------|------------|-------------------------------------------|
| `VertexBoundaryLabels` | 2          | 2-label semantic-aware Chamfer (default)  |
| `VertexLabels3`        | 3          | 3-label variant (ablation, `--label-dim 3`) |

Labels follow the chamber id convention used in the code (`LABEL_IDS = [2, 3, 4, 5, 6]`).

## Atlas

The atlas is a single heart mesh randomly selected from the training set
(`N0 = 5632` vertices in the paper). It is shared across all subjects and is
deformed toward each target. Provide it at `data/atlas.vtp` (and
`data/atlas_3lab.vtp` for the 3-label variant).
