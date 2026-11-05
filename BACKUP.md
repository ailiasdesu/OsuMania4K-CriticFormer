# Backup and dataset notes

## Repository contents

This repository contains:

- Source code and training scripts
- Configs
- Manifests and weak labels
- Annotation spec, queue and templates
- Evaluation reports and algorithm design
- Model checkpoints are distributed as GitHub Release assets, not in git history

## What is NOT in git

The full training feature cache is 153 GB on the cloud and 22.8 GB locally.
It cannot be stored in a normal GitHub repository.

The cache is derived data generated from the local osu! corpus and the
manifests in data/manifests. It can be regenerated.

## Regenerating the cache

    python tools/build_manifest.py
    python train.py --precache-only --manifest data/manifests/local_4k_ranked_loved_all_unique.jsonl

The cache contains:

- chart state grids
- chart kinematics
- percussive audio features
- harmonic audio features
- onset / RMS / break features

## Source corpus

Local osu! corpus is under the user's osu! Songs directory.
The cache is disposable; manifests and raw corpus are the source of truth.

## Checkpoints

Checkpoint files are hosted as GitHub Release assets.
See the Releases page for stage1_best_warm1 and structural checkpoints.
