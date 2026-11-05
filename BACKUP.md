# Backup and dataset notes

## GitHub

Repository: https://github.com/ailiasdesu/OsuMania4K-CriticFormer

Stage 1 checkpoints: https://github.com/ailiasdesu/OsuMania4K-CriticFormer/releases/tag/v0.1-stage1

## Repository contents

- Source code and training scripts
- Configs
- Manifests and weak labels
- Annotation spec, queue and templates
- Evaluation reports and algorithm design
- Cache indexes
- Model checkpoints are release assets, not git history

## What is not in Git

The full training feature cache is about 153 GB on the cloud and 22.8 GB in
the local project. It cannot be stored in a normal GitHub repository.

The cache is derived data generated from the local osu! corpus and manifests.
It can be regenerated.

## Regenerating the cache

    python tools/build_local_corpus.py
    python train.py --precache-only --manifest data/manifests/local_4k_ranked_loved_all_unique.jsonl

The cache contains chart state grids, kinematics, percussive/harmonic audio
features and onset/RMS/break features.

## Source corpus

Local osu! corpus remains under the osu! Songs directory. The feature cache is
disposable; manifests and raw corpus are the source of truth.

## Local cleanup

Local feature cache and checkpoint files are removed after the GitHub backup.
They can be regenerated from the corpus and manifests.
