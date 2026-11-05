# Local 4K mania manifests and official Ranked/Loved labels

Generated from the local osu! library at E:\osu!\Songs and official osu! API v2
metadata. Media files are referenced in place; no copyrighted audio is copied
into this repository.

## Files

- local_4k_full_index.jsonl
  - 18,145 usable native 4K mania charts, 5,124 beatmapsets, 8,393 unique audio
    files, 33.1 GB referenced audio.
- local_4k_core.jsonl
  - 3,000-chart disk-bounded training subset: train=2706, val=145, test=149.
- official_mania_ranked_loved_index.json
  - Official osu! API v2 /beatmapsets/search index.
  - 8,661 Ranked/Loved mania beatmapsets, 21,702 4K mania beatmaps.
  - Includes status, ranked/loved date, community rating, favourites and play count.
- local_4k_core_enriched.jsonl
  - All 3,000 core charts joined to official metadata.
- local_4k_ranked_loved_full.jsonl
  - All local charts confirmed as official Ranked or Loved: **14,931 charts**
    (12,881 Ranked + 2,050 Loved), 4,513 beatmapsets, 5,612 unique audio files,
    22.4 GB referenced audio.
  - Audio-grouped split: train=13,516, val=679, test=736.
  - Use this only on a larger disk/time budget; full feature caching does not fit
    the current 37 GB D: drive.
- local_4k_ranked_loved_core.jsonl
  - **Recommended 6GB-3060 training manifest**: a 2,551-chart Ranked/Loved
    subset (2,247 Ranked + 304 Loved).
  - Audio-grouped split: train=2312, val=114, test=125.
- local_4k_ranked_loved_report.json / local_4k_ranked_loved_full_report.json
  - Match/exclusion statistics.
- local_4k_build_report.json
  - Raw local scan statistics.

## Important limitation: Stage 3 labels

The official API supplies Ranked/Loved status and community metadata, but it does
**not** supply the five human quality dimensions, per-bar anomaly labels, or
Modding critique text required by Stage 3. Those remain a separate data source:

1. Provide a CSV/JSON annotation file with five scores + anomaly timestamps +
   critique text, or
2. Explicitly approve a weak/synthetic Stage-3 warm-start generated from community
   ratings, rule-based chart metrics and HardNegativeChartGenerator comments, or
3. Train Stage 1/2 only for now.

Do not present weak labels as human ground truth.

## OAuth notes

The access token file lives in data/secrets/ and is gitignored. The OAuth client
secret used for this one-time metadata fetch was exposed in chat and has been
deleted locally; rotate/reset that OAuth application secret before reusing it.

osu!api terms of use require low request rates and discourage mass harvesting.
The index was fetched once with 0.9-1.05s page spacing; do not re-fetch repeatedly.

## Training commands (filtered manifest)

    cd osu_mania_4k_critic

    python train.py --precache-only --num-workers 2 \
        --manifest data/manifests/local_4k_ranked_loved_core.jsonl \
        --cache-dir data/cache

    python train.py --stage 1 \
        --manifest data/manifests/local_4k_ranked_loved_core.jsonl \
        --cache-dir data/cache

    python train.py --stage 2 --resume runs/stage1_final.pt \
        --manifest data/manifests/local_4k_ranked_loved_core.jsonl \
        --cache-dir data/cache

Stage 3 additionally requires the labels described above.

## Weak Stage-3 warm-start labels

- local_4k_ranked_loved_core_weak_labels.jsonl
  - 2,551 charts with inline five-dim weak scores, per-bar weak anomalies and
    Chinese timestamped critiques.
  - label_source=weak_heuristic_v1. Not human ground truth.
- tokenizer_critic_weak/
  - 1,581-vocab BPE tokenizer trained on the generated critiques.
- local_4k_weak_labels_report.json
  - Label means/stds and generator metadata.

Stage-3 warm-start command:

    python train.py --stage 3 --resume runs/stage2_final.pt \
        --manifest data/manifests/local_4k_ranked_loved_core_weak_labels.jsonl \
        --cache-dir data/cache --tokenizer data/tokenizer_critic_weak
