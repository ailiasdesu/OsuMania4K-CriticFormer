# Stage 1 training results

## Checkpoints

- stage1_v1_final.pt: original 6-epoch Stage 1
- stage1_best_warm1.pt: best balanced Stage 1 checkpoint
- stage1_structural_final.pt: one-epoch structural warm-up

## Metrics

See reports/stage1/*.json for full reports.

Key comparison:

| metric | v1 | warm1 | warm2 | structural |
|---|---:|---:|---:|---:|
| bar top-1 | 4.66% | 5.33% | 5.35% | 5.14% |
| bar top-5 | 13.36% | 14.61% | 14.34% | 14.04% |
| chart top-1 | 7.93% | 8.68% | 7.49% | 8.68% |
| chart top-5 | 28.59% | 29.64% | 30.69% | 29.79% |
| VPC prior-posterior gap | 0.00015 | 0.00167 | 0.00992 | 0.00199 |
| continuity matched-shuffled | 0.000024 | 0.000027 | 0.000167 | 0.000012 |
| MCM macro F1 | 0.709 | 0.662 | 0.584 | 0.654 |

## Verdict

Stage 1 is not yet healthy. Best balanced checkpoint is stage1_best_warm1.pt.
Do not proceed to Stage 2/3 until the v3 algorithm gates pass.
