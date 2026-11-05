# Stage-3 label collection

stage3_annotation_template.csv contains 2,551 locally available Ranked/Loved
4K charts. The five score columns and the anomaly/critique columns are
intentionally empty: none of them are present in the osu! API.

## Required columns

- Rhythmic_Fidelity, Structural_Expressiveness, Playability_Flow,
  Creativity_Gimmick, Rankability: floats in [0, 10].
- anomaly_bars: semicolon list of bar indices or milliseconds, e.g.
  33:0.8;57:0.5 or 75420:0.8. The dataset loader also accepts a JSON mapping
  in metadata sidecars.
- critique: formatted text, ideally lines like
  [01:15:420 | Playability_Flow] ...
- labeler: optional annotator identifier.

## Practical labeling budget

For a first Stage-3 fine-tune, label a stratified pilot of 300-500 charts:
- 60% Ranked, 20% Loved, 20% low-community-rating or borderline maps;
- include both low and high difficulty and density;
- double-label 10% for agreement checks.

The template is sorted by official status and community rating to make the
stratified sample easy to select.

## Weak-label option (requires explicit approval)

If human labels are unavailable, a warm-start dataset can be generated from:
- community rating / favourites / playcount as weak quality targets;
- chart kinematics (jack tension, LN release risk, density, phase variety);
- HardNegativeChartGenerator corruption labels for anomalies and critiques.

Such labels must be stored with label_source=weak_heuristic and must not be
presented as expert ground truth. Tell the project owner before enabling this
path.

## Import

Once filled, convert the CSV to per-chart metadata JSON under data/metadata
using the beatmap_id as the filename stem, or ask the Lead to add a CSV importer.
The dataset already accepts:
  {"scores": {...}, "anomaly_labels": {...}, "critique": "..."}

## Weak labels generated

With project-owner approval, weak_heuristic_v1 labels were generated for all
2,551 charts in local_4k_ranked_loved_core.jsonl:

- data/manifests/local_4k_ranked_loved_core_weak_labels.jsonl
- data/tokenizer_critic_weak/
- data/manifests/local_4k_weak_labels_report.json

These are warm-start labels only. Use the empty CSV template for real human
annotation, and replace the weak labels when expert labels become available.
