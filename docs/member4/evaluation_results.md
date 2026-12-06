# End-to-end Evaluation

Dataset label: **SYNTHETIC**. Synthetic metrics validate the pipeline only.

## Duplicate detection

| threshold | precision | recall | F1 |
|---:|---:|---:|---:|
| 0.5 | 0.9526 | 1.0000 | 0.9757 |
| 0.6 | 0.9690 | 1.0000 | 0.9843 |
| 0.7 | 0.9792 | 1.0000 | 0.9895 |
| 0.8 | 0.9983 | 0.9386 | 0.9675 |

Labeled pairs: 5000 positive and 5000 sampled negative. Random seed: 42.

## Pipeline performance

Chronological test bugs evaluated: 374. Full scoring latency: 0.066720 seconds per bug.

See `../member2/model_comparison.md` for ranking metrics and training/prediction time.

## Preprocessing

```json
{
  "rows_before": 2500,
  "invalid_rows_removed": 0,
  "rows_after_normalization": 2500,
  "exact_duplicates_removed": 0,
  "rows_after": 2500,
  "distinct_bug_ids": 2500,
  "history_rows_preserved": 0,
  "statuses": {
    "RESOLVED": 1330,
    "NEW": 358,
    "ASSIGNED": 257,
    "VERIFIED": 379,
    "CLOSED": 176
  },
  "created_at_missing": 0,
  "dataset_label": "SYNTHETIC"
}
```
