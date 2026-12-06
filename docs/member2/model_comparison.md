# Model Comparison

Dataset label: **SYNTHETIC**. This label controls interpretation: synthetic results are only pipeline demonstrations.

Training pair feature selection retained 6 adaptive features. Test-period rows with developers unseen in training are excluded from closed-set ranking metrics; see `model_comparison.csv` for counts.

| model | evaluated bugs | precision@1 | recall@1 | precision@3 | recall@3 | precision@5 | recall@5 | precision@10 | recall@10 | mrr | map | training seconds | prediction seconds/bug |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random_forest | 374 | 0.1524 | 0.1524 | 0.1408 | 0.4225 | 0.1203 | 0.6016 | 0.0912 | 0.9118 | 0.3550 | 0.3550 | 1.4488 | 0.080264 |
| logistic_regression | 374 | 0.1765 | 0.1765 | 0.1604 | 0.4813 | 0.1364 | 0.6818 | 0.0933 | 0.9332 | 0.3889 | 0.3889 | 0.0161 | 0.000496 |
| popularity_baseline | 374 | 0.1337 | 0.1337 | 0.1230 | 0.3690 | 0.1118 | 0.5588 | 0.0890 | 0.8904 | 0.3253 | 0.3253 | 0.0000 | 0.000000 |
| random_forest_fixed_top5_features | 374 | 0.1257 | 0.1257 | 0.1319 | 0.3957 | 0.1166 | 0.5829 | 0.0912 | 0.9118 | 0.3330 | 0.3330 | 0.0000 | 0.000000 |
| full_pipeline | 350 | 0.1600 | 0.1600 | 0.1381 | 0.4143 | 0.1303 | 0.6514 | 0.1000 | 1.0000 | 0.3647 | 0.3647 | 0.0000 | 0.066720 |
| component_resolved_count_baseline | 374 | 0.1711 | 0.1711 | 0.1729 | 0.5187 | 0.1380 | 0.6898 | 0.0928 | 0.9278 | 0.3911 | 0.3911 | 0.0000 | 0.000000 |

The primary model is a 300-tree RandomForestClassifier (seed 42, balanced classes). LogisticRegression and a training-period popularity ranking are comparison baselines.
