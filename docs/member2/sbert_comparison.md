# Chronological SBERT Model Comparison

Dataset label: **UNKNOWN**.
Test boundary: `2024-10-20T05:45:00+00:00`.
Evaluated bugs: 374 of 374 test bugs.
Training bugs: 2000; eligible resolved history at test boundary: 1458.
Unknown: historical assignment timestamps are unavailable.

| Model | Precision@1 | Precision@5 | Recall@5 | MRR | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A_tfidf_linearsvc | 0.1872 | 0.1257 | 0.6283 | 0.3841 | 0.4082 |
| B_sbert_cosine | 0.0989 | 0.1011 | 0.5053 | 0.2859 | 0.2937 |
| C_sbert_expertise_recency_workload | 0.1711 | 0.1246 | 0.6230 | 0.3680 | 0.3955 |

All histories and text vocabularies use only resolutions known before the test boundary. No evaluation result is inferred from training data.
