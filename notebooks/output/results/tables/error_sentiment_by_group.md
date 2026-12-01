| nhóm câu | n | tỉ lệ lỗi tfidf_lr | tỉ lệ lỗi phobert_finetune |
|---|---|---|---|
| ≤5 token | 1110 | 0.108 | 0.051 |
| 6-10 token | 1106 | 0.103 | 0.070 |
| 11-20 token | 683 | 0.114 | 0.073 |
| >20 token | 267 | 0.071 | 0.034 |
| có từ phủ định | 623 | 0.098 | 0.064 |
| không có từ phủ định | 2543 | 0.106 | 0.060 |
| có từ đối lập (nhưng/tuy/...) | 139 | 0.187 | 0.144 |
| có từ ngoài tập train (OOV) | 373 | 0.137 | 0.072 |
| không có OOV | 2793 | 0.100 | 0.059 |
| TOÀN BỘ test | 3166 | 0.105 | 0.061 |