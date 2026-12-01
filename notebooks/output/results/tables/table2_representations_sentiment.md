| biểu diễn / mô hình | số lượt | test acc | test macro-F1 |
|---|---|---|---|
| bow_binary_lr | 1 | 0.8705 ± 0.0000 | 0.7189 ± 0.0000 |
| tfidf_lr | 1 | 0.8955 ± 0.0000 | 0.7067 ± 0.0000 |
| Embedding TB + MLP (tốt nhất): svd_w8_d300 | 3 | 0.8766 ± 0.0069 | 0.6992 ± 0.0120 |
| Embedding + CNN/LSTM (tốt nhất): textcnn|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.9032 ± 0.0015 | 0.7635 ± 0.0052 |
| phobert_finetune | 3 | 0.9406 ± 0.0033 | 0.8330 ± 0.0072 |
| phobert_frozen_meanpool_lr | 1 | 0.9198 ± 0.0000 | 0.7740 ± 0.0000 |