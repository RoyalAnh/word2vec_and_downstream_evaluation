| biểu diễn / mô hình | số lượt | test acc | test macro-F1 |
|---|---|---|---|
| bow_binary_lr | 1 | 0.8424 ± 0.0000 | 0.7198 ± 0.0000 |
| tfidf_lr | 1 | 0.8563 ± 0.0000 | 0.7437 ± 0.0000 |
| Embedding TB + MLP (tốt nhất): w2v_sg_w3_d100 | 3 | 0.8395 ± 0.0027 | 0.7082 ± 0.0012 |
| Embedding + CNN/LSTM (tốt nhất): textcnn|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.8766 ± 0.0023 | 0.7680 ± 0.0014 |
| phobert_finetune | 3 | 0.8940 ± 0.0032 | 0.8006 ± 0.0009 |
| phobert_frozen_meanpool_lr | 1 | 0.8683 ± 0.0000 | 0.7599 ± 0.0000 |