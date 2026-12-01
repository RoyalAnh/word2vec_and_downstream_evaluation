# Tổng hợp kết quả (task = sentiment)

Giá trị: trung bình ± độ lệch chuẩn mẫu (ddof=1) trên các seed; lượt chạy xác định (1 lượt) có ± 0.

## Bảng 1. Nội tại (analogy) và ngoại tại (embedding trung bình + MLP)

| mô hình embedding | analogy acc | analogy phủ | MLP test acc | MLP test macro-F1 |
|---|---|---|---|---|
| svd_w8_d300 | 0.452 | 294/294 | 0.8766 ± 0.0069 | 0.6992 ± 0.0120 |
| w2v_sg_w8_d300 | 0.503 | 294/294 | 0.8796 ± 0.0049 | 0.7078 ± 0.0157 |
| w2v_sg_w3_d300 | 0.395 | 294/294 | 0.8809 ± 0.0026 | 0.7021 ± 0.0160 |
| w2v_cbow_w8_d300 | 0.476 | 294/294 | 0.8742 ± 0.0026 | 0.6824 ± 0.0081 |
| w2v_cbow_w3_d300 | 0.503 | 294/294 | 0.8751 ± 0.0041 | 0.6889 ± 0.0141 |
| w2v_sg_w3_d100 | 0.483 | 294/294 | 0.8753 ± 0.0022 | 0.7024 ± 0.0120 |
| svd_w8_d100 | 0.303 | 294/294 | 0.8575 ± 0.0033 | 0.6684 ± 0.0123 |
| w2v_sg_w8_d100 | 0.463 | 294/294 | 0.8688 ± 0.0010 | 0.6910 ± 0.0166 |
| glove_w3_d300 | 0.507 | 294/294 | 0.8697 ± 0.0066 | 0.6888 ± 0.0155 |
| glove_w3_d100 | 0.401 | 294/294 | 0.8553 ± 0.0049 | 0.6739 ± 0.0076 |
| glove_w8_d300 | 0.551 | 294/294 | 0.8720 ± 0.0077 | 0.6863 ± 0.0177 |
| svd_w3_d100 | 0.381 | 294/294 | 0.8568 ± 0.0014 | 0.6664 ± 0.0073 |
| w2v_cbow_w3_d100 | 0.469 | 294/294 | 0.8689 ± 0.0008 | 0.6810 ± 0.0187 |
| svd_w3_d300 | 0.561 | 294/294 | 0.8729 ± 0.0101 | 0.6792 ± 0.0408 |
| glove_w8_d100 | 0.398 | 294/294 | 0.8519 ± 0.0040 | 0.6745 ± 0.0183 |
| w2v_cbow_w8_d100 | 0.500 | 294/294 | 0.8644 ± 0.0024 | 0.6682 ± 0.0195 |

## Bảng 2. So sánh các cách biểu diễn (chọn theo dev)

| biểu diễn / mô hình | số lượt | test acc | test macro-F1 |
|---|---|---|---|
| bow_binary_lr | 1 | 0.8705 ± 0.0000 | 0.7189 ± 0.0000 |
| tfidf_lr | 1 | 0.8955 ± 0.0000 | 0.7067 ± 0.0000 |
| Embedding TB + MLP (tốt nhất): svd_w8_d300 | 3 | 0.8766 ± 0.0069 | 0.6992 ± 0.0120 |
| Embedding + CNN/LSTM (tốt nhất): textcnn|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.9032 ± 0.0015 | 0.7635 ± 0.0052 |
| phobert_finetune | 3 | 0.9406 ± 0.0033 | 0.8330 ± 0.0072 |
| phobert_frozen_meanpool_lr | 1 | 0.9198 ± 0.0000 | 0.7740 ± 0.0000 |

## Bảng 3. TextCNN/BiLSTM: khởi tạo ngẫu nhiên vs word2vec (đóng băng / fine-tune)

| cấu hình | số lượt | test_macro_f1 | test_acc | trainable_params |
|---|---|---|---|---|
| bilstm|random|finetune|w2v_sg_w3_d300 | 3 | 0.7481 ± 0.0014 | 0.9015 ± 0.0030 | 1047691.0000 ± 0.0000 |
| bilstm|w2v|finetune|w2v_sg_w3_d300 | 3 | 0.7634 ± 0.0164 | 0.9108 ± 0.0010 | 1047691.0000 ± 0.0000 |
| bilstm|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.7658 ± 0.0046 | 0.9047 ± 0.0034 | 441091.0000 ± 0.0000 |
| textcnn|random|finetune|w2v_sg_w3_d300 | 3 | 0.7507 ± 0.0035 | 0.9028 ± 0.0015 | 967803.0000 ± 0.0000 |
| textcnn|w2v|finetune|w2v_sg_w3_d300 | 3 | 0.7654 ± 0.0086 | 0.9059 ± 0.0018 | 967803.0000 ± 0.0000 |
| textcnn|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.7635 ± 0.0052 | 0.9032 ± 0.0015 | 361203.0000 ± 0.0000 |

## Bảng 4. Ảnh hưởng kích thước/miền ngữ liệu

| biến thể ngữ liệu | số token | từ vựng | analogy acc | MLP macro-F1 |
|---|---|---|---|---|
| sg_w3_d300__wiki_10 | 1,619,317 | 16,846 | 0.167 | 0.6736 ± 0.0009 |
| sg_w3_d300__wiki_30 | 4,920,323 | 35,092 | 0.204 | 0.7082 ± 0.0072 |
| sg_w3_d300__wiki_100 | 16,651,386 | 78,560 | 0.384 | 0.7021 ± 0.0160 |
| sg_w3_d300__vsfc_only | 109,713 | 1,198 | 0.000 | 0.6725 ± 0.0056 |
| sg_w3_d300__wiki_100+vsfc | 16,761,099 | 78,621 | 0.378 | 0.7199 ± 0.0118 |

## Bảng 5. Thiên kiến giới

| mô hình | WEAT effect size | p | 5 nghề nghiêng nam nhất | 5 nghề nghiêng nữ nhất |
|---|---|---|---|---|
| glove_w3_d300 | +0.228 | 0.3144 | cảnh_sát, thợ_xây, bộ_đội, nông_dân, giám_đốc | y_tá, giáo_viên, giảng_viên, tiếp_viên, nội_trợ |
| glove_w3_d100 | -0.081 | 0.5726 | cảnh_sát, thợ_xây, bộ_đội, nhà_khoa_học, bác_sĩ | tiếp_viên, giảng_viên, y_tá, nhà_báo, nội_trợ |
| glove_w8_d100 | +0.021 | 0.4808 | cảnh_sát, bộ_đội, lập_trình_viên, lãnh_đạo, nông_dân | y_tá, thợ_may, doanh_nhân, tiếp_viên, nội_trợ |
| glove_w8_d300 | +0.307 | 0.2560 | cảnh_sát, kế_toán, bộ_đội, lập_trình_viên, đầu_bếp | tiếp_viên, doanh_nhân, giáo_viên, y_tá, nội_trợ |
| svd_w3_d100 | +0.491 | 0.1415 | thư_ký, lập_trình_viên, giám_đốc, cảnh_sát, kỹ_sư | lãnh_đạo, y_tá, công_nhân, tiếp_viên, nội_trợ |
| svd_w3_d300 | +0.510 | 0.1319 | thư_ký, bộ_đội, cảnh_sát, giám_đốc, tài_xế | tiếp_viên, y_tá, diễn_viên, người_mẫu, nội_trợ |
| svd_w8_d100 | +0.632 | 0.0823 | thư_ký, lập_trình_viên, giám_đốc, cảnh_sát, bác_sĩ | y_tá, doanh_nhân, tiếp_viên, người_mẫu, nội_trợ |
| svd_w8_d300 | +0.676 | 0.0706 | cảnh_sát, thư_ký, lập_trình_viên, giám_đốc, tài_xế | tiếp_viên, diễn_viên, y_tá, người_mẫu, nội_trợ |
| w2v_cbow_w3_d100 | -0.155 | 0.6330 | bộ_đội, cảnh_sát, thợ_xây, lãnh_đạo, công_nhân | thợ_may, doanh_nhân, nội_trợ, y_tá, tiếp_viên |
| w2v_cbow_w3_d300 | -0.098 | 0.5853 | bộ_đội, cảnh_sát, thợ_xây, công_nhân, kỹ_sư | người_mẫu, nhạc_sĩ, thợ_may, y_tá, nội_trợ |
| w2v_cbow_w8_d100 | +0.080 | 0.4322 | bộ_đội, cảnh_sát, thợ_xây, kỹ_sư, công_nhân | thợ_may, ca_sĩ, y_tá, người_mẫu, nội_trợ |
| w2v_cbow_w8_d300 | +0.127 | 0.3959 | bộ_đội, cảnh_sát, kỹ_sư, thợ_xây, tài_xế | thợ_may, ca_sĩ, y_tá, người_mẫu, nội_trợ |
| w2v_sg_w3_d100 | +0.132 | 0.3935 | thợ_xây, bộ_đội, cảnh_sát, kỹ_sư, lập_trình_viên | doanh_nhân, tiếp_viên, nội_trợ, ca_sĩ, y_tá |
| w2v_sg_w8_d300 | +0.168 | 0.3625 | thợ_xây, kỹ_sư, lập_trình_viên, bộ_đội, cảnh_sát | diễn_viên, tiếp_viên, người_mẫu, y_tá, nội_trợ |
| w2v_sg_w3_d300 | +0.093 | 0.4303 | cảnh_sát, bộ_đội, thợ_xây, thư_ký, lãnh_đạo | nội_trợ, nhạc_sĩ, ca_sĩ, người_mẫu, y_tá |
| w2v_sg_w8_d100 | +0.408 | 0.1927 | thợ_xây, kỹ_sư, cảnh_sát, tài_xế, công_nhân | tiếp_viên, ca_sĩ, nhạc_sĩ, nội_trợ, y_tá |

## Bảng 6. Thời gian huấn luyện embedding

| mô hình | loại | thời gian |
|---|---|---|
| w2v_sg_w3_d100 | train_w2v | 447s |
| w2v_sg_w3_d300 | train_w2v | 623s |
| w2v_sg_w8_d100 | train_w2v | 814s |
| w2v_sg_w8_d300 | train_w2v | 1133s |
| w2v_cbow_w3_d100 | train_w2v | 197s |
| w2v_cbow_w3_d300 | train_w2v | 266s |
| w2v_cbow_w8_d100 | train_w2v | 202s |
| w2v_cbow_w8_d300 | train_w2v | 295s |
| svd_w3_d100 | train_svd | 33s |
| svd_w3_d300 | train_svd | 107s |
| glove_w3_d100 | train_glove | 31s |
| glove_w3_d300 | train_glove | 39s |
| svd_w8_d100 | train_svd | 48s |
| svd_w8_d300 | train_svd | 137s |
| glove_w8_d100 | train_glove | 42s |
| glove_w8_d300 | train_glove | 69s |
