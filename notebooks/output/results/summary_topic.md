# Tổng hợp kết quả (task = topic)

Giá trị: trung bình ± độ lệch chuẩn mẫu (ddof=1) trên các seed; lượt chạy xác định (1 lượt) có ± 0.

## Bảng 1. Nội tại (analogy) và ngoại tại (embedding trung bình + MLP)

| mô hình embedding | analogy acc | analogy phủ | MLP test acc | MLP test macro-F1 |
|---|---|---|---|---|
| w2v_sg_w3_d100 | 0.483 | 294/294 | 0.8395 ± 0.0027 | 0.7082 ± 0.0012 |
| w2v_sg_w8_d300 | 0.503 | 294/294 | 0.8465 ± 0.0059 | 0.7129 ± 0.0160 |
| w2v_sg_w8_d100 | 0.463 | 294/294 | 0.8414 ± 0.0056 | 0.7102 ± 0.0167 |
| w2v_cbow_w3_d100 | 0.469 | 294/294 | 0.8264 ± 0.0046 | 0.6963 ± 0.0094 |
| svd_w8_d100 | 0.303 | 294/294 | 0.8373 ± 0.0006 | 0.7081 ± 0.0055 |
| glove_w3_d300 | 0.507 | 294/294 | 0.8343 ± 0.0032 | 0.6983 ± 0.0110 |
| w2v_sg_w3_d300 | 0.395 | 294/294 | 0.8423 ± 0.0024 | 0.7136 ± 0.0115 |
| svd_w3_d300 | 0.561 | 294/294 | 0.8408 ± 0.0079 | 0.7113 ± 0.0065 |
| svd_w8_d300 | 0.452 | 294/294 | 0.8413 ± 0.0042 | 0.7121 ± 0.0048 |
| svd_w3_d100 | 0.381 | 294/294 | 0.8325 ± 0.0050 | 0.6957 ± 0.0132 |
| glove_w8_d300 | 0.551 | 294/294 | 0.8405 ± 0.0008 | 0.6972 ± 0.0077 |
| glove_w8_d100 | 0.398 | 294/294 | 0.8330 ± 0.0022 | 0.6893 ± 0.0018 |
| w2v_cbow_w8_d100 | 0.500 | 294/294 | 0.8285 ± 0.0046 | 0.6820 ± 0.0017 |
| w2v_cbow_w8_d300 | 0.476 | 294/294 | 0.8321 ± 0.0037 | 0.6864 ± 0.0109 |
| w2v_cbow_w3_d300 | 0.503 | 294/294 | 0.8301 ± 0.0054 | 0.6783 ± 0.0168 |
| glove_w3_d100 | 0.401 | 294/294 | 0.8247 ± 0.0014 | 0.6789 ± 0.0083 |

## Bảng 2. So sánh các cách biểu diễn (chọn theo dev)

| biểu diễn / mô hình | số lượt | test acc | test macro-F1 |
|---|---|---|---|
| bow_binary_lr | 1 | 0.8424 ± 0.0000 | 0.7198 ± 0.0000 |
| tfidf_lr | 1 | 0.8563 ± 0.0000 | 0.7437 ± 0.0000 |
| Embedding TB + MLP (tốt nhất): w2v_sg_w3_d100 | 3 | 0.8395 ± 0.0027 | 0.7082 ± 0.0012 |
| Embedding + CNN/LSTM (tốt nhất): textcnn|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.8766 ± 0.0023 | 0.7680 ± 0.0014 |
| phobert_finetune | 3 | 0.8940 ± 0.0032 | 0.8006 ± 0.0009 |
| phobert_frozen_meanpool_lr | 1 | 0.8683 ± 0.0000 | 0.7599 ± 0.0000 |

## Bảng 3. TextCNN/BiLSTM: khởi tạo ngẫu nhiên vs word2vec (đóng băng / fine-tune)

| cấu hình | số lượt | test_macro_f1 | test_acc | trainable_params |
|---|---|---|---|---|
| bilstm|random|finetune|w2v_sg_w3_d300 | 3 | 0.7674 ± 0.0055 | 0.8786 ± 0.0013 | 1047948.0000 ± 0.0000 |
| bilstm|w2v|finetune|w2v_sg_w3_d300 | 3 | 0.7699 ± 0.0013 | 0.8812 ± 0.0036 | 1047948.0000 ± 0.0000 |
| bilstm|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.7746 ± 0.0032 | 0.8804 ± 0.0017 | 441348.0000 ± 0.0000 |
| textcnn|random|finetune|w2v_sg_w3_d300 | 3 | 0.7487 ± 0.0032 | 0.8729 ± 0.0020 | 968104.0000 ± 0.0000 |
| textcnn|w2v|finetune|w2v_sg_w3_d300 | 3 | 0.7710 ± 0.0070 | 0.8805 ± 0.0026 | 968104.0000 ± 0.0000 |
| textcnn|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.7680 ± 0.0014 | 0.8766 ± 0.0023 | 361504.0000 ± 0.0000 |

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
