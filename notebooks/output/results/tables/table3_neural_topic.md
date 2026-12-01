| cấu hình | số lượt | test_macro_f1 | test_acc | trainable_params |
|---|---|---|---|---|
| bilstm|random|finetune|w2v_sg_w3_d300 | 3 | 0.7674 ± 0.0055 | 0.8786 ± 0.0013 | 1047948.0000 ± 0.0000 |
| bilstm|w2v|finetune|w2v_sg_w3_d300 | 3 | 0.7699 ± 0.0013 | 0.8812 ± 0.0036 | 1047948.0000 ± 0.0000 |
| bilstm|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.7746 ± 0.0032 | 0.8804 ± 0.0017 | 441348.0000 ± 0.0000 |
| textcnn|random|finetune|w2v_sg_w3_d300 | 3 | 0.7487 ± 0.0032 | 0.8729 ± 0.0020 | 968104.0000 ± 0.0000 |
| textcnn|w2v|finetune|w2v_sg_w3_d300 | 3 | 0.7710 ± 0.0070 | 0.8805 ± 0.0026 | 968104.0000 ± 0.0000 |
| textcnn|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.7680 ± 0.0014 | 0.8766 ± 0.0023 | 361504.0000 ± 0.0000 |