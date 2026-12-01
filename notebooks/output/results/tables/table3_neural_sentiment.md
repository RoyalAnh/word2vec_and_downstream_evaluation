| cấu hình | số lượt | test_macro_f1 | test_acc | trainable_params |
|---|---|---|---|---|
| bilstm|random|finetune|w2v_sg_w3_d300 | 3 | 0.7481 ± 0.0014 | 0.9015 ± 0.0030 | 1047691.0000 ± 0.0000 |
| bilstm|w2v|finetune|w2v_sg_w3_d300 | 3 | 0.7634 ± 0.0164 | 0.9108 ± 0.0010 | 1047691.0000 ± 0.0000 |
| bilstm|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.7658 ± 0.0046 | 0.9047 ± 0.0034 | 441091.0000 ± 0.0000 |
| textcnn|random|finetune|w2v_sg_w3_d300 | 3 | 0.7507 ± 0.0035 | 0.9028 ± 0.0015 | 967803.0000 ± 0.0000 |
| textcnn|w2v|finetune|w2v_sg_w3_d300 | 3 | 0.7654 ± 0.0086 | 0.9059 ± 0.0018 | 967803.0000 ± 0.0000 |
| textcnn|w2v|frozen|w2v_sg_w3_d300 | 3 | 0.7635 ± 0.0052 | 0.9032 ± 0.0015 | 361203.0000 ± 0.0000 |