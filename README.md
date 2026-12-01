# Biểu diễn từ tiếng Việt: Word2Vec và đánh giá phân loại văn bản

Bài tập khảo sát embedding tiếng Việt huấn luyện từ Wikipedia và đánh giá trên UIT-VSFC. Pipeline gồm tiền xử lý dữ liệu, Word2Vec (Skip-gram/CBOW), PPMI+SVD, GloVe, đánh giá nội tại/ngoại tại, ablation ngữ liệu, WEAT, tổng hợp kết quả và phân tích lỗi.

**Nền tảng thực nghiệm:** Google Colab với GPU T4.

## 1. Môi trường và cài đặt

### Google Colab

1. Mở `notebooks/colab_run.ipynb`, chọn **Runtime → Change runtime type → T4 GPU**, rồi chạy các cell theo thứ tự.
2. Ở Bước 0, để `REPO_URL` trỏ đến repository, `REPO_DIR=""`, `N_ARTICLES=20000`; để `VSFC_DIR=""` để tải UIT-VSFC qua Hugging Face.
3. Bước 1 mount Google Drive, clone/cập nhật mã nguồn vào `/content/repo`, lưu dữ liệu và kết quả trong `/content/drive/MyDrive/btl_work`, cài các thư viện cần thêm và xác nhận `GPU: True`.

Trên Colab, dùng cell cài đặt trong notebook thay vì chạy toàn bộ `requirements.txt`: Colab đã cung cấp PyTorch có CUDA, trong khi `requirements.txt` không khóa phiên bản PyTorch và có thể thay đổi bản cài phù hợp với GPU.

### Chạy trên Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Python 3.10 trở lên được dùng trong mã nguồn. Các bước Word2Vec/PPMI+SVD và một số đánh giá có thể chạy CPU; GloVe, TextCNN/BiLSTM và đặc biệt PhoBERT fine-tune chạy nhanh hơn đáng kể trên GPU. CPU-only vẫn có thể chạy nhưng không tương đương thời gian của lần chạy Colab T4.

## 2. Chạy lại quy trình

### Chạy bằng notebook Colab

Thực hiện lần lượt các bước trong `notebooks/colab_run.ipynb`. Bước 2 (smoke test) dùng dữ liệu giả để kiểm tra đường ống, không phải kết quả thực nghiệm. Bước 2b chỉ chạy khi muốn bắt đầu lượt thí nghiệm mới: nó **di chuyển** `data/`, `models/`, `results/` cũ sang `archive_<thời gian>/` trên Drive để tránh dùng lại embedding cũ.

| # | Lệnh/ô notebook chính | Việc làm | Đầu ra chính |
|---|---|---|---|
| 0 | Cell cấu hình đầu notebook | **Bước 0:** đặt repo, đường dẫn Drive, số bài Wikipedia và embedding dùng cho CNN/LSTM | Tham số cho các bước sau |
| 1 | Cells mount/clone/install; kiểm tra `torch.cuda.is_available()` | **Bước 1:** mount Drive, lấy mã nguồn, cài thư viện và xác nhận GPU | Mã nguồn trong `/content/repo`; dữ liệu/kết quả trong `btl_work/` |
| 2 | `prepare_data.py --smoke`, sau đó `train_w2v.py --epochs 1` | **Bước 2:** kiểm tra nhanh pipeline bằng dữ liệu giả | Smoke test ở `/tmp/smoke`, không trộn với kết quả thật |
| 2b | Cell archive trên Drive | **Bước 2b:** lưu trữ đầu ra cũ trước lượt chạy mới (tuỳ chọn) | `archive_<thời gian>/`; không xoá dữ liệu cũ |
| 3 | `python src/prepare_data.py --n_articles 20000` | **Bước 3:** lấy và tiền xử lý Wikipedia tiếng Việt, chuẩn hoá UIT-VSFC | `data/wiki_tokens.txt`, `data/vsfc_{train,dev,test}.jsonl`, `results/data_stats.json`, biểu đồ dữ liệu |
| 4 | `train_w2v.py --workers 1`; `cooc_svd_glove.py` | **Bước 4:** huấn luyện 8 Word2Vec, 4 PPMI+SVD và 4 GloVe | 16 file embedding trong `models/`; log huấn luyện |
| 5 | `python src/eval_intrinsic.py` | **Bước 5:** đánh giá nội tại bằng láng giềng, analogy, PCA/t-SNE | `results/analogy_vi.txt`, `results/tables/neighbors_*.md`, hình PCA/t-SNE |
| 6 | `eval_extrinsic.py --task sentiment --stage all`; `eval_phobert.py --task sentiment --mode both` | **Bước 6:** phân loại sentiment bằng baseline, MLP, TextCNN/BiLSTM và PhoBERT | Các lượt chạy sentiment trong `results/experiment_log.csv` |
| 7 | `eval_extrinsic.py --task topic --stage all`; `eval_phobert.py --task topic --mode both` | **Bước 7:** phân loại topic bằng cùng các nhóm mô hình | Các lượt chạy topic trong `experiment_log.csv` |
| 8 | `corpus_ablation.py --cfg sg_w3_d300 --task sentiment`; `bias_analysis.py` | **Bước 8:** ablation dữ liệu trên sentiment và khảo sát thiên kiến giới | `corpus_ablation.png`, `tables/bias_projection_*.md`, log |
| 9 | `aggregate.py --task sentiment` và `aggregate.py --task topic` | **Bước 9:** tổng hợp bảng và biểu đồ cho sentiment/topic | `summary_{sentiment,topic}.md`, `tables/table*.md`, biểu đồ so sánh |
| 9b | `error_analysis.py --task sentiment --model tfidf`; `--model phobert`; rồi `--analyze` | **Bước 9b:** tạo dự đoán từng câu, ma trận nhầm lẫn và bảng phân tích lỗi | `predictions_sentiment_*.csv`, `tables/error_sentiment_*.md`, `figures/confusion_sentiment_*.png` |
| 10 | Cell tạo `results_pack.zip` và `files.download()` | **Bước 10:** đóng gói kết quả để tải từ Colab | `results_pack.zip` tải về; giải nén vào `notebooks/output/` |

Ở Bước 3, kiểm tra số lượng split UIT-VSFC xấp xỉ 11.426/1.583/3.166 và thống kê Wikipedia. Nếu dữ liệu nhỏ bất thường hoặc chương trình in `[CẢNH BÁO] ngữ liệu còn nhỏ`, xử lý nguyên nhân trước khi chạy Bước 4. Ở Bước 9b, bước PhoBERT chạy lại mô hình với seed 42 để tạo dự đoán từng câu; chỉ số có thể chênh nhẹ so với lượt huấn luyện ở Bước 6.

### Chạy pipeline bằng shell

`run_all.sh` chạy pipeline đầy đủ trên Linux/Colab, gồm cả Bước 9b cho sentiment. Hãy dùng thư mục làm việc mới cho một lượt chạy sạch để không trộn log/dữ liệu cũ:

```bash
BTL_WORK=/content/drive/MyDrive/btl_work_run N_ARTICLES=20000 bash run_all.sh
```

`BTL_WORK`, `N_ARTICLES`, `VSFC_DIR`, `NEURAL_KV` và `ABL_CFG` có thể cấu hình qua biến môi trường. Mặc định `BTL_WORK` là `work/` trong repository, `N_ARTICLES=20000`, `NEURAL_KV=w2v_sg_w3_d300` và `ABL_CFG=sg_w3_d300`. Script không tự đóng gói/tải kết quả; dùng cell Bước 10 của notebook hoặc tự nén `results/` cùng `data/vsfc_*.jsonl`.

Kiểm tra nhanh riêng bước chuẩn bị dữ liệu (dữ liệu giả, không tải Wikipedia/UIT-VSFC):

```bash
BTL_WORK=/tmp/btl_smoke python src/prepare_data.py --smoke --n_jobs 1
BTL_WORK=/tmp/btl_smoke python src/train_w2v.py --epochs 1
```

## 3. Tái lập và diễn giải kết quả

- Mã dùng seed 42 cho bước chuẩn bị/huấn luyện embedding; các thí nghiệm neural mặc định chạy seed 42, 43, 44. Word2Vec dùng một worker và hàm băm ổn định. `aggregate.py` tổng hợp các seed và giữ lượt mới nhất theo thí nghiệm/cấu hình/seed/tác vụ.
- PhoBERT fine-tune và một số phép tính GPU có thể sai khác nhỏ giữa runtime/driver. Bản Colab có log ghi PyTorch `2.14.1+cu130`, CUDA khả dụng; runtime là T4. Mã nguồn và notebook không khoá đầy đủ phiên bản thư viện, CUDA/driver và revision dữ liệu Hugging Face.
- Wikipedia được tải từ `wikimedia/wikipedia`, cấu hình `20231101.vi`, streaming và shuffle với seed. UIT-VSFC được tải từ parquet chuyển đổi của Hugging Face (revision `refs/convert/parquet`) hoặc có thể đọc từ thư mục cục bộ bằng `--vsfc_dir`. Đầu ra phụ thuộc dữ liệu thực tế tải được, phiên bản thư viện, phần cứng và các tuỳ chọn chạy.
- Vì các đầu vào và môi trường trên không được đóng băng hoàn toàn, không thể cam kết một lượt chạy mới ở Colab sẽ tái tạo **đúng từng chữ số** của lần chạy đã lưu. Để đối chiếu kết quả, dùng cùng cấu hình/dữ liệu và so sánh các metric trong `experiment_log.csv`; không coi log cũ là kết quả vừa chạy.
- Mọi lượt chạy được ghi nối tiếp vào `results/experiment_log.csv`. Dùng một `BTL_WORK` mới cho lượt chạy độc lập; nếu dùng lại thư mục cũ, Bước 9 tổng hợp cả log cũ và mới, chọn bản ghi mới nhất cho các khóa trùng.
- Các bảng tổng hợp chọn cấu hình dựa trên dev; test dùng để báo cáo. So sánh lớp mất cân bằng nên ưu tiên macro-F1, đồng thời xem F1 từng lớp và ma trận nhầm lẫn.
- Bản kết quả hiện có ghi nhận PhoBERT fine-tune đạt macro-F1 `0,8330 ± 0,0072` cho sentiment và `0,8006 ± 0,0009` cho topic. Đây là mốc của lượt chạy đã lưu, không phải bảo đảm cho runtime mới.

## 4. Đọc kết quả đã lưu

Trong folder giải nén `results_pack.zip`:

- `results/summary_sentiment.md` và `results/summary_topic.md`: bản xem nhanh các bảng tổng hợp theo tác vụ.
- `results/experiment_log.csv`: nhật ký nguồn, gồm cấu hình, seed, metric và thời gian của từng lượt; hữu ích nhất khi cần truy lại hoặc tính lại kết quả.
- `results/data_stats.json`: thống kê corpus và các split UIT-VSFC.
- `results/tables/`: bảng embedding, baseline, neural, bias, thời gian và phân tích lỗi.
- `results/figures/`: các biểu đồ PCA/t-SNE, so sánh phương pháp, confusion matrix, ablation và thống kê dữ liệu.
- `results/predictions_sentiment_*.csv`: dự đoán theo từng dòng test dùng cho phân tích lỗi.
- `data/vsfc_{train,dev,test}.jsonl`: văn bản UIT-VSFC đã chuẩn hoá/tách từ, nhãn và các trường phục vụ mô hình.

Nếu cần **một gói bao quát** kết quả đã xuất từ Colab, dùng `results_pack.zip` do Bước 10 tạo: gói chứa `results/` và `data/vsfc_*.jsonl`. Gói không chứa mô hình embedding trong `models/` hoặc corpus `data/wiki_tokens.txt`, vì vậy không đủ để tiếp tục suy luận bằng embedding hay chạy lại toàn bộ thí nghiệm. Trong các file đã giải nén, hai `summary_*.md` là điểm bắt đầu để xem nhanh; `experiment_log.csv` là nguồn chi tiết để kiểm chứng.

`notebooks/colab_run_log_done.ipynb` lưu mã và output của lượt Colab đã chạy, phù hợp để xem lịch sử từng bước. Đây là notebook có output của lần chạy trước, không thay thế `experiment_log.csv` và không phải bản môi trường đã khoá phiên bản.

## 5. Cấu trúc repository

```text
src/                         Mã nguồn pipeline
notebooks/colab_run.ipynb    Notebook chạy trên Google Colab
run_all.sh                   Chạy pipeline trên Linux/Colab
requirements.txt             Dependencies cho cài đặt local
...
```

## 6. Giới hạn đã biết

- Bộ analogy, nhóm từ ngữ nghĩa và danh sách từ dùng cho WEAT được xây dựng thủ công; kết quả phụ thuộc tokenizer và độ phủ từ vựng.
- Ablation chỉ thực hiện với một cấu hình Word2Vec và tác vụ sentiment. Không dùng bảng topic ablation được sinh lặp từ số liệu sentiment làm kết quả topic.
- Nhãn sentiment trung tính ít mẫu; F1 lớp này thấp hơn các lớp còn lại.
- Nhật ký hiện có không lưu tên GPU và đầy đủ phiên bản tất cả thư viện. Corpus, mô hình và các đầu vào lớn không nằm trong `results_pack.zip`.

## 7. Nguồn dữ liệu và mô hình

- Wikipedia tiếng Việt: [`wikimedia/wikipedia`, `20231101.vi`](https://huggingface.co/datasets/wikimedia/wikipedia).
- UIT-VSFC: K. V. Nguyen et al., “UIT-VSFC: Vietnamese Students’ Feedback Corpus for Sentiment Analysis,” KSE 2018, DOI: [10.1109/KSE.2018.8573337](https://doi.org/10.1109/KSE.2018.8573337).
- PhoBERT: D. Q. Nguyen and A. T. Nguyen, “PhoBERT: Pre-trained language models for Vietnamese,” Findings of EMNLP 2020, DOI: [10.18653/v1/2020.findings-emnlp.92](https://doi.org/10.18653/v1/2020.findings-emnlp.92).
