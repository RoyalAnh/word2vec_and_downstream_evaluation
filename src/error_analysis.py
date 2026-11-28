"""Bước 9b - Phân tích lỗi (phục vụ mục 6 của báo cáo: "vì sao có kết quả như vậy, phân tích lỗi").

Pipeline chính KHÔNG lưu dự đoán từng câu, nên script này tạo lại dự đoán trên tập test cho 2 mô hình đại diện:
  - tfidf_lr         : TF-IDF (1-2gram) + LogReg  (CPU, tất định - phải khớp số trong log của eval_extrinsic)
  - phobert_finetune : PhoBERT fine-tune, seed 42 (cần GPU; GPU có thể lệch rất nhỏ so với lượt chạy trước)
rồi phân tích: ma trận nhầm lẫn, P/R/F1 theo lớp, tỉ lệ lỗi theo độ dài câu / có phủ định / có từ đối lập / có từ OOV,
và các câu hai mô hình bất đồng để ĐỌC TAY và gán loại lỗi.

Cách chạy (mỗi dòng độc lập):
  python src/error_analysis.py --task sentiment --model tfidf      # CPU
  python src/error_analysis.py --task sentiment --model phobert    # GPU (Colab)
  python src/error_analysis.py --task sentiment --analyze          # CPU: sinh bảng/hình từ các file dự đoán
Lượt chạy huấn luyện được ghi vào experiment_log.csv với experiment='error_analysis_model' (tách riêng khỏi
'extrinsic_phobert' để không đè số liệu của bảng chính).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

import config
from utils import Timer, log_run, md_table, read_jsonl, set_seed

# Tên nhãn theo mô tả bộ UIT-VSFC (hãy đối chiếu lại với dataset card trước khi đưa vào báo cáo)
LABELS = {"sentiment": ["tiêu cực", "trung tính", "tích cực"],
          "topic": ["giảng viên", "chương trình", "cơ sở vật chất", "khác"]}
MODELS = ["tfidf_lr", "phobert_finetune"]
NEGATION = {"không", "chẳng", "chưa", "chả", "đừng"}                       # heuristic từ vựng, KHÔNG phải nhãn chuẩn
CONTRAST = {"nhưng", "tuy", "tuy_nhiên", "mặc_dù", "dù", "song", "tuy_vậy"}


def pred_path(task, model):
    return config.RESULT_DIR / f"predictions_{task}_{model}.csv"


def save_preds(task, model, y_pred):
    rows = read_jsonl(config.DATA_DIR / "vsfc_test.jsonl")
    df = pd.DataFrame({"idx": range(len(rows)), "text": [r["text"] for r in rows],
                       "tok": [r["tok"] for r in rows], "y_true": [int(r[task]) for r in rows],
                       "y_pred": [int(x) for x in y_pred]})
    df.to_csv(pred_path(task, model), index=False, encoding="utf-8-sig")
    print(f"[ghi] {pred_path(task, model)}")


# ------------------------------------------------------------ tạo dự đoán
def run_tfidf(task):
    rows = {s: read_jsonl(config.DATA_DIR / f"vsfc_{s}.jsonl") for s in ("train", "dev", "test")}
    y = {s: np.array([int(r[task]) for r in rows[s]]) for s in rows}
    docs = {s: [r["tok"] for r in rows[s]] for s in rows}
    with Timer() as t:
        vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                              min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform(docs["train"])
        Xdev, Xte = vec.transform(docs["dev"]), vec.transform(docs["test"])
        best = None
        for C in (0.1, 1, 10, 100):                               # giống hệt eval_extrinsic.py
            clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, y["train"])
            f1 = f1_score(y["dev"], clf.predict(Xdev), average="macro")
            if best is None or f1 > best[0]:
                best = (f1, C, clf)
        pred = best[2].predict(Xte)
    met = {"dev_macro_f1": float(best[0]), "test_acc": float(accuracy_score(y["test"], pred)),
           "test_macro_f1": float(f1_score(y["test"], pred, average="macro")), "best_C": best[1]}
    log_run("error_analysis_model", "tfidf_lr", 0, {"task": task}, met, t.dt)
    print(f"[tfidf_lr] test acc={met['test_acc']:.4f} macro-F1={met['test_macro_f1']:.4f} (C={best[1]}) "
          "-> phải khớp dòng tfidf_lr trong experiment_log.csv")
    save_preds(task, "tfidf_lr", pred)


def run_phobert(task, seed=42, epochs=4, lr=2e-5, bs=32, max_len=128):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from eval_phobert import MODEL_ID, load_split, predict       # dùng lại hàm đã chạy ổn ở Bước 6

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    data = {s: load_split(s, task) for s in ("train", "dev", "test")}
    n_cls = int(data["train"][1].max()) + 1
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=n_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n = len(data["train"][0])
    steps = epochs * ((n + bs - 1) // bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    rng = np.random.RandomState(seed)
    best = {"dev_f1": -1.0, "epoch": 0, "pred": None}
    with Timer() as t:
        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(n)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                enc = tok([data["train"][0][j] for j in idx], padding=True, truncation=True,
                          max_length=max_len, return_tensors="pt").to(device)
                y = torch.tensor(data["train"][1][idx]).to(device)
                opt.zero_grad()
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = model(**enc, labels=y).loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
            f1 = f1_score(data["dev"][1], predict(model, tok, data["dev"][0], device, max_len), average="macro")
            if f1 > best["dev_f1"]:                       # lưu dự đoán test tại epoch tốt nhất theo dev
                best = {"dev_f1": f1, "epoch": ep,
                        "pred": predict(model, tok, data["test"][0], device, max_len)}
    pred, yt = best["pred"], data["test"][1]
    met = {"dev_macro_f1": float(best["dev_f1"]), "test_acc": float(accuracy_score(yt, pred)),
           "test_macro_f1": float(f1_score(yt, pred, average="macro")), "best_epoch": best["epoch"]}
    log_run("error_analysis_model", "phobert_finetune", seed,
            {"task": task, "epochs": epochs, "lr": lr, "batch_size": bs, "max_len": max_len}, met, t.dt)
    print(f"[phobert_finetune seed={seed}] test acc={met['test_acc']:.4f} macro-F1={met['test_macro_f1']:.4f} "
          f"(best epoch {best['epoch']})")
    save_preds(task, "phobert_finetune", pred)


# --------------------------------------------------------------- phân tích
def confusion_figure(y, p, names, title, path):
    cm = confusion_matrix(y, p, labels=range(len(names)))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("dự đoán")
    ax.set_ylabel("nhãn thật")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def clean(s):
    return str(s).replace("|", "/").replace("\n", " ")


def analyze(task):
    names = LABELS[task]
    preds = {m: pd.read_csv(pred_path(task, m), encoding="utf-8-sig") for m in MODELS if pred_path(task, m).exists()}
    if not preds:
        raise SystemExit("Chưa có file dự đoán: chạy --model tfidf / --model phobert trước.")
    base = next(iter(preds.values()))
    for m, d in preds.items():
        assert (d["y_true"].values == base["y_true"].values).all(), f"{m}: nhãn thật không khớp giữa các file"
    y = base["y_true"].values
    train_vocab = {w for r in read_jsonl(config.DATA_DIR / "vsfc_train.jsonl") for w in r["tok"].split()}
    toks = base["tok"].fillna("").str.split()
    feat = {"n_tok": toks.map(len).values,
            "neg": toks.map(lambda t: any(w in NEGATION for w in t)).values,
            "contrast": toks.map(lambda t: any(w in CONTRAST for w in t)).values,
            "oov": toks.map(lambda t: any(w not in train_vocab for w in t)).values}
    wrong = {m: (d["y_pred"].values != y) for m, d in preds.items()}

    # 1) P/R/F1 theo lớp + ma trận nhầm lẫn
    for m, d in preds.items():
        p, r, f, s = precision_recall_fscore_support(y, d["y_pred"].values, labels=range(len(names)), zero_division=0)
        rows = [[names[i], int(s[i]), f"{p[i]:.3f}", f"{r[i]:.3f}", f"{f[i]:.3f}"] for i in range(len(names))]
        rows.append(["macro", int(s.sum()), f"{p.mean():.3f}", f"{r.mean():.3f}", f"{f.mean():.3f}"])
        (config.TABLE_DIR / f"error_{task}_per_class_{m}.md").write_text(
            md_table(["lớp", "số mẫu test", "precision", "recall", "F1"], rows), encoding="utf-8")
        confusion_figure(y, d["y_pred"].values, names, f"{m} - {task}", config.FIG_DIR / f"confusion_{task}_{m}.png")
        print(f"[{m}] acc={(~wrong[m]).mean():.4f}  F1 theo lớp: " +
              ", ".join(f"{names[i]}={f[i]:.3f}" for i in range(len(names))))

    # 2) tỉ lệ lỗi theo nhóm câu
    groups = [("≤5 token", feat["n_tok"] <= 5), ("6-10 token", (feat["n_tok"] > 5) & (feat["n_tok"] <= 10)),
              ("11-20 token", (feat["n_tok"] > 10) & (feat["n_tok"] <= 20)), (">20 token", feat["n_tok"] > 20),
              ("có từ phủ định", feat["neg"]), ("không có từ phủ định", ~feat["neg"]),
              ("có từ đối lập (nhưng/tuy/...)", feat["contrast"]), ("có từ ngoài tập train (OOV)", feat["oov"]),
              ("không có OOV", ~feat["oov"])]
    rows = []
    for gname, mask in groups:
        n = int(mask.sum())
        rows.append([gname, n] + [f"{wrong[m][mask].mean():.3f}" if n else "-" for m in preds])
    rows.append(["TOÀN BỘ test", len(y)] + [f"{wrong[m].mean():.3f}" for m in preds])
    (config.TABLE_DIR / f"error_{task}_by_group.md").write_text(
        md_table(["nhóm câu", "n"] + [f"tỉ lệ lỗi {m}" for m in preds], rows), encoding="utf-8")
    print("[ghi] error_*_by_group.md (nhóm n nhỏ thì tỉ lệ lỗi không đáng tin; các nhóm có thể chồng lấn nhau)")

    # 3) câu cần đọc tay
    rng = np.random.RandomState(0)

    def dump(name, mask, k=20):
        idx = np.flatnonzero(mask)
        idx = rng.choice(idx, size=min(k, len(idx)), replace=False) if len(idx) else idx
        rows = [[int(i), clean(base["text"].iloc[i]), names[y[i]]] +
                [names[int(preds[m]["y_pred"].iloc[i])] for m in preds] + [""] for i in sorted(idx)]
        (config.TABLE_DIR / f"error_{task}_examples_{name}.md").write_text(
            md_table(["idx", "câu", "nhãn thật"] + [f"dự đoán {m}" for m in preds] + ["loại lỗi (tự ghi)"], rows),
            encoding="utf-8")
        print(f"[ghi] error_{task}_examples_{name}.md ({int(mask.sum())} câu thoả điều kiện, lấy {len(rows)})")

    ms = list(preds)
    if len(ms) == 2:
        a, b = ms
        dump("both_wrong", wrong[a] & wrong[b])
        dump(f"only_{a}_wrong", wrong[a] & ~wrong[b])
        dump(f"only_{b}_wrong", ~wrong[a] & wrong[b])
    else:
        dump(f"{ms[0]}_wrong", wrong[ms[0]], k=30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="sentiment", choices=["sentiment", "topic"])
    ap.add_argument("--model", choices=["tfidf", "phobert"], default=None)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.model == "tfidf":
        run_tfidf(args.task)
    elif args.model == "phobert":
        run_phobert(args.task)
    if args.analyze:
        analyze(args.task)
    if not args.model and not args.analyze:
        ap.error("chọn --model tfidf|phobert và/hoặc --analyze")


if __name__ == "__main__":
    main()
