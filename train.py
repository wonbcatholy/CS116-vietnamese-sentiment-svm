"""
Vietnamese Sentiment SVM - Training Script
Pipeline: Preprocessing -> Word Segmentation -> TF-IDF + Handcrafted Features -> Linear SVM
Tự động tách 80/20 train/test và in bảng kết quả đầy đủ.
"""

import re
import os
import pickle
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, accuracy_score,
    precision_score, recall_score, f1_score
)
from underthesea import word_tokenize

# ─── Teencode dictionary ────────────────────────────────────────────────────
TEENCODE = {
    "ko": "không", "k": "không", "dc": "được", "đc": "được",
    "mn": "mọi người", "mk": "mình", "mik": "mình", "t": "tôi",
    "m": "mình", "e": "em", "a": "anh", "c": "chị",
    "sp": "sản phẩm", "sl": "số lượng", "ck": "chồng", "vk": "vợ",
    "b": "bạn", "bh": "bây giờ", "trc": "trước",
    "vs": "với", "ntn": "như thế nào", "tks": "cảm ơn",
    "thanks": "cảm ơn", "thank": "cảm ơn", "ok": "ổn",
    "oke": "ổn", "okie": "ổn", "okê": "ổn",
    "ship": "giao hàng", "shipper": "người giao hàng",
    "order": "đặt hàng", "shop": "cửa hàng",
    "fake": "giả", "real": "thật", "like": "thích",
    "share": "chia sẻ", "review": "đánh giá",
    "quality": "chất lượng", "size": "kích thước",
    "hàg": "hàng", "hag": "hàng", "sphẩm": "sản phẩm",
    "rep": "phản hồi", "r": "rồi",
    "lm": "làm", "nt": "nhắn tin", "ms": "mới", "cx": "cũng",
    "nma": "nhưng mà", "nc": "nói chuyện",
    "vl": "rất tệ", "vcl": "rất tệ", "wtf": "tệ quá",
    "hsd": "hạn sử dụng", "đt": "điện thoại",
    "đh": "đơn hàng", "kh": "khách hàng",
}

NEGATIVE_WORDS = [
    "tệ", "kém", "hỏng", "lỗi", "fake", "giả", "lừa", "thất vọng",
    "không hài lòng", "không tốt", "không đúng", "chậm", "sai",
    "vỡ", "móp", "xấu", "hối hận", "bực", "tức", "tránh",
    "không bền", "nhanh hỏng", "mất tiền", "không xứng",
    "không đáng", "không như", "không chịu", "không phản hồi",
    "không hỗ trợ", "không giải quyết", "xuống cấp", "rất kém",
    "hoàn toàn không", "không thể chấp nhận", "không ổn",
]

POSITIVE_WORDS = [
    "tốt", "đẹp", "hài lòng", "nhanh", "uy tín", "chất lượng",
    "tuyệt", "xuất sắc", "hoàn hảo", "ưng", "thích", "vượt",
    "đúng", "cẩn thận", "bền", "xứng đáng", "recommend",
]


def normalize_teencode(text: str) -> str:
    words = text.split()
    return " ".join(TEENCODE.get(w.lower(), w) for w in words)


def preprocess(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^\w\sàáâãèéêìíòóôõùúăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹý]", " ", text)
    text = normalize_teencode(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def segment(text: str) -> str:
    try:
        return word_tokenize(text, format="text")
    except Exception:
        return text


def handcrafted_features(texts):
    feats = []
    for text in texts:
        t = text.lower()
        neg_c = sum(1 for w in NEGATIVE_WORDS if w in t)
        pos_c = sum(1 for w in POSITIVE_WORDS if w in t)
        has_contrast = 1 if any(w in t for w in ["nhưng", "tuy nhiên", "tuy vậy", "mặc dù", "nhưng mà"]) else 0
        # "không + positive_word" = negative signal
        neg_negation = sum(1 for w in POSITIVE_WORDS if ("không " + w) in t or ("chưa " + w) in t)
        f = [
            neg_c,
            pos_c,
            text.count("!"),
            len(re.findall(r"[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯ]", text)),
            1 if any(w in t for w in ["không", "chẳng", "chưa", "đừng"]) else 0,
            1 if any(w in t for w in ["rất", "quá", "lắm", "cực kỳ", "siêu"]) else 0,
            len(text.split()),
            1 if any(w in t for w in ["5 sao", "5sao", "tuyệt vời", "xuất sắc"]) else 0,
            has_contrast,
            1 if (has_contrast and neg_c > 0 and pos_c > 0) else 0,
            neg_c - pos_c + neg_negation,
            1 if any(w in t for w in ["tạm", "bình thường", "trung bình", "chấp nhận", "ổn thôi", "tạm ổn"]) else 0,
            neg_negation,
        ]
        feats.append(f)
    return np.array(feats, dtype=np.float32)


def print_results_table(y_test, y_pred):
    """In bảng kết quả đầy đủ để điền vào báo cáo."""
    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall    = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro  = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # Recall riêng cho nhãn Negative
    labels = sorted(set(y_test))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    recall_neg = report.get("Negative", {}).get("recall", 0.0)

    W = 52
    print("\n" + "=" * W)
    print("  KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST")
    print("=" * W)
    print(f"  {'Metric':<25} {'Giá trị':>10}")
    print("-" * W)
    print(f"  {'Accuracy':<25} {accuracy:>9.2%}")
    print(f"  {'Precision (macro)':<25} {precision:>9.2%}")
    print(f"  {'Recall (macro)':<25} {recall:>9.2%}")
    print(f"  {'Recall (Negative)':<25} {recall_neg:>9.2%}")
    print(f"  {'Macro F1-score':<25} {f1_macro:>9.2%}")
    print("=" * W)

    print("\n  SO SÁNH VỚI YÊU CẦU")
    print("-" * W)
    req_neg = recall_neg >= 0.90
    req_f1  = f1_macro  >= 0.75
    print(f"  {'Recall (Negative) ≥ 90%':<30} {'Đạt ✓' if req_neg else 'Chưa đạt ✗':>10}  (actual: {recall_neg:.2%})")
    print(f"  {'Macro F1-score ≥ 75%':<30} {'Đạt ✓' if req_f1  else 'Chưa đạt ✗':>10}  (actual: {f1_macro:.2%})")
    print("=" * W)

    print("\n  CHI TIẾT TỪNG NHÃN")
    print("-" * W)
    print(classification_report(y_test, y_pred, zero_division=0))


def train():
    print("=" * 60)
    print("Vietnamese Sentiment SVM — Training")
    print("=" * 60)

    # 1. Load data
    df = pd.read_csv("data/train.csv")
    print(f"\n[1/5] Loaded {len(df)} samples")
    print(df["label"].value_counts())

    # 2. Tách train / test (80/20, stratified)
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )
    print(f"\n      Train: {len(train_df)} | Test: {len(test_df)}")

    # 3. Preprocess
    print("\n[2/5] Preprocessing & word segmentation (may take a moment)...")
    train_df = train_df.copy()
    test_df  = test_df.copy()
    train_df["clean"] = train_df["text"].apply(preprocess)
    train_df["seg"]   = train_df["clean"].apply(segment)
    test_df["clean"]  = test_df["text"].apply(preprocess)
    test_df["seg"]    = test_df["clean"].apply(segment)
    print("      Done.")

    # 4. TF-IDF — fit chỉ trên train
    print("\n[3/5] Fitting TF-IDF (max_features=50000, ngram 1-2)...")
    tfidf = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
    )
    X_train_tfidf = tfidf.fit_transform(train_df["seg"].tolist())
    X_test_tfidf  = tfidf.transform(test_df["seg"].tolist())

    # 5. Handcrafted features
    print("\n[4/5] Building handcrafted features...")
    X_train = hstack([X_train_tfidf, csr_matrix(handcrafted_features(train_df["clean"].tolist()))])
    X_test  = hstack([X_test_tfidf,  csr_matrix(handcrafted_features(test_df["clean"].tolist()))])

    y_train = train_df["label"].tolist()
    y_test  = test_df["label"].tolist()

    # 6. Train SVM
    print("\n[5/5] Training Linear SVM with class weights...")
    svm = LinearSVC(class_weight={"Negative": 3}, max_iter=2000, C=1.0)
    model = CalibratedClassifierCV(svm, cv=3)
    model.fit(X_train, y_train)

    # 7. Evaluate trên tập TEST
    y_pred = model.predict(X_test)
    print_results_table(y_test, y_pred)

    # 8. Save
    os.makedirs("model", exist_ok=True)
    with open("model/tfidf.pkl", "wb") as f: pickle.dump(tfidf, f)
    with open("model/svm.pkl",   "wb") as f: pickle.dump(model, f)
    with open("model/label_list.pkl", "wb") as f: pickle.dump(model.classes_.tolist(), f)
    print("\n✓ Model saved to model/")
    print("=" * 60)


if __name__ == "__main__":
    train()
