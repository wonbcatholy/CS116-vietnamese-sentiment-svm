"""
Vietnamese Sentiment SVM - Inference Script
Usage:
    python inference.py "Sản phẩm tốt lắm, giao hàng nhanh!"
    python inference.py   (interactive mode)
"""

import sys
import re
import pickle
import numpy as np
from scipy.sparse import hstack, csr_matrix

# ─── Copy of preprocessing helpers (self-contained) ─────────────────────────
TEENCODE = {
    "ko": "không", "k": "không", "dc": "được", "đc": "được",
    "mn": "mọi người", "mk": "mình", "mik": "mình", "t": "tôi",
    "m": "mình", "sp": "sản phẩm", "sl": "số lượng",
    "b": "bạn", "vs": "với", "tks": "cảm ơn", "thanks": "cảm ơn",
    "ok": "ổn", "oke": "ổn", "okie": "ổn", "okê": "ổn",
    "ship": "giao hàng", "order": "đặt hàng", "shop": "cửa hàng",
    "fake": "giả", "size": "kích thước", "r": "rồi",
    "cx": "cũng", "ms": "mới", "lm": "làm",
    "vl": "rất tệ", "vcl": "rất tệ",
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


def normalize_teencode(text):
    words = text.split()
    return " ".join(TEENCODE.get(w.lower(), w) for w in words)


def preprocess(text):
    text = str(text).lower().strip()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^\w\sàáâãèéêìíòóôõùúăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹý]", " ", text)
    text = normalize_teencode(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def segment(text):
    try:
        from underthesea import word_tokenize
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


# ─── Load model ─────────────────────────────────────────────────────────────
def load_model():
    with open("model/tfidf.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open("model/svm.pkl", "rb") as f:
        model = pickle.load(f)
    return tfidf, model


# ─── Predict ────────────────────────────────────────────────────────────────
def predict(text: str, tfidf, model) -> dict:
    clean = preprocess(text)
    seg = segment(clean)

    X_tfidf = tfidf.transform([seg])
    X_hand = csr_matrix(handcrafted_features([clean]))
    X = hstack([X_tfidf, X_hand])

    label = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    classes = model.classes_
    confidence = float(proba[list(classes).index(label)])

    emoji = {"Positive": "😊", "Negative": "😠", "Neutral": "😐"}.get(label, "")
    return {
        "label": label,
        "confidence": confidence,
        "emoji": emoji,
        "all_scores": dict(zip(classes, proba.tolist())),
    }


# ─── CLI ────────────────────────────────────────────────────────────────────
def main():
    print("Loading model...", end=" ", flush=True)
    tfidf, model = load_model()
    print("OK\n")

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        result = predict(text, tfidf, model)
        print(f"Input      : {text}")
        print(f"Label      : {result['label']} {result['emoji']}")
        print(f"Confidence : {result['confidence']:.2%}")
        print(f"All scores : { {k: f'{v:.2%}' for k, v in result['all_scores'].items()} }")
    else:
        print("=== Vietnamese Sentiment Analyzer ===")
        print("Nhập văn bản để phân tích cảm xúc (gõ 'quit' để thoát)\n")
        while True:
            try:
                text = input("📝 Nhập text: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nThoát.")
                break
            if not text:
                continue
            if text.lower() in ("quit", "exit", "q"):
                print("Thoát.")
                break
            result = predict(text, tfidf, model)
            print(f"   ➜ {result['label']} {result['emoji']}  (confidence: {result['confidence']:.2%})")
            print(f"   Scores: { {k: f'{v:.2%}' for k, v in result['all_scores'].items()} }\n")


if __name__ == "__main__":
    main()
