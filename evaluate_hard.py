import re, pickle
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import (
    classification_report, accuracy_score,
    precision_score, recall_score, f1_score
)

TEENCODE = {
    "ko": "không", "k": "không", "dc": "được", "đc": "được",
    "mn": "mọi người", "mk": "mình", "sp": "sản phẩm",
    "b": "bạn", "vs": "với", "ok": "ổn", "oke": "ổn",
    "ship": "giao hàng", "order": "đặt hàng", "shop": "cửa hàng",
    "fake": "giả", "size": "kích thước", "r": "rồi", "cx": "cũng",
    "vl": "rất tệ", "vcl": "rất tệ", "ms": "mới", "lm": "làm",
}
NEGATIVE_WORDS = [
    "tệ","kém","hỏng","lỗi","fake","giả","lừa","thất vọng",
    "không hài lòng","không tốt","không đúng","chậm","sai",
    "vỡ","móp","xấu","hối hận","bực","tức","tránh",
    "không bền","nhanh hỏng","mất tiền","không xứng",
]
POSITIVE_WORDS = [
    "tốt","đẹp","hài lòng","nhanh","uy tín","chất lượng",
    "tuyệt","xuất sắc","hoàn hảo","ưng","thích","vượt",
    "đúng","cẩn thận","bền","xứng đáng","recommend",
]

def normalize_teencode(text):
    return " ".join(TEENCODE.get(w.lower(), w) for w in text.split())

def preprocess(text):
    text = str(text).lower().strip()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^\w\sàáâãèéêìíòóôõùúăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹý]", " ", text)
    text = normalize_teencode(text)
    return re.sub(r"\s+", " ", text).strip()

def segment(text):
    try:
        from underthesea import word_tokenize
        return word_tokenize(text, format="text")
    except: return text

def handcrafted_features(texts):
    feats = []
    for text in texts:
        t = text.lower()
        neg_c = sum(1 for w in NEGATIVE_WORDS if w in t)
        pos_c = sum(1 for w in POSITIVE_WORDS if w in t)
        has_contrast = 1 if any(w in t for w in ["nhưng", "tuy nhiên", "tuy vậy", "mặc dù", "nhưng mà"]) else 0
        # "không + positive_word" = negative signal
        neg_negation = sum(1 for w in POSITIVE_WORDS if ("không " + w) in t or ("chưa " + w) in t)
        feats.append([
            neg_c,
            pos_c,
            text.count("!"),
            len(re.findall(r"[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯ]", text)),
            1 if any(w in t for w in ["không","chẳng","chưa","đừng"]) else 0,
            1 if any(w in t for w in ["rất","quá","lắm","cực kỳ","siêu"]) else 0,
            len(text.split()),
            1 if any(w in t for w in ["5 sao","5sao","tuyệt vời","xuất sắc"]) else 0,
            has_contrast,
            1 if (has_contrast and neg_c > 0 and pos_c > 0) else 0,
            neg_c - pos_c + neg_negation,
            1 if any(w in t for w in ["tạm","bình thường","trung bình","chấp nhận","ổn thôi","tạm ổn"]) else 0,
            neg_negation,
        ])
    return np.array(feats, dtype=np.float32)

with open("model/tfidf.pkl","rb") as f: tfidf = pickle.load(f)
with open("model/svm.pkl",  "rb") as f: model = pickle.load(f)

df = pd.read_csv("data/hard_test.csv")
df["clean"] = df["text"].apply(preprocess)
df["seg"]   = df["clean"].apply(segment)

X_tfidf = tfidf.transform(df["seg"].tolist())
X_hand  = csr_matrix(handcrafted_features(df["clean"].tolist()))
X = hstack([X_tfidf, X_hand])

y_true = df["label"].tolist()
y_pred = model.predict(X).tolist()

acc       = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
recall    = recall_score(y_true, y_pred, average="macro", zero_division=0)
f1        = f1_score(y_true, y_pred, average="macro", zero_division=0)
rep       = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
rec_neg   = rep.get("Negative", {}).get("recall", 0.0)

W = 55
print("\n" + "="*W)
print("  KẾT QUẢ TRÊN TẬP TEST KHÓ (câu mơ hồ, mixed)")
print("="*W)
print(f"  {'Accuracy':<25} {acc:>9.2%}")
print(f"  {'Precision (macro)':<25} {precision:>9.2%}")
print(f"  {'Recall (macro)':<25} {recall:>9.2%}")
print(f"  {'Recall (Negative)':<25} {rec_neg:>9.2%}")
print(f"  {'Macro F1-score':<25} {f1:>9.2%}")
print("="*W)
print(f"\n  {'Recall (Negative) ≥ 90%':<35} {'Đạt ✓' if rec_neg>=0.9 else 'Chưa đạt ✗'}  ({rec_neg:.2%})")
print(f"  {'Macro F1-score ≥ 75%':<35} {'Đạt ✓' if f1>=0.75    else 'Chưa đạt ✗'}  ({f1:.2%})")
print("="*W)
print("\n  CHI TIẾT TỪNG NHÃN:\n")
print(classification_report(y_true, y_pred, zero_division=0))

wrong = [(r,p,t) for r,(p,t) in zip(df["text"], zip(y_pred, y_true)) if p!=t]
if wrong:
    print(f"  Dự đoán sai {len(wrong)}/{len(df)} câu:")
    for txt, pred, true in wrong:
        print(f"    [{true}→{pred}] {txt[:70]}")
