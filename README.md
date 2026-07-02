# 🇻🇳 Vietnamese Sentiment Analysis — Linear SVM

Phân loại cảm xúc văn bản tiếng Việt (đánh giá sản phẩm) thành **3 nhãn**: `Positive` 😊 · `Negative` 😠 · `Neutral` 😐

## ✨ Tính năng

- **Preprocessing**: loại bỏ URL, chuẩn hóa teencode tiếng Việt
- **Word Segmentation**: `underthesea`
- **TF-IDF**: 50,000 features, unigram + bigram
- **8 Handcrafted features**: từ tiêu cực/tích cực, dấu chấm than, phủ định, tăng cường nghĩa…
- **Linear SVM** với `class_weight={'Negative': 3}` + hiệu chỉnh xác suất

---

## 📁 Cấu trúc thư mục

```
vietnamese-sentiment-svm/
├── data/
│   └── train.csv          # Dữ liệu huấn luyện (tự sinh)
├── model/
│   ├── tfidf.pkl          # TF-IDF vectorizer đã fit
│   └── svm.pkl            # Mô hình SVM đã train
├── gen_data.py            # Script sinh dữ liệu mẫu
├── train.py               # Script huấn luyện mô hình
├── inference.py           # Script suy luận (inference)
├── setup.sh               # Script cài đặt & chạy tự động
├── requirements.txt
└── README.md
```

---

## ⚙️ Cài đặt

### Yêu cầu
- Linux Mint (hoặc Ubuntu/Debian)
- Python 3.9+
- VS Code (khuyến nghị)

### Cách 1: Chạy tự động (khuyến nghị)

```bash
cd vietnamese-sentiment-svm
bash setup.sh
```

Script này sẽ tự động:
1. Tạo virtual environment
2. Cài tất cả thư viện
3. Sinh dữ liệu huấn luyện
4. Train mô hình SVM

### Cách 2: Cài thủ công

```bash
cd vietnamese-sentiment-svm

# Tạo virtual environment
python3 -m venv venv
source venv/bin/activate

# Cài thư viện
pip install -r requirements.txt

# Sinh dữ liệu
python3 gen_data.py

# Huấn luyện
python3 train.py
```

---

## 🚀 Chạy Demo

### Inference một câu

```bash
source venv/bin/activate
python3 inference.py "Sản phẩm tốt lắm, giao hàng nhanh!"
```

Kết quả mẫu:
```
Input      : Sản phẩm tốt lắm, giao hàng nhanh!
Label      : Positive 😊
Confidence : 94.32%
All scores : {'Negative': '1.23%', 'Neutral': '4.45%', 'Positive': '94.32%'}
```

### Chế độ tương tác

```bash
source venv/bin/activate
python3 inference.py
```

```
=== Vietnamese Sentiment Analyzer ===
Nhập văn bản để phân tích cảm xúc (gõ 'quit' để thoát)

📝 Nhập text: Hàng về bị lỗi, shop không hỗ trợ, rất tức!
   ➜ Negative 😠  (confidence: 97.15%)

📝 Nhập text: Sản phẩm bình thường, dùng tạm được
   ➜ Neutral 😐  (confidence: 81.43%)
```

---

## 📦 Requirements

```
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
scipy>=1.11.0
underthesea>=6.8.0
```

---

## 🧠 Chi tiết Pipeline

```
Raw text
   │
   ▼
Preprocessing
  • lowercase
  • xóa URL (http/www)
  • chuẩn hóa teencode (ko→không, sp→sản phẩm...)
  • xóa ký tự đặc biệt
   │
   ▼
Word Segmentation (underthesea)
  "giao hàng nhanh" → "giao_hàng nhanh"
   │
   ├──► TF-IDF (50k features, 1-2gram, sublinear_tf=True)
   │
   └──► 8 Handcrafted Features
         [neg_count, pos_count, exclamation,
          caps_count, has_negation, has_intensifier,
          word_count, five_star_signal]
   │
   ▼
Concatenate (hstack)
   │
   ▼
Linear SVM
  class_weight={'Negative': 3}
  + CalibratedClassifierCV (probability=True)
   │
   ▼
Label + Confidence Score
```

---

## 📊 Hiệu năng

| Metric | Score |
|--------|-------|
| 5-fold CV F1-macro | ~0.93+ |
| Negative recall | cao (nhờ class_weight=3) |

> Dataset mẫu có **2000 câu** (667 mỗi nhãn). Thay `data/train.csv` bằng dữ liệu thực tế để cải thiện độ chính xác.

---

## 📝 License

MIT
