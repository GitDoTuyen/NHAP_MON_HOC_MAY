# Fake News Detection (TF-IDF + Logistic Regression)

Dự án phát hiện tin giả tiếng Việt sử dụng TF-IDF và Logistic Regression. Bao gồm: tiền xử lý, huấn luyện mô hình, đánh giá, lưu mô hình và giao diện Flask để dự đoán.

## Cấu trúc thư mục
```
fake-news/
├─ data/
│  ├─ fake.csv
│  ├─ real.csv
│  └─ processed/news_clean.csv
├─ models/
│  └─ logreg_tfidf_pipeline.joblib
├─ src/
│  ├─ preprocessing.py
│  ├─ train_model.py
│  └─ app.py
├─ templates/
│  └─ index.html
├─ static/
│  └─ styles.css
├─ requirements.txt
└─ README.md
```

## Yêu cầu dữ liệu
- Đặt `fake.csv` và `real.csv` trong thư mục `data/`.
- Mỗi file có các cột: `title`, `text`, `subject`, `date`.

## Cài đặt
```bash
pip install -r requirements.txt
```

Nếu gặp khó khăn cài `underthesea` trên Windows, có thể dùng `pyvi` (đã kèm trong requirements) — script sẽ tự fallback.

## Huấn luyện mô hình
```bash
python src/train_model.py
```
Sau khi chạy:
- Mô hình tốt nhất được lưu tại: `models/logreg_tfidf_pipeline.joblib`
- Dữ liệu đã làm sạch lưu tại: `data/processed/news_clean.csv`
- Biểu đồ EDA và đánh giá lưu trong `models/`:
  - `label_distribution.png`, `text_length_hist.png`, `confusion_matrix.png`, `roc_curve.png`

## Chạy web app (Flask)
```bash
python src/app.py
```
Mở trình duyệt tại `http://127.0.0.1:5000` và nhập văn bản để kiểm tra.

## Ví dụ dự đoán
- "Bộ Y tế xác nhận ca bệnh đã được kiểm soát, không cần hoang mang" → thường nghiêng về "Tin thật".
- "Uống nước lạnh chữa khỏi mọi bệnh trong 3 ngày" → thường nghiêng về "Tin giả".

## Ghi chú
- Pipeline: `TfidfVectorizer(ngram_range=(1,2), max_features=20000, min_df=5, max_df=0.9)` + `LogisticRegression(class_weight='balanced')`.
- Dùng `GridSearchCV` với `clf__C ∈ {0.01, 0.1, 1, 10}` và `clf__solver ∈ {liblinear, saga}`.
- Tokenizer tiếng Việt ưu tiên `underthesea`, fallback `pyvi`; đồng thời loại bỏ stopwords cơ bản.
