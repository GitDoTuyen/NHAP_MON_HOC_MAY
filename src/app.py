"""
Flask app: nạp mô hình TF-IDF + Logistic Regression đã huấn luyện và cung cấp giao diện web
để dự đoán tin giả/tin thật.
"""

from __future__ import annotations

import os
from typing import Tuple


import joblib
from flask import Flask, render_template, request

# Định nghĩa lại custom_tokenizer để joblib có thể load pipeline
def custom_tokenizer(s):
    from preprocessing import preprocess_text
    return preprocess_text(s)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "logreg_tfidf_pipeline.joblib")

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"), static_folder=os.path.join(BASE_DIR, "static"))

# Nạp model khi khởi động server
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    print(f"[Cảnh báo] Không tìm thấy mô hình tại {MODEL_PATH}. Hãy chạy python src/train_model.py trước.")


def predict_text(text: str) -> Tuple[str, float]:
    """Dự đoán nhãn và xác suất (tin thật) cho văn bản đầu vào."""
    assert model is not None, "Model chưa được nạp."
    prob_real = float(model.predict_proba([text])[0][1])
    label = "Tin thật" if prob_real >= 0.5 else "Tin giả"
    return label, prob_real


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result=None)


@app.route("/predict", methods=["POST"])
def predict():
    input_text = request.form.get("news_text", "").strip()
    if not input_text:
        return render_template("index.html", result={"error": "Vui lòng nhập văn bản."})
    try:
        label, prob_real = predict_text(input_text)
        return render_template("index.html", result={"label": label, "prob": prob_real, "text": input_text})
    except Exception as e:
        return render_template("index.html", result={"error": f"Lỗi dự đoán: {e}"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
