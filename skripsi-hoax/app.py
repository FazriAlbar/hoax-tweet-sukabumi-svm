import os
import numpy as np
import joblib
from flask import Flask, render_template, request
from preprocess import preprocess

# =========================================================
# LOAD MODEL & VECTORIZER
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, 'model', 'svm_model.pkl'))
vectorizer = joblib.load(os.path.join(BASE_DIR, 'model', 'tfidf_vectorizer.pkl'))

app = Flask(__name__)


# =========================================================
# FUNGSI BANTUAN
# =========================================================
def hitung_skor_hoax(decision_value: float) -> float:
    """Ubah decision_function jadi skor kecenderungan Hoax 0-100."""
    skor = 1.0 / (1.0 + np.exp(decision_value))
    return round(skor * 100, 2)


def tentukan_zona(skor_hoax: float):
    """Tiga zona: Valid (<40), Tidak Yakin (40-60), Terindikasi Hoax (>60)."""
    if skor_hoax < 40:
        return "Valid", "zona-valid"
    elif skor_hoax <= 60:
        return "Tidak Yakin", "zona-ragu"
    else:
        return "Terindikasi Hoax", "zona-hoax"


def ambil_ngram_penentu(text_processed: str, top_n: int = 8):
    """Ambil N-Gram paling berpengaruh (TF-IDF x koefisien SVM)."""
    X = vectorizer.transform([text_processed])
    coef = model.coef_.toarray()[0]
    feature_names = vectorizer.get_feature_names_out()

    nonzero_idx = X.nonzero()[1]
    if len(nonzero_idx) == 0:
        return []

    nilai_tfidf = X[0, nonzero_idx].toarray()[0]
    kontribusi = nilai_tfidf * coef[nonzero_idx]

    items = list(zip(feature_names[nonzero_idx], kontribusi))
    items.sort(key=lambda x: abs(x[1]), reverse=True)
    items = items[:top_n]

    return [
        {"ngram": ng, "bobot": round(float(v), 4),
         "arah": "Valid" if v > 0 else "Hoax"}
        for ng, v in items
    ]


# =========================================================
# ROUTES
# =========================================================
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    teks_asli = request.form.get('teks', '').strip()

    if not teks_asli:
        return render_template('index.html',
                               error="Silakan masukkan teks tweet terlebih dahulu.",
                               teks_asli=teks_asli)

    teks_bersih = preprocess(teks_asli)

    if not teks_bersih:
        return render_template('index.html',
                               error="Teks terlalu pendek atau tidak mengandung kata yang dapat dianalisis.",
                               teks_asli=teks_asli)

    X = vectorizer.transform([teks_bersih])
    d = model.decision_function(X)[0]
    skor_hoax = hitung_skor_hoax(d)
    label_zona, kelas_css = tentukan_zona(skor_hoax)
    ngram_penentu = ambil_ngram_penentu(teks_bersih)

    # Untuk gauge SVG: keliling lingkaran r=54 => 339.29
    gauge_dash = round(339.29 * (1 - skor_hoax / 100), 2)

    return render_template('index.html',
                           teks_asli=teks_asli,
                           teks_bersih=teks_bersih,
                           skor_hoax=skor_hoax,
                           gauge_dash=gauge_dash,
                           label_zona=label_zona,
                           kelas_css=kelas_css,
                           ngram_penentu=ngram_penentu)


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)