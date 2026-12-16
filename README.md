# Classification of Hoax and Valid Sukabumi Tweets Using SVM and N-Gram

Dataset, source code, and web application accompanying the article
**"Classification of Hoax and Valid Sukabumi Tweets Using SVM and N-Gram"**
(Fazri Albar Permana, Asriyanik, Winda Apriandari; Universitas Muhammadiyah Sukabumi),
submitted to the *Journal of Intelligent Systems and Information Technology* (JISIT).

Live demo: https://falbar6.pythonanywhere.com/

## Overview

This project builds a binary classifier that recognizes **hoax-related** tweets about Sukabumi on platform X
using a linear-kernel Support Vector Machine (SVM) with TF-IDF N-Gram features. The work follows CRISP-DM.

- **Hoax**: a tweet that discusses, reports, or clarifies information declared a hoax.
- **Valid**: a tweet unrelated to hoax issues (generally news reporting of events).
- The labels do **not** state that a tweet has been proven true or false. The model recognizes hoax-related
  tweets; it does not fact-check.

## Data

| Item | Value |
|---|---|
| Source | Public tweets, Indonesian language, keyword "Sukabumi" |
| Period | January 2023 - December 2024 |
| Collection | Web scraping with Tweet-Harvest v2.6.1 (`Sukabumi lang:id since:2023-01-01 until:2024-12-31`) |
| Labeled tweets | 2,000 (1,894 Valid, 106 Hoax) from 95 unique accounts |
| After preprocessing | 1,999 (1,894 Valid, 105 Hoax); one empty tweet removed |
| Split | Stratified 80:20 (1,599 train / 400 test), `random_state=42` |

Only public tweets were collected, for academic purposes. Account identities are not included in the dataset.

## Method

1. **Preprocessing**: case folding, cleaning, tokenization, NLTK Indonesian stopword removal, Sastrawi stemming.
2. **Features**: `TfidfVectorizer(ngram_range=(1,2), max_features=5000, min_df=2)` fitted on training data only (4,458 features).
3. **Imbalance**: SMOTE (`k=5`, `random_state=42`) on training data only.
4. **Model**: linear SVM (`C=1.0`, `random_state=42`), chained with TF-IDF and SMOTE in one pipeline.
5. **Evaluation**: accuracy, precision, recall, F1 (Hoax = positive class), confusion matrix, stratified 5-fold cross-validation.
6. **Extra analyses**: N-Gram variations (1,1), (2,2), (3,3), (1,2), (1,3); characteristic N-Grams from SVM
   coefficients; dependence on the marker word "hoax/hoaks".
7. **Deployment**: Flask web application. The SVM decision value `d` is rescaled to a Hoax Score
   `100 / (1 + e^d)`; below 40 = Valid, 40-60 = Uncertain, above 60 = Hoax-Indicated.
   The score is a rescaling, not a calibrated probability.

## Main results (test data, 400 tweets)

| Metric | Value |
|---|---|
| Accuracy | 99.50% |
| Precision (Hoax) | 100% |
| Recall (Hoax) | 90.48% |
| F1-score (Hoax) | 95.00% (94.19% +/- 5.47% in 5-fold CV) |

**Important limitation:** 98 of the 105 Hoax tweets contain the marker word "hoax/hoaks". When this word is
removed, the Hoax F1-score falls to 48.48%. The model therefore recognizes tweets that explicitly discuss hoaxes
and cannot yet verify the truth of information. Other limitations: labeling by a single researcher, data dominated
by media and institutional accounts, City and Regency of Sukabumi not separated, only 21 Hoax tweets in the test set.

## Repository structure

```
.
├── README.md
├── dataset_labeled_2000.xlsx      # labeled tweets (text + label: Hoax / Valid)
├── Skripsi_Fazri_Final.ipynb      # preprocessing, training, evaluation (Google Colab)
└── skripsi-hoax/                  # Flask web application and model files
```

## How to run

### Notebook (Google Colab)

1. Open `Skripsi_Fazri_Final.ipynb` in Google Colab (upload it, or use "Open in Colab" from GitHub).
2. Upload `dataset_labeled_2000.xlsx` to the Colab session (or mount Google Drive and edit the file path in the notebook).
3. Run all cells in order.

### Web application (local)

```bash
git clone https://github.com/FazriAlbar/hoax-tweet-sukabumi-svm.git
cd hoax-tweet-sukabumi-svm/skripsi-hoax
python -m venv venv
# Windows: venv\Scripts\activate    |   Linux/macOS: source venv/bin/activate
pip install flask scikit-learn imbalanced-learn nltk PySastrawi joblib pandas openpyxl
python app.py
```

Then open http://127.0.0.1:5000 in a browser. A hosted version is available at https://falbar6.pythonanywhere.com/.

## Main libraries

`pandas`, `scikit-learn`, `imbalanced-learn`, `nltk`, `PySastrawi`, `joblib`, `Flask`, `openpyxl`.

## Citation

If you use this repository, please cite the article (details will be updated after publication):

```
F. A. Permana, Asriyanik, and W. Apriandari, "Classification of Hoax and Valid Sukabumi Tweets
Using SVM and N-Gram," Journal of Intelligent Systems and Information Technology, 2027.
```

## License

- Code: MIT License
- Dataset: CC BY 4.0

## Contact

Fazri Albar Permana - falbarpermana@ummi.ac.id
Supervisors: Asriyanik (asriyanik263@ummi.ac.id), Winda Apriandari (winda.apriandari@ummi.ac.id)
Program Studi Teknik Informatika, Universitas Muhammadiyah Sukabumi, Indonesia.
