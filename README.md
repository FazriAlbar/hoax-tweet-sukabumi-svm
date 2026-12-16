# hoax-tweet-sukabumi-svm

Supporting materials (data, code, and demo app) for a research article on detecting hoax-related tweets about Sukabumi.
Article details will be added here after publication.

Demo: https://falbar6.pythonanywhere.com/

## Contents

| File / folder | Description |
|---|---|
| `dataset_labeled_2000.xlsx` | Labeled tweets (text and class label: Hoax / Valid) |
| `Skripsi_Fazri_Final.ipynb` | Google Colab notebook for the whole experiment |
| `skripsi-hoax/` | Flask web application and saved model files |

## Usage

**Notebook:** open `Skripsi_Fazri_Final.ipynb` in Google Colab, upload the dataset file, and run the cells in order.

**Web app (local):**

```bash
git clone https://github.com/FazriAlbar/hoax-tweet-sukabumi-svm.git
cd hoax-tweet-sukabumi-svm/skripsi-hoax
pip install flask scikit-learn imbalanced-learn nltk PySastrawi joblib pandas openpyxl
python app.py
```

Then open http://127.0.0.1:5000.

## Notes

- Only public tweets are included, for academic purposes; no account identities.
- The class label marks hoax-related discussion, not verified truth or falsehood.

## License

Code: MIT. Dataset: CC BY 4.0.

## Contact

Fazri Albar Permana, Universitas Muhammadiyah Sukabumi.
