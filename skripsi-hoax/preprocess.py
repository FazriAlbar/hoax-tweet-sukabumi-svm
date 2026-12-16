import re
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Inisialisasi sekali saat modul di-import
_factory = StemmerFactory()
_stemmer = _factory.create_stemmer()
_stop_words = set(stopwords.words('indonesian'))


def preprocess(text: str) -> str:
    """
    Preprocessing teks — HARUS identik dengan notebook Bab IV.
    Urutan: case folding -> hapus URL -> hapus mention -> hapus hashtag
            -> hapus angka & simbol -> hapus spasi berlebih
            -> tokenization -> stopword removal -> stemming
    """
    text = str(text).lower()                              # case folding
    text = re.sub(r'http\S+|www\.\S+', '', text)          # hapus URL
    text = re.sub(r'@\w+', '', text)                      # hapus mention
    text = re.sub(r'#\w+', '', text)                      # hapus hashtag
    text = re.sub(r'[^a-zA-Z\s]', '', text)               # hapus angka & simbol
    text = re.sub(r'\s+', ' ', text).strip()              # rapikan spasi
    tokens = text.split()                                 # tokenization
    tokens = [t for t in tokens if t not in _stop_words]  # stopword removal
    tokens = [_stemmer.stem(t) for t in tokens]           # stemming
    return ' '.join(tokens)