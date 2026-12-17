from pathlib import Path
import re
import joblib
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "emails.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "fraud_mail_model.joblib"

def prepare_nltk():
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt", "punkt"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:
                pass

def clean_text(text):
    """Clean email text with NLTK stopword removal and lemmatization."""
    prepare_nltk()
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " URL ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    tokens = re.findall(r"[a-z]+", text)
    try:
        stop_words = set(stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 1]
    except LookupError:
        # Offline fallback: tokenization and basic filtering still work.
        tokens = [w for w in tokens if len(w) > 1 and w not in {"the", "and", "for", "you", "your", "are", "this", "that"}]
    return " ".join(tokens)

def load_dataset():
    df = pd.read_csv(DATA_PATH)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("Dataset must contain 'text' and 'label' columns.")
    df = df.dropna(subset=["text", "label"]).drop_duplicates()
    df["label"] = df["label"].astype(int)
    return df

def build_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])

def train_and_evaluate():
    df = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )
    models = {
        "Logistic Regression": build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
        "SVM": build_pipeline(LinearSVC(class_weight="balanced"))
    }
    metrics = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        metrics[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1_score": f1_score(y_test, preds, zero_division=0),
        }
    best_name = max(metrics, key=lambda name: metrics[name]["f1_score"])
    best_model = models[best_name]
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": best_model, "best_name": best_name, "metrics": metrics}, MODEL_PATH)
    return best_model, metrics, len(df)

def load_or_train_model():
    if MODEL_PATH.exists():
        try:
            saved = joblib.load(MODEL_PATH)
            df = load_dataset()
            return saved["model"], None, saved["metrics"], len(df)
        except Exception:
            pass
    model, metrics, size = train_and_evaluate()
    return model, None, metrics, size

def predict_email(text, model, _vectorizer=None):
    prediction = int(model.predict([text])[0])
    confidence = 0.0
    clf = model.named_steps["classifier"]
    if hasattr(clf, "predict_proba"):
        confidence = float(max(model.predict_proba([text])[0]))
    elif hasattr(clf, "decision_function"):
        import numpy as np
        score = float(model.decision_function([text])[0])
        confidence = float(1 / (1 + np.exp(-abs(score))))
    return prediction, confidence

def evaluate_models():
    return train_and_evaluate()
