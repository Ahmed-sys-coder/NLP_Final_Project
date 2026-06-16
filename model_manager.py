from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocessing import preprocess_text

SAMPLE_DATA = [
    ("mashallah product bohat acha recommended", "Positive"),
    ("service bohat behtareen fast delivery", "Positive"),
    ("camera quality bohat achi hai", "Positive"),
    ("bilkul zabardast experience", "Positive"),
    ("product pyara aur useful", "Positive"),
    ("alhamdulillah order bohat acha mila", "Positive"),
    ("fast charging aur battery achi", "Positive"),
    ("excellent product paisay vasool", "Positive"),
    ("quality best hai recommend karta hun", "Positive"),
    ("bohat acha app easy to use", "Positive"),
    ("product kharab nikla", "Negative"),
    ("delivery bohat slow aur service bekar", "Negative"),
    ("camera quality buri hai", "Negative"),
    ("bilkul recommend nahi karta", "Negative"),
    ("battery timing kharab", "Negative"),
    ("waste of money product bekar", "Negative"),
    ("order late aya aur packing kharab", "Negative"),
    ("app crash hoti hai", "Negative"),
    ("support response nahi deta", "Negative"),
    ("quality low aur price zyada", "Negative"),
    ("product normal hai", "Neutral"),
    ("delivery time average tha", "Neutral"),
    ("abhi use kar raha hun", "Neutral"),
    ("features theek hain", "Neutral"),
    ("price market jaisi hai", "Neutral"),
    ("order receive ho gaya", "Neutral"),
    ("color same hai picture jaisa", "Neutral"),
    ("maine product check karna hai", "Neutral"),
    ("service average hai", "Neutral"),
    ("normal experience tha", "Neutral"),
]

# Add Roman Urdu noisy variants so preprocessing/demo behaves realistically.
AUGMENTED = [
    ("MshaAllah! Ye product boht hi achha hy, bilkul slow nhi hai? 100% recommended.", "Positive"),
    ("Masha Allah product bht acha hai", "Positive"),
    ("ye product bohot behtreen hai", "Positive"),
    ("bilkul accha phone hai", "Positive"),
    ("delivery sloww hai aur product khrab", "Negative"),
    ("nhi recommend karta product kharaab", "Negative"),
    ("boht bekaar service", "Negative"),
    ("product theek hai kuch khaas nahi", "Neutral"),
]


def build_synthetic_dataset():
    positive_terms = ["bohat acha", "behtareen", "zabardast", "recommended", "excellent", "best quality", "fast delivery", "paisay vasool", "pyara product", "alhamdulillah acha"]
    negative_terms = ["kharab", "bohat slow", "bekar", "recommend nahi", "waste of money", "buri quality", "late delivery", "battery kharab", "low quality", "support nahi"]
    neutral_terms = ["normal", "average", "theek", "receive ho gaya", "abhi use kar raha", "price same", "color same", "features theek", "ordinary", "kuch khas nahi"]
    subjects = ["product", "service", "app", "camera", "delivery", "battery", "quality", "order", "phone", "software"]
    rows = []
    for term in positive_terms:
        for sub in subjects:
            rows.append((f"mashallah {sub} {term}", "Positive"))
    for term in negative_terms:
        for sub in subjects:
            rows.append((f"{sub} {term}", "Negative"))
    for term in neutral_terms:
        for sub in subjects:
            rows.append((f"{sub} {term}", "Neutral"))
    rows.extend(SAMPLE_DATA + AUGMENTED)
    return rows


@dataclass
class PredictionResult:
    model: str
    label: str
    confidence: float


class SentimentModelManager:
    def __init__(self) -> None:
        self.models: Dict[str, Pipeline] = {}
        self.metrics: List[dict] = []
        self.trained = False
        self.train()

    def _dataset(self) -> pd.DataFrame:
        df = pd.DataFrame(build_synthetic_dataset(), columns=["comment", "sentiment"])
        df["clean_comment"] = df["comment"].apply(preprocess_text)
        return df

    def _make_pipeline(self, estimator) -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(max_features=2500, ngram_range=(1, 2))),
            ("model", estimator),
        ])

    def train(self) -> List[dict]:
        df = self._dataset()
        X = df["clean_comment"]
        y = df["sentiment"]
        stratify = y if y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=stratify
        )

        model_specs = {
            "Naive Bayes": MultinomialNB(),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Linear SVM": LinearSVC(),
            "Deep Neural Network (MLP)": MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                max_iter=600,
                random_state=42,
                early_stopping=False,
            ),
        }

        metrics = []
        for name, estimator in model_specs.items():
            pipe = self._make_pipeline(estimator)
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            metrics.append({
                "model": name,
                "accuracy": round(float(accuracy_score(y_test, preds)) * 100, 2),
                "f1_score": round(float(f1_score(y_test, preds, average="weighted")) * 100, 2),
                "type": "Deep Learning" if "Neural" in name else "Machine Learning",
            })
            self.models[name] = pipe
        self.metrics = metrics
        self.trained = True
        return metrics

    def predict(self, text: str) -> dict:
        if not self.trained:
            self.train()
        clean = preprocess_text(text)
        results = []
        for name, pipe in self.models.items():
            label = pipe.predict([clean])[0]
            confidence = 0.0
            model = pipe.named_steps["model"]
            if hasattr(model, "predict_proba"):
                probs = pipe.predict_proba([clean])[0]
                confidence = float(np.max(probs)) * 100
            elif hasattr(model, "decision_function"):
                score = pipe.decision_function([clean])
                confidence = min(99.0, max(55.0, float(np.max(np.abs(score))) * 20 + 55))
            results.append({"model": name, "label": str(label), "confidence": round(confidence, 2)})

        labels = [r["label"] for r in results]
        consensus = max(set(labels), key=labels.count)
        return {"input": text, "clean_text": clean, "consensus": str(consensus), "predictions": results}
