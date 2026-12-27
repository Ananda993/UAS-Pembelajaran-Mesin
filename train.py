"""Training, tuning, evaluasi, dan penyimpanan model."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from preprocessing import bersihkan_banyak

cfg = json.loads(Path("config.json").read_text())
Path("model").mkdir(exist_ok=True)
Path("output").mkdir(exist_ok=True)

# 1. Data
df = pd.read_csv(cfg["data_path"]).drop_duplicates().reset_index(drop=True)
df["label"] = df["label"].astype(int)

# 2. Split (sama seperti UTS)
X_train, X_test, y_train, y_test = train_test_split(
    df["reviews"], df["label"], test_size=cfg["test_size"],
    random_state=cfg["seed"], stratify=df["label"])
print(f"Data latih: {len(X_train)} | Data uji: {len(X_test)}")

# 3. Pembersihan teks (berbasis aturan, tidak belajar dari data: aman dari leakage)
train_bersih = bersihkan_banyak(X_train)
test_bersih = bersihkan_banyak(X_test)

# 4. Tuning dengan validasi silang, hanya pada data latih
cv = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
pipe = Pipeline([("vec", CountVectorizer()), ("nb", MultinomialNB())])
grid = GridSearchCV(pipe, {
    "vec__ngram_range": [tuple(n) for n in cfg["ngram_range"]],
    "vec__max_features": cfg["max_features"],
    "nb__alpha": cfg["alpha"],
}, cv=cv, scoring=cfg["scoring"])
grid.fit(train_bersih, y_train)
print("Parameter terbaik:", grid.best_params_)
print(f"F1-macro validasi silang: {grid.best_score_:.4f}")

# Pembanding (juga hanya pada data latih)
for nama, vec in [("CountVectorizer awal (UTS)", CountVectorizer(max_features=1000)),
                  ("TF-IDF", TfidfVectorizer(max_features=1000))]:
    skor = cross_val_score(Pipeline([("vec", vec), ("nb", MultinomialNB())]),
                           train_bersih, y_train, cv=cv, scoring=cfg["scoring"])
    print(f"Pembanding {nama}: {skor.mean():.4f}")

# 5. Testing
model = grid.best_estimator_
pred = model.predict(test_bersih)
proba = model.predict_proba(test_bersih)[:, 1]
print("\n" + classification_report(y_test, pred, digits=4,
                                   target_names=["Negatif", "Positif"]))
print("F1-macro data uji:", round(f1_score(y_test, pred, average="macro"), 4))
cm = confusion_matrix(y_test, pred)
print("Confusion matrix:\n", cm)

ConfusionMatrixDisplay(cm, display_labels=["Negatif", "Positif"]).plot(cmap="Blues")
plt.title("Confusion Matrix - Data Uji")
plt.savefig("output/confusion_matrix.png", dpi=150, bbox_inches="tight")

hasil = pd.DataFrame({"ulasan": X_test.values, "teks_bersih": test_bersih,
                      "asli": y_test.values, "prediksi": pred,
                      "prob_positif": proba.round(3)})
hasil.to_csv("output/prediksi_test.csv", index=False)

# 6. Simpan preprocessing + model jadi satu pipeline
final = Pipeline([("bersih", FunctionTransformer(bersihkan_banyak))] + model.steps)
joblib.dump(final, "model/sentiment_pipeline.joblib")
print("\nModel disimpan di model/sentiment_pipeline.joblib")
