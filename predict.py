"""Pemakaian: python predict.py "barangnya bagus banget" """
import sys

import joblib

model = joblib.load("model/sentiment_pipeline.joblib")
teks = sys.argv[1:] or [input("Masukkan ulasan: ")]

for t, p in zip(teks, model.predict_proba(teks)):
    label = "POSITIF" if p[1] >= 0.5 else "NEGATIF"
    print(f"{label} (probabilitas positif {p[1]:.3f}): {t}")
