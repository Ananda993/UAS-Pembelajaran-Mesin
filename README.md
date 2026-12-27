# Klasifikasi Sentimen Ulasan Marketplace (Multinomial Naive Bayes)

## Cara menjalankan
    pip install -r requirements.txt
    python train.py
    python predict.py "barangnya bagus banget"

## Konfigurasi
Seed, rasio split, dan parameter tuning ada di `config.json` (seed = 42).

## Data
https://www.kaggle.com/datasets/taqiyyaghazi/indonesian-marketplace-product-reviews
Salinan: `data/reviews.csv`

## Catatan
Muat model hanya bila `preprocessing.py` berada di folder yang sama.

## Penggunaan AI
Kode disusun dengan bantuan Claude (Anthropic).
