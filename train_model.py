"""
train_model.py
===============
Langkah 2: Melatih model dari data yang sudah dikumpulkan (data/dataset.csv).

Cara pakai:
    python train_model.py

Output:
    model/gesture_model.joblib   -> model klasifikasi terlatih
    model/labels.joblib          -> daftar label yang dikenali
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

DATA_FILE = os.path.join("data", "dataset.csv")
MODEL_DIR = "model"
MODEL_FILE = os.path.join(MODEL_DIR, "gesture_model.joblib")
LABELS_FILE = os.path.join(MODEL_DIR, "labels.joblib")


def main():
    if not os.path.isfile(DATA_FILE):
        print(f"ERROR: {DATA_FILE} tidak ditemukan. Jalankan collect_data.py dulu.")
        return

    df = pd.read_csv(DATA_FILE)
    if df.empty:
        print("ERROR: Dataset kosong. Rekam data dulu dengan collect_data.py.")
        return

    label_counts = df["label"].value_counts()
    print("Jumlah sampel per label:")
    print(label_counts)

    too_few = label_counts[label_counts < 30]
    if not too_few.empty:
        print("\nPERINGATAN: label berikut punya sampel sangat sedikit (<30),")
        print("sebaiknya rekam lebih banyak agar model lebih akurat:")
        print(too_few)

    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if label_counts.min() > 1 else None
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nHasil evaluasi pada data uji:")
    print(classification_report(y_test, y_pred))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    joblib.dump(sorted(y.unique().tolist()), LABELS_FILE)

    print(f"\nModel tersimpan di: {MODEL_FILE}")
    print(f"Daftar label tersimpan di: {LABELS_FILE}")


if __name__ == "__main__":
    main()
