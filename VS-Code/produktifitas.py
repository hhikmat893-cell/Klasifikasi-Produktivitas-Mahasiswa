from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
OUTPUT_DIR = BASE_DIR / "Output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Kamus Encoding disimpan bersama model agar konsisten dipakai di aplikasi web
ENCODERS = {
    "jam_belajar": {"< 1 Jam": 0, "1-2 Jam": 1, "3 - 4 Jam": 2, "> 4 Jam": 3},
    "absensi": {"Tidak pernah absen (0 Kali)": 0, "1-2 Kali": 1, "3-4 kali": 2, "Lebih dari 4 kali": 3},
    "ipk": {"0": 0, "< 2,50": 1, "2,50 - 3,00": 2, "3,01-3,50": 3, ">3,50": 4},
    "durasi_hp": {"< 2 Jam": 0, "2-4 Jam": 1, "5-7 Jam": 2, "> 7 Jam": 3},
    "gaya_belajar": {
        "Langsung praktik atau mencoba sendiri": 0,
        "Melihat gambar, diagram, atau video (Visual)": 1,
        "Mendengarkan penjelasan atau berdiskusi (Auditori)": 2,
        "Membaca buku atau membuat catatan": 3,
    },
}


def main():
    # 1. Muat dataset hasil preprocessing
    full_df = pd.read_csv(DATA_DIR / "dataset_encoded.csv")
    train_df = pd.read_csv(DATA_DIR / "train_data.csv")
    test_df = pd.read_csv(DATA_DIR / "test_data.csv")

    X_full = full_df.drop(columns=["produktivitas"])
    y_full = full_df["produktivitas"]

    X_train = train_df.drop(columns=["produktivitas"])
    y_train = train_df["produktivitas"]

    X_test = test_df.drop(columns=["produktivitas"])
    y_test = test_df["produktivitas"]

    # 2. Definisi 2 Model Klasifikasi
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Categorical Naive Bayes": CategoricalNB(),
    }

    # 3. Evaluasi 5-Fold Stratified Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    cv_summary = []

    print("=== HASIL 5-FOLD STRATIFIED CROSS-VALIDATION ===")
    for name, model in models.items():
        res = cross_validate(model, X_full, y_full, cv=skf, scoring=scoring)
        row = {
            "Model": name,
            "CV_Accuracy": round(res["test_accuracy"].mean(), 4),
            "CV_Precision": round(res["test_precision_macro"].mean(), 4),
            "CV_Recall": round(res["test_recall_macro"].mean(), 4),
            "CV_F1": round(res["test_f1_macro"].mean(), 4),
        }
        cv_summary.append(row)
        print(row)

    pd.DataFrame(cv_summary).to_csv(OUTPUT_DIR / "hasil_cv.csv", index=False)

    # 4. Evaluasi pada Data Uji (20% Test Set) & Confusion Matrix
    labels_order = ["Rendah", "Sedang", "Tinggi"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    print("\n=== HASIL EVALUASI DATA UJI (26 SAMPEL) ===")
    for idx, (name, model) in enumerate(models.items()):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred, target_names=labels_order, digits=4))

        cm = confusion_matrix(y_test, y_pred, labels=labels_order)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels_order, yticklabels=labels_order, ax=axes[idx]
        )
        axes[idx].set_title(f"Confusion Matrix - {name}")
        axes[idx].set_xlabel("Prediksi Model")
        axes[idx].set_ylabel("Label Aktual")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "5_confusion_matrix_model.png", dpi=300)
    plt.close()
    print(f"\nGambar Confusion Matrix disimpan ke: {OUTPUT_DIR / '5_confusion_matrix_model.png'}")

    # 5. Latih ulang pada 100% data bersih & simpan artefak model untuk aplikasi
    final_models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_full, y_full),
        "Categorical Naive Bayes": CategoricalNB().fit(X_full, y_full),
    }
    joblib.dump(
        {"models": final_models, "encoders": ENCODERS, "cv_summary": cv_summary},
        OUTPUT_DIR / "model_produktivitas.pkl",
    )
    print(f"Artefak model disimpan ke: {OUTPUT_DIR / 'model_produktivitas.pkl'}")


if __name__ == "__main__":
    main()