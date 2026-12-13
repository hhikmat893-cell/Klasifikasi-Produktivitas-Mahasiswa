from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "Data" / "DataAwalModelML.csv"
DATA_DIR = BASE_DIR / "Data"

# Kamus Encoding Fitur Kategorikal & Ordinal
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
    # 1. Load Data Bersih (130 baris)
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"Data awal dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")

    # 2. Rename Kolom & Hapus Kolom ID dari Fitur
    df.columns = [
        "id", "jam_belajar", "absensi", "ipk", "durasi_hp",
        "gaya_belajar", "jadwal_jelas", "jarang_menunda",
        "lelah_fisik", "sulit_konsentrasi", "produktivitas",
    ]
    df["ipk"] = df["ipk"].astype(str).str.strip()

    # 3. Encoding Fitur (Teks -> Angka & Skala Likert 1-5 -> 0-4)
    df_encoded = pd.DataFrame({
        "jam_belajar": df["jam_belajar"].map(ENCODERS["jam_belajar"]),
        "absensi": df["absensi"].map(ENCODERS["absensi"]),
        "ipk": df["ipk"].map(ENCODERS["ipk"]),
        "durasi_hp": df["durasi_hp"].map(ENCODERS["durasi_hp"]),
        "gaya_belajar": df["gaya_belajar"].map(ENCODERS["gaya_belajar"]),
        "jadwal_jelas": df["jadwal_jelas"] - 1,
        "jarang_menunda": df["jarang_menunda"] - 1,
        "lelah_fisik": df["lelah_fisik"] - 1,
        "sulit_konsentrasi": df["sulit_konsentrasi"] - 1,
        "produktivitas": df["produktivitas"],
    })

    # Verifikasi tidak ada nilai kosong setelah encoding
    assert df_encoded.isnull().sum().sum() == 0, "Terdapat nilai NaN setelah encoding!"
    print("\nContoh 5 baris hasil encoding:")
    print(df_encoded.head())

    # 4. Pembagian Data Latih (80%) & Data Uji (20%) secara Stratified
    X = df_encoded.drop(columns=["produktivitas"])
    y = df_encoded["produktivitas"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    train_df = X_train.copy()
    train_df["produktivitas"] = y_train

    test_df = X_test.copy()
    test_df["produktivitas"] = y_test

    print(f"\nPembagian Data (Stratified 80:20):")
    print(f"  Data Latih (Train) : {len(train_df)} baris -> {y_train.value_counts().to_dict()}")
    print(f"  Data Uji (Test)    : {len(test_df)} baris  -> {y_test.value_counts().to_dict()}")

    # 5. Simpan Hasil Preprocessing
    df_encoded.to_csv(DATA_DIR / "dataset_encoded.csv", index=False)
    train_df.to_csv(DATA_DIR / "train_data.csv", index=False)
    test_df.to_csv(DATA_DIR / "test_data.csv", index=False)
    print("\nFile berhasil disimpan ke folder Data/: dataset_encoded.csv, train_data.csv, test_data.csv")

if __name__ == "__main__":
    main()