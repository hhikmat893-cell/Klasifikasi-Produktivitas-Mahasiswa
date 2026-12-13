from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Path dinamis mengarah ke folder induk UAS-AI
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Data" / "DataAwalModelML.csv"
ENCODED_PATH = BASE_DIR / "Data" / "dataset_encoded.csv"
OUTPUT_DIR = BASE_DIR / "Output"
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)


def main():
    # Muat data asli (label teks) dan data hasil encoding (numerik)
    df = pd.read_csv(DATA_PATH)
    df.columns = [
        "id", "jam_belajar", "absensi", "ipk", "durasi_hp",
        "gaya_belajar", "jadwal_jelas", "jarang_menunda",
        "lelah_fisik", "sulit_konsentrasi", "produktivitas",
    ]

    order_target = ["Rendah", "Sedang", "Tinggi"]
    palette_target = ["#E74C3C", "#F39C12", "#2ECC71"]

    # 1. Grafik Distribusi Kelas Target (Produktivitas Belajar)
    plt.figure(figsize=(7, 4.5))
    ax1 = sns.countplot(
        data=df, x="produktivitas", order=order_target,
        hue="produktivitas", palette=palette_target, legend=False
    )
    for container in ax1.containers:
        ax1.bar_label(container, padding=3, fontweight="bold")
    plt.title("Distribusi Tingkat Produktivitas Belajar Mahasiswa UHO (n = 130)", fontweight="bold")
    plt.xlabel("Kategori Produktivitas")
    plt.ylabel("Jumlah Mahasiswa")
    plt.ylim(0, df["produktivitas"].value_counts().max() + 8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "1_distribusi_produktivitas.png", dpi=300)
    plt.close()

    # 2. Grafik Hubungan Jam Belajar Mandiri vs Produktivitas
    plt.figure(figsize=(8, 4.8))
    order_jam = ["< 1 Jam", "1-2 Jam", "3 - 4 Jam", "> 4 Jam"]
    ax2 = sns.countplot(
        data=df, x="jam_belajar", order=order_jam,
        hue="produktivitas", hue_order=order_target, palette=palette_target
    )
    for container in ax2.containers:
        ax2.bar_label(container, padding=2, fontsize=9)
    plt.title("Hubungan Durasi Belajar Mandiri terhadap Produktivitas", fontweight="bold")
    plt.xlabel("Jam Belajar Mandiri per Hari")
    plt.ylabel("Jumlah Mahasiswa")
    plt.legend(title="Produktivitas")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "2_jam_belajar_vs_produktivitas.png", dpi=300)
    plt.close()

    # 3. Grafik Dampak Durasi Penggunaan HP/Hiburan terhadap Produktivitas
    plt.figure(figsize=(8, 4.8))
    order_hp = ["< 2 Jam", "2-4 Jam", "5-7 Jam", "> 7 Jam"]
    ax3 = sns.countplot(
        data=df, x="durasi_hp", order=order_hp,
        hue="produktivitas", hue_order=order_target, palette=palette_target
    )
    for container in ax3.containers:
        ax3.bar_label(container, padding=2, fontsize=9)
    plt.title("Pengaruh Durasi Penggunaan HP/Hiburan terhadap Produktivitas", fontweight="bold")
    plt.xlabel("Durasi Penggunaan HP per Hari")
    plt.ylabel("Jumlah Mahasiswa")
    plt.legend(title="Produktivitas")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "3_durasi_hp_vs_produktivitas.png", dpi=300)
    plt.close()

    # 4. Heatmap Korelasi Antar-Fitur Numerik
    df_encoded = pd.read_csv(ENCODED_PATH)
    df_encoded["target_num"] = df_encoded["produktivitas"].map({"Rendah": 0, "Sedang": 1, "Tinggi": 2})
    corr = df_encoded.drop(columns=["produktivitas"]).corr()

    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, linewidths=0.5)
    plt.title("Matriks Korelasi Fitur Kebiasaan Belajar & Produktivitas", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "4_korelasi_fitur.png", dpi=300)
    plt.close()

    print("Berhasil! 4 grafik disimpan di folder Output/:")
    for img in sorted(OUTPUT_DIR.glob("*.png")):
        print(" -", img.name)


if __name__ == "__main__":
    main()