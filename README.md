# Klasifikasi Produktivitas Belajar Mahasiswa UHO & Rekomendasi Strategi Belajar Berbasis Certainty Factor

Repositori ini berisi implementasi **Tugas Final Mata Kuliah Kecerdasan Buatan** untuk memetakan tingkat produktivitas belajar mahasiswa Universitas Halu Oleo (UHO) secara objektif menggunakan pendekatan **Machine Learning** (*Decision Tree* dan *Categorical Naïve Bayes*) serta memberikan rekomendasi strategi belajar yang personal.

---

## Informasi Akademik

- **Nama:** Hikmat Hidayat
- **NIM:** E1E125042
- **Program Studi:** Teknik Informatika, Universitas Halu Oleo (UHO)
- **Mata Kuliah:** Kecerdasan Buatan (Tugas Final)

---

## Latar Belakang & Tujuan

Produktivitas belajar mahasiswa dipengaruhi oleh berbagai faktor kebiasaan harian seperti manajemen waktu, durasi tidur, tingkat fokus, dan konsistensi belajar. Evaluasi konvensional sering kali bersifat subjektif dan belum memberikan arahan perbaikan yang terukur.

Tujuan dari proyek ini adalah:
1. **Mengklasifikasikan** tingkat produktivitas belajar mahasiswa UHO ke dalam tiga kelas (**Tinggi**, **Sedang**, dan **Rendah**) secara objektif.
2. **Membandingkan performa** algoritma *Decision Tree* (model utama berbasis aturan) dan *Categorical Naïve Bayes* (model pembanding berbasis probabilitas).
3. **Menyediakan rekomendasi strategi belajar** yang dipersonalisasi beserta tingkat keyakinannya.

---

## Komponen Utama Sistem

### 1. Dataset & Preprocessing
- **Sumber Data:** Survei primer kebiasaan belajar mahasiswa Universitas Halu Oleo sebanyak **130 sampel data** yang telah dianonimisasi (`ID001` – `ID130`).
- **Fitur Input:** Kebiasaan belajar harian, manajemen waktu, durasi dan kualitas tidur, tingkat fokus, serta pola pengerjaan tugas.
- **Label Target:** Kategori produktivitas belajar (`Tinggi`, `Sedang`, `Rendah`).
- **Tahapan Preprocessing:**
  - *Data Cleaning & Anonymization*: Penghapusan identitas pribadi, duplikasi, dan pemeriksaan *missing values*.
  - *Feature Encoding*: Transformasi jawaban kuesioner kategorikal menjadi skala numerik/ordinal yang siap diproses model.
  - *Data Splitting*: Pembagian dataset menjadi data latih (*training set*) dan data uji (*testing set*) untuk evaluasi model.

### 2. Modul Klasifikasi Machine Learning
- **Decision Tree (Model Utama):** Membangun pohon keputusan menggunakan perhitungan *Entropy* dan *Information Gain* untuk mengekstraksi aturan klasifikasi (*if-then rules*) yang mudah diinterpretasikan.
- **Categorical Naïve Bayes (Model Pembanding):** Menghitung probabilitas posterior tiap kelas produktivitas berdasarkan Teorema Bayes dengan asumsi independensi antarfitur kategorikal.
- **Evaluasi Model:** Menggunakan metrik *Accuracy*, *Precision*, *Recall*, *F1-Score*, serta visualisasi *Confusion Matrix* dan struktur pohon keputusan.

### 3. Teknologi & Pustaka (*Tech Stack*)
- **Bahasa Pemrograman:** Python 3.x
- **Manipulasi & Analisis Data:** `pandas`, `numpy`
- **Pemodelan Machine Learning:** `scikit-learn` (`DecisionTreeClassifier`, `CategoricalNB`)
- **Visualisasi:** `matplotlib`, `seaborn`

---

## Keterbatasan Sistem & Penelitian

1. **Ukuran dan Cakupan Sampel Terbatas:** Dataset terdiri dari 130 responden yang berasal dari lingkungan mahasiswa Universitas Halu Oleo, sehingga generalisasi model ke populasi mahasiswa dari institusi yang lebih luas masih memerlukan pengujian lebih lanjut.
2. **Potensi Bias *Self-Reported Data*:** Data diperoleh melalui pengisian kuesioner mandiri oleh responden, sehingga terdapat kemungkinan bias persepsi subjektif dalam menilai kebiasaan dan tingkat produktivitas diri sendiri.
3. **Penentuan Bobot Pakar Heuristik:** Nilai bobot keyakinan pada basis aturan rekomendasi disusun berdasarkan studi literatur dan pendekatan heuristik, sehingga belum melalui proses validasi klinis langsung bersama psikolog pendidikan atau konselor akademik.
4. **Distribusi Kelas Dataset:** Proporsi jumlah responden pada masing-masing kelas (`Tinggi`, `Sedang`, `Rendah`) mengikuti distribusi alami hasil survei sehingga ketidakseimbangan kelas (*class imbalance*) dapat memengaruhi sensitivitas model pada kelas minoritas.

## Dataset & Privasi Data
- **Sumber Data:** Data primer hasil survei kuesioner terhadap 130 mahasiswa aktif Universitas Halu Oleo (Desember 2026).
- **Anonimisasi:** Seluruh identitas pribadi (nama, fakultas/prodi, angkatan) telah dihapus dan digantikan dengan kode pseudonim (ID0001–ID0130) sesuai ketentuan **UU Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi**.


---


## Pernyataan Penggunaan AI (*AI Usage Disclosure*)

Sebagai bentuk transparansi dan integritas akademik, berikut adalah rincian pemanfaatan kecerdasan buatan selama pengerjaan proyek ini:

- **Perancangan Struktur Kode & Debugging (Claude):** Digunakan sebagai asisten untuk merancang struktur alur skrip Python, mengoptimalkan kode preprocessing serta pemodelan *scikit-learn*, dan membantu proses *debugging* saat terjadi eror.
- **Penyusunan Dokumentasi & Presentasi (Google Gemini):** Digunakan untuk merapikan struktur dokumentasi `README.md` serta membantu menyusun kerangka dan visual materi presentasi tugas akhir.
- **Kontribusi & Tanggung Jawab Penulis:** Seluruh tahapan inti penelitian—meliputi perancangan instrumen kuesioner, pengumpulan dan anonimisasi 130 data responden mahasiswa UHO, perumusan aturan rekomendasi, pelaksanaan eksperimen komparasi model, interpretasi hasil evaluasi, serta pengujian dan verifikasi akhir seluruh kode—dilakukan dan dipertanggungjawabkan sepenuhnya oleh penulis.



