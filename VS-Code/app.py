from pathlib import Path
import pandas as pd
import streamlit as st
import joblib
from expert_system import run_forward_chaining, load_rules

st.set_page_config(
    page_title="Sistem Cerdas Produktivitas Belajar UHO",
    page_icon="🎓",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "Output" / "model_produktivitas.pkl"
CM_PATH = BASE_DIR / "Output" / "5_confusion_matrix_model.png"


@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH)


st.title("🎓 Klasifikasi Produktivitas & Rekomendasi Strategi Belajar Mahasiswa UHO")
st.caption(
    "Integrasi Machine Learning (Decision Tree & Categorical Naive Bayes) + "
    "Sistem Pakar (Forward Chaining & Certainty Factor)"
)

if not MODEL_PATH.exists():
    st.error("File model belum ditemukan. Jalankan `python VS-Code/produktifitas.py` terlebih dahulu.")
    st.stop()

artifacts = load_artifacts()
models = artifacts["models"]
encoders = artifacts["encoders"]
cv_summary = artifacts["cv_summary"]

tab_demo, tab_eval = st.tabs(["🧪 Simulasi & Rekomendasi", "📊 Evaluasi Model & Basis Aturan"])

with tab_demo:
    col_in, col_out = st.columns([1, 1.2], gap="large")

    with col_in:
        st.subheader("1. Input Kondisi & Kebiasaan Belajar")
        selected_model_name = st.selectbox(
            "Pilih Model Klasifikasi ML Utama",
            ["Categorical Naive Bayes", "Decision Tree"],
        )

        jam_belajar = st.selectbox(
            "Jam belajar mandiri per hari di luar kuliah",
            list(encoders["jam_belajar"].keys()),
            index=1,
        )
        absensi = st.selectbox(
            "Rata-rata ketidakhadiran dalam satu mata kuliah",
            list(encoders["absensi"].keys()),
            index=1,
        )
        ipk_label = st.selectbox(
            "IPK / Nilai semester terakhir",
            ["Mahasiswa Baru (0)", "< 2,50", "2,50 - 3,00", "3,01-3,50", ">3,50"],
            index=3,
        )
        ipk_key = "0" if ipk_label == "Mahasiswa Baru (0)" else ipk_label

        durasi_hp = st.selectbox(
            "Durasi penggunaan HP/gadget untuk hiburan per hari",
            list(encoders["durasi_hp"].keys()),
            index=2,
        )
        gaya_belajar = st.selectbox(
            "Cara belajar yang paling nyaman",
            list(encoders["gaya_belajar"].keys()),
            index=1,
        )

        jadwal_jelas = st.slider("Saya punya jadwal belajar yang jelas (1 = STS, 5 = SS)", 1, 5, 3)
        jarang_menunda = st.slider("Saya jarang menunda-nunda belajar (1 = STS, 5 = SS)", 1, 5, 3)
        lelah_fisik = st.slider("Saya sering merasa lelah secara fisik saat belajar (1 = STS, 5 = SS)", 1, 5, 3)
        sulit_konsentrasi = st.slider("Saya sulit berkonsentrasi karena kurang tidur/kelelahan (1 = STS, 5 = SS)", 1, 5, 3)

        submit = st.button("🔍 Analisis Produktivitas & Rekomendasi", type="primary", use_container_width=True)

    with col_out:
        st.subheader("2. Hasil Analisis Sistem Hibrida")
        if submit:
            X_input = pd.DataFrame([{
                "jam_belajar": encoders["jam_belajar"][jam_belajar],
                "absensi": encoders["absensi"][absensi],
                "ipk": encoders["ipk"][ipk_key],
                "durasi_hp": encoders["durasi_hp"][durasi_hp],
                "gaya_belajar": encoders["gaya_belajar"][gaya_belajar],
                "jadwal_jelas": jadwal_jelas - 1,
                "jarang_menunda": jarang_menunda - 1,
                "lelah_fisik": lelah_fisik - 1,
                "sulit_konsentrasi": sulit_konsentrasi - 1,
            }])

            dt_pred = models["Decision Tree"].predict(X_input)[0]
            cnb_pred = models["Categorical Naive Bayes"].predict(X_input)[0]

            active_model = models[selected_model_name]
            pred_class = active_model.predict(X_input)[0]
            proba = active_model.predict_proba(X_input)[0]
            class_idx = list(active_model.classes_).index(pred_class)
            ml_conf = float(proba[class_idx])

            m1, m2, m3 = st.columns(3)
            m1.metric(f"Prediksi ({selected_model_name})", pred_class, f"Keyakinan {ml_conf*100:.1f}%")
            m2.metric("Categorical Naive Bayes", cnb_pred)
            m3.metric("Decision Tree", dt_pred)

            user_facts = {
                "durasi_hp_idx": encoders["durasi_hp"][durasi_hp],
                "absensi_idx": encoders["absensi"][absensi],
                "gaya_belajar": gaya_belajar,
                "jadwal_jelas": jadwal_jelas,
                "jarang_menunda": jarang_menunda,
                "lelah_fisik": lelah_fisik,
                "sulit_konsentrasi": sulit_konsentrasi,
            }
            es_result = run_forward_chaining(user_facts, pred_class, ml_conf)

            st.markdown("#### 🎯 Rekomendasi Strategi Belajar (Certainty Factor)")
            for idx, (strategi, cf_val) in enumerate(es_result["recommendations"], start=1):
                st.success(f"**Prioritas {idx} (CF: {cf_val*100:.1f}%):** {strategi}")

            with st.expander("🔎 Lihat Jejak Inferensi Forward Chaining (Aturan yang Aktif)"):
                st.write(
                    "**Fakta Akar Masalah Ditemukan (Tahap 1):**",
                    es_result["masalah_terdeteksi"] or ["Tidak ada kendala dominan"],
                )
                st.dataframe(pd.DataFrame(es_result["fired_rules"]), use_container_width=True)
        else:
            st.info("Atur parameter di sebelah kiri lalu klik tombol **Analisis Produktivitas & Rekomendasi**.")

with tab_eval:
    st.subheader("Perbandingan Performa Model (5-Fold Stratified Cross-Validation)")
    st.dataframe(pd.DataFrame(cv_summary), use_container_width=True)

    if CM_PATH.exists():
        st.image(str(CM_PATH), caption="Confusion Matrix pada 20% Data Uji (26 Sampel)")

    st.subheader("Basis Aturan IF-THEN Aktif (VS-Code/rules.json)")
    st.dataframe(pd.DataFrame(load_rules())[["id", "stage", "description", "cf_pakar"]], use_container_width=True)