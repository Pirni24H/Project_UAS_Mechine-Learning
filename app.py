import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Prediksi Status Pekerjaan",
    page_icon="💼",
    layout="centered"
)

# ===================== CSS =====================
st.markdown("""
<style>

html, body, [class*="css"]{
    color:#3d2436 !important;
}

.stApp{
    background: linear-gradient(135deg,#ffe4ec,#fff0f5);
}

.main-title{
    text-align:center;
    color:#d63384 !important;
    font-size:42px;
    font-weight:bold;
    margin-bottom:5px;
}

.subtitle{
    text-align:center;
    color:#ff69b4 !important;
    font-size:18px;
    margin-bottom:30px;
}

.footer{
    text-align:center;
    color:#d63384 !important;
    margin-top:30px;
    font-weight:bold;
}

h2, h3, h4, p, label, span{
    color:#3d2436 !important;
}

[data-testid="stCaptionContainer"]{
    color:#9c6b7c !important;
}

[data-testid="stWidgetLabel"] p{
    color:#3d2436 !important;
    font-weight:600;
    font-size:15px;
}

[data-baseweb="select"] > div,
.stTextInput > div > div > input{
    background-color:#ffffff !important;
    color:#3d2436 !important;
    border:1.5px solid #ffb6c1 !important;
    border-radius:10px !important;
}

[data-baseweb="popover"] li{
    background-color:#ffffff !important;
    color:#3d2436 !important;
}

.stButton > button{
    width:100%;
    background:linear-gradient(135deg,#ff69b4,#ff1493);
    color:white !important;
    border:none;
    border-radius:12px;
    padding:12px;
    font-size:16px;
    font-weight:bold;
}

.stButton > button:hover{
    background:linear-gradient(135deg,#ff1493,#d63384);
}

[data-testid="stMetric"]{
    background:white;
    padding:15px;
    border-radius:15px;
    box-shadow:0px 4px 10px rgba(0,0,0,0.1);
}

[data-testid="stMetricLabel"], [data-testid="stMetricValue"]{
    color:#3d2436 !important;
}

.result-box{
    background:white;
    border-radius:15px;
    padding:18px 22px;
    box-shadow:0px 4px 10px rgba(0,0,0,0.08);
    margin-top:10px;
    margin-bottom:10px;
    text-align:center;
}

.result-title{
    font-size:14px;
    color:#888 !important;
    margin-bottom:6px;
    font-weight:600;
}

.result-value{
    font-size:26px;
    font-weight:bold;
    color:#d63384 !important;
}

.detail-item{
    background:#fff5f8;
    border-radius:10px;
    padding:10px 15px;
    margin-bottom:8px;
    font-size:15px;
    color:#3d2436 !important;
}

.detail-label{
    color:#ff69b4 !important;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# ===================== Konfigurasi Kolom =====================
BASE_DIR = Path(__file__).parent

NAME_COL = 'What is your name?'
JOB_COL = 'If yes, then what is/was your first Job title in your current field of work? If not applicable, write NA.               '
TARGET_COL = 'Are you working?'

FEATURE_COLS = [
    'What is your gender?',
    'What was your course in UG?',
    'What is your UG specialization? Major Subject (Eg; Mathematics)',
    'What are your interests?',
    'What are your skills ? (Select multiple if necessary)',
    'What was the average CGPA or Percentage obtained in under graduation?',
    'Did you do any certification courses additionally?',
    'If yes, please specify your certificate course title.',
    'Have you done masters after undergraduation? If yes, mention your field of masters.(Eg; Masters in Mathematics)',
]

LABEL_RESULT = {0: "Tidak Bekerja", 1: "Bekerja"}


@st.cache_resource
def load_artifacts():
    knn_model = joblib.load(BASE_DIR / "model_knn.pkl")
    jst_model = joblib.load(BASE_DIR / "model_jst.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")

    df = pd.read_csv(BASE_DIR / "career_recommender.csv")
    if NAME_COL in df.columns:
        df = df.drop(columns=[NAME_COL])
    if JOB_COL in df.columns:
        df = df.drop(columns=[JOB_COL])

    # Fit encoder per kolom (identik dengan proses training di notebook)
    encoders = {}
    df_encoded = df.copy()
    for col in df_encoded.columns:
        if df_encoded[col].astype(object).dtype == 'object':
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(object))
            encoders[col] = le

    # Hitung ulang akurasi asli dari model yang sudah dilatih
    X = df_encoded[FEATURE_COLS]
    y = df_encoded[TARGET_COL]
    X_scaled = scaler.transform(X)

    _, X_test, _, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=42
    )

    acc_knn = accuracy_score(y_test, knn_model.predict(X_test))
    acc_jst = accuracy_score(y_test, jst_model.predict(X_test))

    return knn_model, jst_model, scaler, encoders, acc_knn, acc_jst


def build_options(le, empty_label="(Tidak diisi / Belum S2)"):
    options, mapping = [], {}
    for i, c in enumerate(le.classes_):
        if isinstance(c, float) and pd.isna(c):
            label = empty_label
        else:
            label = str(c)
        options.append(label)
        mapping[label] = i
    return options, mapping


def safe_index(options, value, default=0):
    return options.index(value) if value in options else default


# ===================== Header =====================
st.markdown("""
<div style='text-align:center;font-size:45px'>
🌸 ✨ 💼 ✨ 🌸
</div>
""", unsafe_allow_html=True)

st.markdown("<div class='main-title'>Prediksi Status Pekerjaan</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Menggunakan Algoritma KNN dan JST</div>", unsafe_allow_html=True)

knn_model, jst_model, scaler, encoders, acc_knn, acc_jst = load_artifacts()

gender_opts, gender_map = build_options(encoders[FEATURE_COLS[0]])
course_opts, course_map = build_options(encoders[FEATURE_COLS[1]])
spec_opts, spec_map = build_options(encoders[FEATURE_COLS[2]])
interest_opts, interest_map = build_options(encoders[FEATURE_COLS[3]])
skill_opts, skill_map = build_options(encoders[FEATURE_COLS[4]])
cgpa_opts, cgpa_map = build_options(encoders[FEATURE_COLS[5]])
cgpa_opts = sorted(cgpa_opts, key=lambda x: float(x))
cert_opts, cert_map = build_options(encoders[FEATURE_COLS[6]])
title_opts, title_map = build_options(encoders[FEATURE_COLS[7]])
masters_opts, masters_map = build_options(encoders[FEATURE_COLS[8]])

# ===================== Form Input =====================
st.subheader("📋 Data Pelamar")
st.caption("Ketik di kolom dropdown untuk mencari lebih cepat. Data berasal dari kategori asli yang dipakai saat melatih model, jadi prediksi dijamin valid.")

with st.form("form_prediksi"):

    col_a, col_b = st.columns(2)

    with col_a:
        gender_choice = st.selectbox("Jenis Kelamin", gender_opts)
        course_choice = st.selectbox("Jurusan S1", course_opts)
        spec_choice = st.selectbox("Spesialisasi / Mata Kuliah Utama S1", spec_opts)
        interest_choice = st.selectbox("Minat", interest_opts)
        skill_choice = st.selectbox("Keterampilan", skill_opts)

    with col_b:
        cgpa_choice = st.selectbox("Rata-rata CGPA / Nilai S1", cgpa_opts)
        cert_choice = st.selectbox(
            "Memiliki Sertifikasi Tambahan?", cert_opts,
            index=safe_index(cert_opts, "No")
        )
        title_choice = st.selectbox(
            "Judul Sertifikasi (isi 'No' kalau tidak ada)", title_opts,
            index=safe_index(title_opts, "No")
        )
        masters_choice = st.selectbox(
            "Pendidikan S2 (kalau ada)", masters_opts,
            index=safe_index(masters_opts, "(Tidak diisi / Belum S2)")
        )

    submitted = st.form_submit_button("🔍 Prediksi")

# ===================== Hasil Prediksi =====================
if submitted:

    encoded_row = [
        gender_map[gender_choice],
        course_map[course_choice],
        spec_map[spec_choice],
        interest_map[interest_choice],
        skill_map[skill_choice],
        cgpa_map[cgpa_choice],
        cert_map[cert_choice],
        title_map[title_choice],
        masters_map[masters_choice],
    ]

    X_input = pd.DataFrame([encoded_row], columns=FEATURE_COLS)
    X_input_scaled = scaler.transform(X_input)

    pred_knn = knn_model.predict(X_input_scaled)[0]
    pred_jst = jst_model.predict(X_input_scaled)[0]

    proba_knn = knn_model.predict_proba(X_input_scaled)[0]
    proba_jst = jst_model.predict_proba(X_input_scaled)[0]

    hasil_knn = LABEL_RESULT[pred_knn]
    hasil_jst = LABEL_RESULT[pred_jst]

    conf_knn = proba_knn[pred_knn] * 100
    conf_jst = proba_jst[pred_jst] * 100

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        <div class='result-box'>
            <div class='result-title'>🔵 Hasil Prediksi - KNN</div>
            <div class='result-value'>{hasil_knn}</div>
            <div style='color:#888;font-size:13px;margin-top:5px;'>Keyakinan model: {conf_knn:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class='result-box'>
            <div class='result-title'>🟣 Hasil Prediksi - JST</div>
            <div class='result-value'>{hasil_jst}</div>
            <div style='color:#888;font-size:13px;margin-top:5px;'>Keyakinan model: {conf_jst:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    if hasil_knn == hasil_jst:
        st.success(f"✅ Kedua model sepakat: **{hasil_knn}**")
    else:
        st.warning(f"⚠️ Model berbeda pendapat — KNN: **{hasil_knn}**, JST: **{hasil_jst}**")

    st.markdown("#### 📝 Ringkasan Data yang Dimasukkan")
    st.markdown(f"""
    <div class='detail-item'><span class='detail-label'>Jenis Kelamin:</span> {gender_choice}</div>
    <div class='detail-item'><span class='detail-label'>Jurusan S1:</span> {course_choice}</div>
    <div class='detail-item'><span class='detail-label'>Spesialisasi:</span> {spec_choice}</div>
    <div class='detail-item'><span class='detail-label'>Minat:</span> {interest_choice}</div>
    <div class='detail-item'><span class='detail-label'>Keterampilan:</span> {skill_choice}</div>
    <div class='detail-item'><span class='detail-label'>CGPA/Nilai:</span> {cgpa_choice}</div>
    <div class='detail-item'><span class='detail-label'>Sertifikasi:</span> {cert_choice}</div>
    <div class='detail-item'><span class='detail-label'>Judul Sertifikasi:</span> {title_choice}</div>
    <div class='detail-item'><span class='detail-label'>S2:</span> {masters_choice}</div>
    """, unsafe_allow_html=True)

# ===================== Hasil Penelitian =====================
st.markdown("---")
st.subheader("📊 Hasil Penelitian")
st.caption("Akurasi dihitung otomatis dari model yang sama persis dengan yang dipakai untuk prediksi di atas.")

col1, col2 = st.columns(2)
with col1:
    st.metric(label="Akurasi KNN", value=f"{acc_knn*100:.2f}%")
with col2:
    st.metric(label="Akurasi JST", value=f"{acc_jst*100:.2f}%")

best_model = "KNN" if acc_knn >= acc_jst else "JST"
st.success(f"🏆 Model Terbaik : {best_model}")

# ===================== Footer =====================
st.markdown("---")
st.markdown("<div class='footer'>🌸 Kelompok 4 - Machine Learning 🌸</div>", unsafe_allow_html=True)