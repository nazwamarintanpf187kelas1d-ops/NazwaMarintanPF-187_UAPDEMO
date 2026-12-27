import base64
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd, shap, streamlit as st, tensorflow as tf

st.set_page_config(page_title="Prediksi Pemesanan British Airways", page_icon="✈️", layout="wide")
A = Path(__file__).parent / "artifacts"

PESAWAT = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 190">
<rect width="900" height="190" rx="16" fill="#cfe7f9"/>
<g fill="#fff"><ellipse cx="140" cy="140" rx="80" ry="20"/><ellipse cx="760" cy="50" rx="70" ry="18"/></g>
<g transform="translate(190 10)">
<path d="M95 82 L60 25 L95 25 L160 75Z" fill="#b4152b"/>
<path d="M85 90Q90 70 150 70H390Q450 75 465 95Q450 112 390 112H170Q110 108 85 90Z" fill="#fff" stroke="#0b2a55" stroke-width="3"/>
<path d="M230 98L170 160H215L325 98Z M405 78H425L443 87H405Z" fill="#0b2a55"/>
<path d="M165 86H385" stroke="#0b2a55" stroke-width="7" stroke-linecap="round" stroke-dasharray="1 17"/>
</g></svg>"""

LABEL = {"num_passengers": "Jumlah penumpang", "sales_channel": "Kanal penjualan",
    "trip_type": "Jenis perjalanan", "purchase_lead": "Jarak pesan ke terbang (hari)",
    "length_of_stay": "Lama menginap (hari)", "flight_hour": "Jam keberangkatan (0–23)",
    "flight_day": "Hari keberangkatan", "route": "Rute", "booking_origin": "Negara pemesan",
    "wants_extra_baggage": "Bagasi tambahan", "wants_preferred_seat": "Pilih kursi",
    "wants_in_flight_meals": "Makanan di pesawat", "flight_duration": "Durasi terbang (jam)"}

@st.cache_resource
def muat():
    prep = joblib.load(A / "preprocessor.joblib")
    rf = joblib.load(A / "random_forest.joblib")
    fnn = tf.keras.models.load_model(A / "feedforward_nn.keras")
    meta = json.loads((A / "input_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((A / "model_metrics.json").read_text(encoding="utf-8"))
    return prep, rf, fnn, meta, metrics, shap.TreeExplainer(rf)

prep, rf, fnn, meta, metrics, explainer = muat()

st.markdown("""<style>
.stApp {background: linear-gradient(180deg, #dcefff 0%, #f6f9fd 420px);}
.hero {background: linear-gradient(135deg, #071c3d, #14589c); border-radius: 22px; padding: 26px;
       text-align: center; border-bottom: 7px solid #c8102e; box-shadow: 0 12px 28px #0b2a5540;}
.hero img {width: 100%; max-width: 760px; border-radius: 16px;}
.hero h1 {color: #fff; font-size: clamp(1.4rem, 3vw, 2.1rem); line-height: 1.35;}
[data-testid="stForm"], [data-testid="stMetric"] {background: #fff; border: 1px solid #c9dcef;
       border-radius: 16px; padding: 18px; box-shadow: 0 6px 18px #0b2a5517;}
[data-testid="stMetric"] {border-top: 6px solid #14589c;}
.stTabs [data-baseweb="tab-list"] {gap: 10px;}
.stTabs [data-baseweb="tab"] {background: #fff; border-radius: 10px; padding: 8px 22px; border: 1px solid #c9dcef;}
.stTabs [aria-selected="true"] {background: #0b2a55; color: #fff;}
.stTabs [aria-selected="true"] p {color: #fff;}
h2, h3 {color: #0b2a55;}
</style>""", unsafe_allow_html=True)

gambar = base64.b64encode(PESAWAT.encode()).decode()
st.markdown(f"""<div class="hero"><img alt="Gambar pesawat" src="data:image/svg+xml;base64,{gambar}">
<h1>Prediksi Penyelesaian Pemesanan Tiket Pesawat British Airways Menggunakan Feedforward Neural Network dan Random Forest dengan Penjelasan SHAP</h1></div>""",
            unsafe_allow_html=True)
st.write("")
tab0, tab1, tab2 = st.tabs(["Overview", "Prediksi", "Perbandingan model"])

with tab0:
    st.subheader("Tentang dashboard ini")
    st.write("Dashboard ini memperkirakan apakah pemesanan tiket British Airways "
             "akan diselesaikan atau tidak, berdasarkan data perjalanan dan pilihan pelanggan.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Data mentah", "50.000")
    c2.metric("Fitur input", len(meta["numeric"]) + len(meta["categorical"]))
    c3.metric("Model", "2")
    st.markdown("""
**Menu yang tersedia**
- **Prediksi:** isi data pemesanan untuk melihat peluang selesai dari kedua model, beserta penjelasan SHAP untuk Random Forest.
- **Perbandingan model:** lihat accuracy, precision, recall, F1-score, ROC-AUC, dan PR-AUC pada data uji.

**Model yang digunakan**
- **Random Forest:** gabungan banyak pohon keputusan.
- **Feedforward Neural Network:** jaringan saraf dengan tiga lapisan tersembunyi.

**Sumber data:** [British Airways Customer Booking (Kaggle)](https://www.kaggle.com/datasets/patelparth3399/british-airways-customer-booking)
""")
    st.info("Hasil prediksi adalah estimasi model, bukan jaminan pemesanan akan selesai.")

with tab1:
    with st.form("input"):
        cols = st.columns(3)
        row = {}
        for i, k in enumerate(list(meta["numeric"]) + list(meta["categorical"])):
            with cols[i % 3]:
                nama = LABEL.get(k, k)
                if k in meta["categorical"]:
                    row[k] = st.selectbox(nama, meta["categorical"][k],
                        format_func=lambda v: f"{v[:3]} → {v[3:]}" if k == "route" else v)
                elif k.startswith("wants_"):
                    row[k] = st.selectbox(nama, [0, 1], format_func=lambda v: "Ya" if v else "Tidak")
                else:
                    s = meta["numeric"][k]
                    tipe = float if k == "flight_duration" else int
                    row[k] = st.number_input(nama, tipe(s["min"]), tipe(s["max"]), tipe(s["median"]))
        kirim = st.form_submit_button("Prediksi pemesanan", type="primary", use_container_width=True)

    if kirim:
        x = prep.transform(pd.DataFrame([row])[list(prep.feature_names_in_)])
        x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
        hasil = [("Random Forest", float(rf.predict_proba(x)[0, 1])),
                 ("Feedforward Neural Network", float(fnn.predict(x, verbose=0)[0, 0]))]
        for col, (nama, p) in zip(st.columns(2), hasil):
            with col:
                st.metric(f"{nama}: peluang selesai", f"{p:.1%}")
                st.progress(p)
                (st.success if p >= 0.5 else st.error)("Selesai" if p >= 0.5 else "Tidak selesai")
        st.caption("Ambang klasifikasi 50%. Angka ini estimasi model, bukan jaminan.")

        st.subheader("Penjelasan SHAP (Random Forest)")
        v = explainer.shap_values(x)
        if isinstance(v, list):
            v = v[1][0]
        else:
            v = np.asarray(v)
            v = v[0, :, 1] if v.ndim == 3 else v[0]
        total = {}
        for fitur, nilai in zip(prep.get_feature_names_out(), v):
            jenis, asal = fitur.split("__", 1)
            if jenis == "cat":
                asal = next(c for c in meta["categorical"] if asal.startswith(c + "_"))
            asal = LABEL.get(asal, asal)
            total[asal] = total.get(asal, 0) + float(nilai)
        d = pd.DataFrame({"Fitur": total.keys(), "SHAP": total.values()})
        d["Pengaruh"] = np.where(d.SHAP >= 0, "Menaikkan", "Menurunkan")
        d["Warna"] = np.where(d.SHAP >= 0, "#1463b0", "#b4152b")
        st.bar_chart(d, x="Fitur", y="SHAP", color="Warna", horizontal=True)
        st.caption("Biru menaikkan peluang selesai, merah menurunkannya.")

with tab2:
    df = pd.DataFrame(metrics).T
    st.dataframe(df.style.format("{:.4f}"), use_container_width=True)
    st.bar_chart(df.T, stack=False)
    st.write(f"F1-score tertinggi: **{df['F1-score'].idxmax()}**. "
             f"PR-AUC tertinggi: **{df['PR-AUC'].idxmax()}**.")