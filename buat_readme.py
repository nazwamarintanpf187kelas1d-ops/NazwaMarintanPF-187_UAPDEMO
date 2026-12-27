import json
from pathlib import Path

LINK_DEMO = "ISI-LINK-STREAMLIT-DI-SINI"
m = json.loads(Path("artifacts/model_metrics.json").read_text(encoding="utf-8"))
a, b = list(m)
tabel = f"| Metrik | {a} | {b} |\n|---|---|---|\n"
analisis = ""
for k in m[a]:
    tabel += f"| {k} | {m[a][k]:.4f} | {m[b][k]:.4f} |\n"
    unggul = a if m[a][k] >= m[b][k] else b
    analisis += f"- {k}: **{unggul}** lebih tinggi (selisih {abs(m[a][k]-m[b][k]):.4f}).\n"

Path("README.md").write_text(f"""# Prediksi Penyelesaian Pemesanan Tiket Pesawat British Airways Menggunakan Feedforward Neural Network dan Random Forest dengan Penjelasan SHAP

## Deskripsi proyek
Banyak calon penumpang memulai pemesanan tetapi tidak menyelesaikannya. Proyek ini memprediksi apakah pemesanan akan selesai (`booking_complete`) agar faktor yang memengaruhinya dapat dipahami.

Dataset: [British Airways Customer Booking (Kaggle)](https://www.kaggle.com/datasets/patelparth3399/british-airways-customer-booking)

## Instalasi dan menjalankan
    python -m venv venv
    venv\\Scripts\\activate
    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Model
- Preprocessing: imputasi, standardisasi fitur numerik, one-hot encoding fitur kategorikal, pembagian data 80:20 secara stratified.
- Random Forest: 250 pohon, kedalaman maksimum 18, class weight balanced_subsample.
- Feedforward Neural Network: lapisan 128, 64, 32 (ReLU), dropout 0,3 dan 0,2, keluaran sigmoid, optimizer Adam, class weight, early stopping.

## Hasil dan analisis
{tabel}
{analisis}
Karena data target tidak seimbang, F1-score, recall, dan PR-AUC lebih informatif daripada accuracy. SHAP dipakai untuk menjelaskan pengaruh tiap fitur pada Random Forest.

## Live demo
{LINK_DEMO}
""", encoding="utf-8")
print("README.md dibuat")
