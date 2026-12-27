# ✈️ Prediksi Penyelesaian Pemesanan Tiket Pesawat British Airways

**Menggunakan Feedforward Neural Network dan Random Forest dengan Penjelasan SHAP**

Final Exam Praktikum Machine Learning, Laboratorium Informatika, Universitas Muhammadiyah Malang (2026).

| | |
|---|---|
| **Nama** | Nazwa Marintan Putri Faradila |
| **NIM** | 202310370311187 |
| **Tipe data** | Tabular (numerik dan kategorikal) |
| **Tema** | Travel |
| **Live demo** | https://nazwamarintanuapdemo2026.streamlit.app/ |

## 1. Deskripsi proyek

Banyak calon penumpang memulai pemesanan tiket tetapi tidak menyelesaikannya. Proyek ini memprediksi apakah pemesanan akan selesai (`booking_complete = 1`) atau tidak (`0`), agar maskapai dapat mengenali pemesanan yang berpeluang selesai dan memahami faktor yang memengaruhi prediksi.

**Tujuan:**
1. Membangun model klasifikasi biner untuk penyelesaian pemesanan.
2. Membandingkan Random Forest dan Feedforward Neural Network (FNN).
3. Menjelaskan prediksi Random Forest dengan SHAP.
4. Men-deploy model sebagai aplikasi web interaktif.

**Fitur aplikasi:** halaman Overview, form input, peluang dan label dari kedua model, grafik SHAP per prediksi, serta perbandingan metrik.

## 2. Instalasi

Prasyarat: Git dan Python 3.13.

```bash
git clone https://github.com/nazwamarintanpf187kelas1d-ops/NazwaMarintanPF-187_UAPDEMO.git
cd NazwaMarintanPF-187_UAPDEMO
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Buka `http://localhost:8501`. Model terlatih sudah ada di folder `artifacts/`.

## 3. Deskripsi model

### Dataset
- 50.000 baris dan 14 kolom (13 fitur, 1 target).
- Ditemukan 719 baris duplikat, sehingga tersisa **49.281 baris** untuk pemodelan.
- Kelas tidak seimbang: hanya **15,0%** pemesanan yang selesai.

### Preprocessing
- Fitur numerik: imputasi median dan `StandardScaler`.
- Fitur kategorikal: imputasi modus dan one-hot encoding (`min_frequency=10`).
- Pembagian data latih/uji 80:20 secara stratified (`random_state=42`). Data uji berjumlah 9.857 baris.
- Preprocessor hanya di-*fit* pada data latih untuk mencegah *data leakage*.

### Random Forest
`n_estimators=250`, `max_depth=18`, `min_samples_split=5`, `min_samples_leaf=2`, `max_features="sqrt"`, `class_weight="balanced_subsample"`.

### Feedforward Neural Network
| Komponen | Konfigurasi |
|---|---|
| Arsitektur | 128 → 64 → 32 → 1 |
| Aktivasi | ReLU (hidden), sigmoid (output) |
| Dropout | 0,30 dan 0,20 |
| Loss dan optimizer | Binary cross-entropy, Adam (0,001) |
| Pelatihan | Maksimal 40 epoch, batch 256, validasi 20%, class weight |
| Callback | Early stopping (patience 6) |

## 4. Hasil dan analisis

### Perbandingan pada data uji (ambang 0,50)

| Metrik | Random Forest | FNN |
|---|---|---|
| Accuracy | **0,7016** | 0,6979 |
| Precision | **0,2985** | 0,2928 |
| Recall | **0,7334** | 0,7172 |
| F1-score | **0,4243** | 0,4158 |
| ROC-AUC | **0,7733** | 0,7657 |
| PR-AUC | **0,3508** | 0,3481 |

**Model terbaik: Random Forest.** Nilainya lebih tinggi pada keenam metrik, tetapi selisihnya kecil (di bawah 0,02), sehingga kinerja kedua model dapat dikatakan setara.

### Confusion matrix Random Forest

| | Prediksi tidak selesai | Prediksi selesai |
|---|---|---|
| **Aktual tidak selesai** | 5.832 | 2.547 |
| **Aktual selesai** | 394 | 1.084 |

Model menangkap sekitar 73% pemesanan yang benar-benar selesai. Namun hanya sekitar 30% dari prediksi "selesai" yang tepat, jadi masih banyak *false positive*.

### Mengapa accuracy bukan metrik utama
Model yang selalu menebak "tidak selesai" akan mendapat accuracy sekitar 85%, lebih tinggi daripada kedua model, tetapi tidak menemukan satu pun pemesanan yang selesai. Karena itu recall, F1-score, dan PR-AUC lebih diperhatikan. PR-AUC 0,35 juga lebih baik daripada tebakan acak (sekitar 0,15).

### Interpretasi SHAP (Random Forest, 300 sampel data uji)
Urutan fitur paling berpengaruh, setelah kolom one-hot digabungkan:

1. `booking_origin` (negara pemesan), jauh paling dominan, terutama Australia dan Malaysia.
2. `route` (rute).
3. `length_of_stay` (lama menginap).
4. `flight_duration` (durasi terbang).
5. `wants_extra_baggage` (bagasi tambahan).
6. `sales_channel` (kanal penjualan).

SHAP menunjukkan pengaruh fitur terhadap prediksi model, bukan hubungan sebab-akibat.

## 5. Live demo

https://nazwamarintanuapdemo2026.streamlit.app/

Dibangun dengan Streamlit dan di-hosting di Streamlit Community Cloud.

## 6. Struktur repositori

```
.
├── .streamlit/config.toml
├── artifacts/          # dataset, model, preprocessor, metrik
├── streamlit_app.py    # aplikasi web
├── buat_readme.py
├── requirements.txt
└── README.md
```

## 7. Keterbatasan
- Precision masih rendah.
- Dataset tidak memuat harga tiket, musim, atau riwayat pelanggan.
- Belum dilakukan pencarian hyperparameter otomatis maupun optimasi ambang.
- Peluang yang ditampilkan belum dikalibrasi.

## 8. Sumber dataset
[British Airways Customer Booking (Kaggle)](https://www.kaggle.com/datasets/patelparth3399/british-airways-customer-booking)

## Author
**Nazwa Marintan Putri Faradila** (202310370311187), Informatika, Universitas Muhammadiyah Malang.
GitHub: [nazwamarintanpf187kelas1d-ops](https://github.com/nazwamarintanpf187kelas1d-ops)
