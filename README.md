# ✈️ Prediksi Penyelesaian Pemesanan Tiket Pesawat (Booking Completion)

**Menggunakan Feedforward Neural Network dan Random Forest dengan Penjelasan SHAP**

Proyek Final Exam Praktikum Machine Learning, Laboratorium Informatika, Universitas Muhammadiyah Malang (2026).

| | |
|---|---|
| **Nama** | `Nazwa Marintan Putri Faradila` |
| **NIM** | `202310370311187` |
| **Tipe Data** | Tabular Data (Numerical/Categorical) |
| **Tema** | Travel |
| **Live Demo** | http://nazwamarintanuapdemo2026.streamlit.app/ |

---

## 📑 Daftar Isi

1. [Project Description](#1-project-description)
2. [Installation Steps](#2-installation-steps)
3. [Model Description](#3-model-description)
4. [Results and Analysis](#4-results-and-analysis)
5. [Live Demo Link](#5-live-demo-link)
6. [Struktur Repositori](#6-struktur-repositori)
7. [Keterbatasan](#7-keterbatasan)
8. [Sumber Dataset](#8-sumber-dataset)

---

## 1. Project Description

### Latar Belakang
Bagi maskapai penerbangan, banyak calon penumpang yang sudah mencari dan memulai proses pemesanan, tetapi tidak menyelesaikannya. Jika perilaku ini bisa diprediksi, maskapai dapat menyiapkan intervensi yang tepat, misalnya penawaran, pengingat, atau perbaikan alur pemesanan, sehingga tingkat konversi meningkat.

Proyek ini membangun aplikasi web berbasis AI yang memprediksi apakah sebuah sesi pemesanan akan **selesai (`booking_complete = 1`)** atau **tidak selesai (`booking_complete = 0`)** berdasarkan atribut perjalanan dan preferensi pelanggan.

### Tujuan
1. Membangun model klasifikasi biner untuk memprediksi penyelesaian pemesanan tiket pesawat.
2. Membandingkan dua model, yaitu **Feedforward Neural Network (FNN)** dan **Random Forest (RF)**, memakai metrik yang sesuai untuk data tidak seimbang.
3. Menjelaskan prediksi model dengan **SHAP** (Explainable AI).
4. Men-deploy model sebagai aplikasi web interaktif.

### Karakteristik Masalah
- **Jenis tugas:** klasifikasi biner.
- **Tantangan utama:** kelas tidak seimbang. Hanya sekitar **15%** sesi yang berakhir dengan pemesanan selesai, sehingga *accuracy* saja menyesatkan. Metrik utama yang dipakai adalah **F1-score, Precision, Recall, dan PR-AUC** untuk kelas positif.

### Fitur Utama Aplikasi
- Form input interaktif untuk data pemesanan.
- Probabilitas penyelesaian pemesanan beserta label prediksi.
- Pilihan model (FNN atau Random Forest) langsung di web.
- Penjelasan prediksi per input dengan grafik SHAP.
- Slider threshold klasifikasi.
- Tampilan responsif.

---

## 2. Installation Steps

### Prasyarat
- Python 3.10 atau lebih baru
- Git
- (Opsional) PDM atau `venv` untuk mengelola dependensi

### Langkah Instalasi

```bash
# 1. Clone repositori
git clone https://github.com/[USERNAME]/[NAMA-REPO].git
cd [NAMA-REPO]

# 2. Buat dan aktifkan virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependensi
pip install -r requirements.txt
```

### Unduh Dataset
Unduh `customer_booking.csv` dari Kaggle:
<https://www.kaggle.com/datasets/patelparth3399/british-airways-customer-booking>

Letakkan file di folder `data/`:

```
data/customer_booking.csv
```

> Jika muncul `UnicodeDecodeError` saat membaca CSV, gunakan `pd.read_csv(path, encoding="ISO-8859-1")`.

### Melatih Model (opsional, model terlatih sudah disertakan)
Jalankan notebook secara berurutan:

```
notebooks/01_eda.ipynb
notebooks/02_preprocessing.ipynb
notebooks/03_modeling.ipynb
notebooks/04_shap_explainability.ipynb
```

### Menjalankan Aplikasi Web

```bash
python app.py
```

Buka `http://127.0.0.1:5000` di browser.

---

## 3. Model Description

### 3.1 Dataset

| Item | Detail |
|---|---|
| Jumlah baris | 50.000 |
| Jumlah kolom | 14 (13 fitur + 1 target) |
| Target | `booking_complete` (0 = tidak selesai, 1 = selesai) |
| Proporsi kelas positif | ± 15% |

| Kolom | Tipe | Keterangan |
|---|---|---|
| `num_passengers` | Numerik | Jumlah penumpang dalam pemesanan |
| `sales_channel` | Kategorikal | Saluran pemesanan (Internet/Mobile) |
| `trip_type` | Kategorikal | Jenis perjalanan (RoundTrip/OneWay/CircleTrip) |
| `purchase_lead` | Numerik | Selisih hari antara tanggal pesan dan tanggal berangkat |
| `length_of_stay` | Numerik | Lama tinggal di tujuan (hari) |
| `flight_hour` | Numerik | Jam keberangkatan |
| `flight_day` | Kategorikal | Hari keberangkatan |
| `route` | Kategorikal | Rute asal-tujuan |
| `booking_origin` | Kategorikal | Negara asal pemesanan |
| `wants_extra_baggage` | Biner | Meminta bagasi tambahan |
| `wants_preferred_seat` | Biner | Meminta kursi pilihan |
| `wants_in_flight_meals` | Biner | Meminta makanan dalam penerbangan |
| `flight_duration` | Numerik | Durasi penerbangan (jam) |
| `booking_complete` | **Target** | Pemesanan selesai atau tidak |

### 3.2 Preprocessing
1. Pemeriksaan nilai kosong, duplikat, dan outlier.
2. *Feature engineering*: `[ISI FITUR TURUNAN, misal: total_extras, is_weekend, lead_category]`.
3. Encoding:
   - One-hot / ordinal untuk kolom berkardinalitas rendah.
   - `[ISI METODE]` untuk `route` dan `booking_origin` (kardinalitas tinggi).
4. Scaling numerik dengan `StandardScaler` (khusus FNN).
5. Pembagian data **stratified**: `[70/15/15]` (train/validation/test). Encoder dan scaler hanya di-*fit* pada data train untuk mencegah *data leakage*.
6. Penanganan ketidakseimbangan kelas: `[class weight / SMOTE pada data train / threshold tuning]`.

### 3.3 Model 1: Feedforward Neural Network (FNN)

| Komponen | Konfigurasi |
|---|---|
| Arsitektur | `[ISI, misal: 128 → 64 → 32 → 1]` |
| Aktivasi | ReLU (hidden), Sigmoid (output) |
| Regularisasi | `[BatchNorm, Dropout = ...]` |
| Loss | Binary Cross-Entropy dengan class weight |
| Optimizer | Adam (learning rate = `[...]`) |
| Callback | Early Stopping, `[ReduceLROnPlateau]` |
| Tuning | `[Optuna / Keras Tuner]` |

### 3.4 Model 2: Random Forest

| Hyperparameter | Nilai terbaik |
|---|---|
| `n_estimators` | `[...]` |
| `max_depth` | `[...]` |
| `min_samples_leaf` | `[...]` |
| `class_weight` | `[balanced]` |
| Metode tuning | `[RandomizedSearchCV / Optuna]` |

### 3.5 Explainable AI (SHAP)
- **Random Forest:** `shap.TreeExplainer`.
- **FNN:** `[shap.KernelExplainer / shap.DeepExplainer]` dengan sampel background `[N]` baris.
- **Global:** summary plot untuk fitur paling berpengaruh.
- **Lokal:** waterfall/bar plot per prediksi, ditampilkan di aplikasi web.

---

## 4. Results and Analysis

> ⚠️ Isi tabel dan gambar di bawah dengan hasil eksperimen kamu sendiri.

### 4.1 Perbandingan Model (Data Test)

| Metrik | FNN | Random Forest |
|---|---|---|
| Accuracy | `[...]` | `[...]` |
| Precision (kelas 1) | `[...]` | `[...]` |
| Recall (kelas 1) | `[...]` | `[...]` |
| F1-score (kelas 1) | `[...]` | `[...]` |
| F1-score (macro) | `[...]` | `[...]` |
| ROC-AUC | `[...]` | `[...]` |
| PR-AUC | `[...]` | `[...]` |
| Threshold optimal | `[...]` | `[...]` |
| Waktu training | `[...]` | `[...]` |
| Waktu inferensi | `[...]` | `[...]` |

### 4.2 Visualisasi

| | |
|---|---|
| Confusion Matrix FNN | `![cm-fnn](assets/cm_fnn.png)` |
| Confusion Matrix RF | `![cm-rf](assets/cm_rf.png)` |
| Kurva Loss/Accuracy FNN | `![loss](assets/loss_curve.png)` |
| Kurva ROC & Precision-Recall | `![roc-pr](assets/roc_pr_curve.png)` |
| SHAP Summary Plot | `![shap](assets/shap_summary.png)` |

### 4.3 Analisis

**Perbandingan model.**
`[Jelaskan model mana yang lebih baik berdasarkan F1 dan PR-AUC, dan kenapa.]`

**Dampak penanganan imbalance dan threshold tuning.**
`[Bandingkan hasil sebelum dan sesudah class weight/SMOTE dan threshold tuning.]`

**Interpretasi SHAP.**
`[Sebutkan fitur paling berpengaruh dan jelaskan secara bisnis, misalnya peran booking_origin, sales_channel, dan permintaan layanan tambahan.]`

**Catatan tentang accuracy.**
Karena hanya sekitar 15% sesi yang selesai, model yang selalu menebak "tidak selesai" sudah mencapai accuracy sekitar 85%. Karena itu accuracy bukan metrik utama pada proyek ini.

---

## 5. Live Demo Link

🔗 **Aplikasi web:** `http://nazwamarintanuapdemo2026.streamlit.app/`

| | |
|---|---|
| Backend | `[Flask / FastAPI]` |
| Frontend | HTML, CSS, JavaScript |
| Hosting | `Streamlit]` |

---

## 6. Struktur Repositori

```
.
├── app.py                      # Backend web (API prediksi)
├── requirements.txt
├── README.md
├── data/
│   └── customer_booking.csv    # Dataset (unduh dari Kaggle)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_shap_explainability.ipynb
├── models/
│   ├── fnn_model.keras
│   ├── random_forest.joblib
│   └── preprocessor.joblib
├── static/                     # CSS, JS, gambar
├── templates/                  # HTML
└── assets/                     # Gambar untuk README
```

> Sesuaikan struktur di atas dengan isi repositori kamu yang sebenarnya.

---

## 7. Keterbatasan

- Dataset berasal dari simulasi kerja (Forage), bukan data operasional nyata, sehingga hasil tidak bisa digeneralisasi langsung ke kondisi bisnis sesungguhnya.
- Tidak ada informasi harga tiket, musim liburan, atau riwayat pelanggan yang bisa memperkuat prediksi.
- Kelas tidak seimbang membuat performa pada kelas positif lebih sulit dicapai.
- SHAP menunjukkan kontribusi fitur terhadap prediksi model, bukan hubungan sebab-akibat.

---

## 8. Sumber Dataset

- **Kaggle:** British Airways Customer Booking, <https://www.kaggle.com/datasets/patelparth3399/british-airways-customer-booking>
- **Asal data:** British Airways Data Science Job Simulation (Forage), <https://www.theforage.com/simulations/british-airways/data-science-yqoz>

---

## 👤 Author

**NzwaMarintanPF** (NIM '202310370311187`)
Informatika, Universitas Muhammadiyah Malang
GitHub: [nazwamarintanpf187kelas1d-ops]https://github.com/nazwamarintanpf187kelas1d-ops/NazwaMarintanPF-187_UAPDEMO])
