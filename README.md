# Image Multi Classification Prediction

Proyek **Image Multi Classification Prediction** adalah model deep learning berbasis **Convolutional Neural Network (CNN)** untuk mengklasifikasikan gambar kendaraan ke dalam tiga kelas: **Airplanes** (pesawat), **Cars** (mobil), dan **Ship** (kapal).

---

## Dataset

Dataset bersumber dari folder Google Drive dengan struktur sebagai berikut:

```
multiclassification-plane-ship-car/
├── train/
│   ├── airplanes/   (1000 gambar)
│   ├── cars/        (1000 gambar)
│   └── ship/        (1000 gambar)
├── validation/
│   ├── airplanes/   (200 gambar)
│   ├── cars/        (200 gambar)
│   └── ship/        (200 gambar)
└── test/
    ├── airplanes/   (189 gambar)
    ├── cars/        (193 gambar)
    └── ship/        (200 gambar)
```

Total data: **2400 train**, **600 validation**, **582 test**.

Dataset asal dalam bentuk file ZIP (`multi-classification-plane-ship-car.zip`) akan diekstrak dan diorganisir secara otomatis.

---

## Struktur File

| File/Folder | Deskripsi |
|---|---|
| `Airplanes_Ship_Cars_Multiclass.ipynb` | Notebook utama berisi seluruh pipeline |
| `models/multiclass-vehicle.keras` | Model yang sudah dilatih (tersimpan) |
| `.gitignore` | Konfigurasi file yang diabaikan Git (Dataset, .env) |
| `README.md` | Dokumentasi proyek ini |

---

## Arsitektur Model

Model CNN *custom* dengan arsitektur sebagai berikut:

| Layer | Output Shape | Param # |
|---|---|---|
| Conv2D (32, 3x3, padding="same", ReLU) | (224, 224, 32) | 896 |
| Conv2D (32, 3x3, ReLU) | (222, 222, 32) | 9,248 |
| MaxPooling2D (2x2) | (111, 111, 32) | 0 |
| Conv2D (64, 3x3, ReLU) | (109, 109, 64) | 18,496 |
| MaxPooling2D (2x2) | (54, 54, 64) | 0 |
| MaxPooling2D (2x2) | (27, 27, 64) | 0 |
| Flatten | (46,656) | 0 |
| Dense (128, ReLU) | (128) | 5,972,096 |
| Dense (3, Softmax) | (3) | 387 |

**Total parameter:** 6,001,123 (seluruhnya trainable)

---

## Pelatihan

- **Optimizer:** Adam
- **Loss function:** Sparse Categorical Crossentropy
- **Metrics:** Accuracy
- **Epochs:** 10
- **Batch size:** 32
- **Image size:** 224x224 (RGB)
- **Callback:** EarlyStopping (monitor `val_loss`, patience=5)

### Hasil Training (per Epoch)

| Epoch | Accuracy | Loss | Val Accuracy | Val Loss |
|---|---|---|---|---|
| 1 | 0.6621 | 26.5405 | 0.7800 | 0.5333 |
| 2 | 0.8650 | 0.3634 | 0.8783 | 0.4143 |
| 3 | 0.9596 | 0.1276 | 0.9000 | 0.2958 |
| 4 | 0.9792 | 0.0532 | 0.8967 | 0.4024 |
| 5 | 0.9804 | 0.0564 | 0.9083 | 0.3070 |
| 6 | 0.9921 | 0.0273 | 0.9067 | 0.3842 |
| 7 | 0.9992 | 0.0092 | 0.8950 | 0.4074 |
| 8 | 0.9971 | 0.0101 | 0.8850 | 0.4714 |
| 9 | 0.9933 | 0.0178 | 0.8600 | 0.6102 |
| 10 | 0.9954 | 0.0198 | 0.8933 | 0.4937 |

---

## Evaluasi pada Test Set

| Metric | Nilai |
|---|---|
| **Accuracy** | **0.9055** (90.55%) |
| **Loss** | 0.4788 |
| **Precision (weighted)** | 0.9098 |
| **Recall (weighted)** | 0.9055 |
| **F1 Score (weighted)** | 0.9046 |

### Classification Report per Kelas

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Airplanes | 0.92 | 0.79 | 0.85 | 189 |
| Cars | 0.83 | 0.95 | 0.89 | 193 |
| Ship | 0.97 | 0.97 | 0.97 | 200 |

### Confusion Matrix

```
                Predicted
              Airplanes  Cars  Ship
True Airplanes    149     35     5
True Cars           9    184     0
True Ship           4      2   194
```

---

## Cara Menggunakan

### 1. Clone repositori

```bash
git clone <repo-url>
cd "Prediction Multiclass"
```

### 2. Install dependencies

```bash
pip install tensorflow scikit-learn numpy seaborn matplotlib
```

### 3. Jalankan notebook

Buka `Airplanes_Ship_Cars_Multiclass.ipynb` di Jupyter Notebook, Google Colab, atau VS Code.

### 4. Konfigurasi Path

Sesuaikan variabel `defaultPath` di notebook dengan lokasi dataset Anda.

### 5. Load model tersimpan

```python
import tensorflow as tf
model = tf.keras.models.load_model("models/multiclass-vehicle.keras")
```

---

## Teknologi yang Digunakan

- **TensorFlow / Keras** — Framework deep learning
- **Scikit-learn** — Evaluasi metrics (accuracy, precision, recall, F1, confusion matrix)
- **NumPy** — Operasi numerik
- **Matplotlib & Seaborn** — Visualisasi (confusion matrix heatmap)
- **Google Colab** — Environment training (GPU)

---

## Catatan

- Model menunjukkan performa sangat baik pada kelas **Ship** (F1 = 0.97) dan cukup baik pada **Cars** (F1 = 0.89), namun masih terdapat misklasifikasi pada kelas **Airplanes** (35 gambar pesawat terdeteksi sebagai mobil).
- EarlyStopping disiapkan namun tidak aktif karena model dilatih fixed 10 epoch.
- Dataset diabaikan oleh Git melalui `.gitignore`.
