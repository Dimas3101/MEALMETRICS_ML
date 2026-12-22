# MealMetrics - Dashboard Operasional Warung Makan

Dashboard web untuk menjelajahi data **menu** dan **pusat layanan (cabang)** pada proyek Tugas Besar Machine Learning *"Prediksi Jumlah Porsi Terjual per Menu untuk Warung Makan"*.



| | |
|---|---|
| Nama | Dimas Prasetyo |
| NPM | 202343501576 |
| Kelas | R7T |
| Program Studi | Teknik Informatika, Fakultas Teknik dan Ilmu Komputer |
| Universitas | Universitas Indraprasta PGRI |

## Latar Belakang

Pemilik warung makan sering kesulitan menentukan stok bahan baku. Stok berlebih membuat makanan terbuang, sedangkan stok kurang membuat menu cepat habis dan omzet berkurang. Proyek ini mengembangkan model regresi untuk memperkirakan jumlah porsi terjual per menu, dan MealMetrics menjadi antarmuka web untuk melihat data menu dan cabang yang dipakai.

## Fitur

- **Ringkasan**: gambaran data dalam satu halaman, berisi komposisi menu berdasarkan kategori dan distribusi pusat layanan berdasarkan tipe beserta total pusat.
- **Data menu**: daftar menu yang tersedia dengan navigasi halaman (sebelumnya/berikutnya) dan ekspor ke CSV.
- **Pusat layanan**: halaman data cabang/pusat layanan.
- Informasi minggu ke- yang ditampilkan mengikuti data sumber.

Catatan: harga ditampilkan sesuai data sumber tanpa mencantumkan mata uang. Versi yang di-deploy berfokus pada eksplorasi data menu dan pusat layanan, sedangkan proses pelatihan dan evaluasi model dijalankan di Google Colab.

## Sumber Data

Data ditampilkan dari berkas konfigurasi `app_config.json` yang diekspor dari Google Colab (hasil Tugas Besar Part 2). Dataset asal: [Kaggle - Food Demand Forecasting (kannanaikkal)](https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting), dianalogikan ke menu dan cabang warung makan.

| Bagian `app_config.json` | Isi |
|---|---|
| `next_week` | minggu berikutnya setelah data terakhir |
| `meals` | `meal_id`, `category`, `cuisine`, `base_price` (median harga dasar) |
| `centers` | `center_id`, `city_code`, `region_code`, `center_type`, `op_area` |

## Model Machine Learning

Model dilatih di Google Colab dengan pendekatan CRISP-DM. Target dilatih dalam skala `log1p(num_orders)` dan dievaluasi pada skala asli (jumlah porsi).

| Tahap | Keterangan |
|---|---|
| Preprocessing | penggabungan tabel, cek missing value dan duplikat, analisis outlier (IQR), fitur `discount`, `discount_pct`, `price_ratio`, One-Hot Encoding, split berdasarkan waktu (minggu 1-135 latih, 136-145 uji) |
| Algoritma | Linear Regression / Ridge, Random Forest Regressor, XGBoost Regressor |
| Tuning | `GridSearchCV` (Ridge) dan `RandomizedSearchCV` (Random Forest, XGBoost) dengan `TimeSeriesSplit` |
| Evaluasi | MAE, RMSE, R2 pada data uji, serta analisis selisih performa latih-uji untuk mencari model goodfit |
| Penyimpanan | `model_porsi_warung.pth` (`torch.save`, berisi preprocessor dan model terbaik) |

Memuat model di Python:

```python
import torch
bundle = torch.load("model_porsi_warung.pth", map_location="cpu", weights_only=False)
preprocessor, model = bundle["preprocessor"], bundle["model"]
```

Library `scikit-learn` dan `xgboost` sebaiknya memakai versi yang sama dengan Google Colab saat model dibuat.

## Alur Tugas Besar

| Part | Isi |
|---|---|
| Part 1 | Ide machine learning dengan CRISP-DM: kebutuhan bisnis, sumber data, algoritma, dan bentuk implementasi |
| Part 2 | Data preprocessing, pemodelan dan tuning, evaluasi, serta analisis model goodfit di Google Colab |
| Part 3 | Download model `.pth`, pembuatan aplikasi, upload ke GitHub, dan deployment di Vercel |

## Deployment

Aplikasi di-deploy menggunakan [Vercel](https://vercel.com) dan dapat diakses di https://mealmetricss.vercel.app/
LINK COLAB https://colab.research.google.com/drive/1vCOUPx5wXrnC0T8H6ZcEJuoHGR65z7aT

