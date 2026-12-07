# BikunPredict

Aplikasi web berbasis **Python (Streamlit + Plotly + Custom CSS)** untuk memprediksi kepadatan penumpang Bis Kuning (Bikun) Universitas Indonesia dan menampilkan tren kepadatan sepanjang hari.

Jam operasional Bikun: **Senin–Jumat 06.50–21.30 WIB** (Sapujagat 22.00–22.30), **Sabtu 06.50–16.10 WIB**, Minggu/libur nasional tutup.

## Struktur Proyek
- `app.py` — Entry point aplikasi Streamlit (form input, validasi, kartu hasil prediksi, grafik tren harian).
- `src/config.py` — Daftar halte, lin Bikun, hari, cuaca, jam operasional, dan ambang batas kepadatan.
- `src/predictor.py` — Pemuatan model `.joblib` (`@st.cache_resource`), inferensi, klasifikasi status, simulasi harian, dan fallback demo jika `.joblib` belum tersedia.
- `src/charts.py` — Visualisasi grafik garis interaktif menggunakan Plotly.
- `assets/style.css` — Custom CSS bertema Bis Kuning UI.
- `notebooks/01_data_sintetis.ipynb` — Generator dataset sintetik BIKUN UI (300.000 baris segmen halte).
- `notebooks/02_training_model.ipynb` — Training `XGBRegressor`, optimasi hyperparameter, dan evaluasi 5-fold cross-validation.
- `data/bikun_synthetic.csv` — Dataset sintetik hasil notebook 01.
- `models/` — Artefak model `.joblib` (mis. `bikun_model.joblib`) dan ringkasan metrik.
- `tests/test_frontend.py` — Pengujian unit dan integrasi UI Streamlit.

## Fitur Model
Model memprediksi `banyak_penumpang`, yaitu sisa penumpang di dalam bus **setelah penumpang turun di halte tujuan, sebelum penumpang baru naik**. Input model: `jam` (pilihan tiap 30 menit), `hari`, `dari`, `ke`, `cuaca`, `warna_bikun` (`Merah`/`Biru`), dan `penumpang_sebelum_turun` (jumlah penumpang di bus sebelum sampai di halte tujuan).

Di UI, pengguna memilih **Lin Bikun** dan **Halte tujuan**; **Halte asal otomatis** menjadi halte tepat sebelumnya pada urutan rute. Lin Merah berjalan searah daftar halte, Lin Biru berlawanan arah.

Ada dua mode prediksi:
1. **Isi manual** — pengguna memasukkan perkiraan `penumpang_sebelum_turun`.
2. **Prediksi otomatis** — pengguna tidak perlu mengisi jumlah penumpang; model memakai rute, jam, hari, cuaca, dan lin Bikun saja.

## Menjalankan Aplikasi
```bash
streamlit run app.py
```

## Integrasi Model `.joblib` (Labib) & Dataset (Athalia)
1. Letakkan file model `.joblib` ke dalam folder `models/` (mis. `models/bikun_model.joblib`).
2. Pastikan daftar nilai pada `HALTE_LIST`, `HARI_LIST`, `CUACA_LIST`, dan `WARNA_BIKUN_LIST` di `src/config.py` sama persis dengan nilai pada dataset Athalia & encoder Labib.
3. Selama file `.joblib` belum tersedia, aplikasi otomatis berjalan pada **Mode Simulasi** agar antarmuka tetap dapat diuji dan didemonstrasikan.
