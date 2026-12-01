# BikunPredict

Aplikasi web berbasis **Python (Streamlit + Plotly + Custom CSS)** untuk memprediksi kepadatan penumpang Bis Kuning (Bikun) Universitas Indonesia dan menampilkan tren kepadatan sepanjang hari (`07:00 – 21:00`).

## Struktur Proyek
- `app.py` — Entry point aplikasi Streamlit (form input, validasi, kartu hasil prediksi, grafik tren harian).
- `src/config.py` — Daftar halte, hari, cuaca, jam operasional, dan ambang batas kepadatan.
- `src/predictor.py` — Pemuatan model `.joblib` (`@st.cache_resource`), inferensi, klasifikasi status, simulasi harian, dan fallback demo jika `.joblib` belum tersedia.
- `src/charts.py` — Visualisasi grafik garis interaktif menggunakan Plotly.
- `assets/style.css` — Custom CSS bertema Bis Kuning UI.
- `models/` — Tempat menaruh file model `.joblib` (mis. `bikun_model.joblib`).
- `tests/test_frontend.py` — Pengujian unit dan integrasi UI Streamlit.

## Menjalankan Aplikasi
```bash
streamlit run app.py
```

## Integrasi Model `.joblib` (Labib) & Dataset (Athalia)
1. Letakkan file model `.joblib` ke dalam folder `models/` (mis. `models/bikun_model.joblib`).
2. Pastikan daftar nilai pada `HALTE_LIST`, `HARI_LIST`, dan `CUACA_LIST` di `src/config.py` sama persis dengan nilai pada dataset Athalia & encoder Labib.
3. Selama file `.joblib` belum tersedia, aplikasi otomatis berjalan pada **Mode Simulasi** agar antarmuka tetap dapat diuji dan didemonstrasikan.
