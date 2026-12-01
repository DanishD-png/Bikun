# AGENTS.md — BikunPredict

Panduan kerja dan aturan teknis untuk AI agent yang membantu pengembangan **BikunPredict** (Tugas Proyek Mata Kuliah Dasar-Dasar Pemrograman 1 — Python).

---

## 1. Gambaran Proyek & Tujuan
- **Nama Produk:** BikunPredict (v1.0)
- **Tujuan:** Aplikasi web interaktif berbasis Python untuk memprediksi tingkat kepadatan penumpang Bis Kuning (Bikun) Universitas Indonesia dan menampilkan tren kepadatan sepanjang hari agar mahasiswa dapat memilih jam keberangkatan terbaik.
- **Batasan Akademik (DDP 1):**
  - Seluruh alur aplikasi (pengolahan data, inferensi model, dan UI web) wajib dibangun dalam ekosistem **Python**.
  - Terapkan pemrograman terstruktur, fungsi modular yang jelas, serta pemanfaatan pustaka eksternal di luar materi dasar kelas (`pandas`, `numpy`, `xgboost`, `joblib`, `streamlit`, `plotly`).

---

## 2. Pembagian Peran Tim & Batas Tanggung Jawab
Selalu hormati batas kepemilikan kode dan kontrak antarmuka antar anggota tim:

| Anggota | Fokus | Output Utama | Pustaka Utama |
| :--- | :--- | :--- | :--- |
| **Athalia** | Synthetic Data & Preprocessing | Dataset `.csv` | `numpy`, `pandas` |
| **Labib** | Machine Learning | Model terlatih (& encoder jika ada) `.joblib` | `xgboost` (`XGBRegressor`), `joblib`, `scikit-learn` |
| **Danish** | Front-End & Integrasi | Aplikasi web interaktif + visualisasi | `streamlit`, `plotly`, Custom CSS |

> **Aturan Koordinasi:** Jangan mengubah nama kolom dataset, daftar nilai kategori, atau skema fitur input model `.joblib` di satu modul tanpa memastikan modul lain (data, training, dan UI) ikut diselaraskan.

---

## 3. Tech Stack & Struktur Kode yang Diharapkan
- **Bahasa:** Python 3.x
- **Library Inti:** `streamlit`, `plotly`, `pandas`, `numpy`, `xgboost`, `joblib`
- **Struktur Modular (Disarankan):**
  - Pisahkan tanggung jawab kode ke fungsi/modul terpisah: pemuatan model (`@st.cache_resource`), transformasi/validasi input, inferensi & simulasi harian, dan rendering komponen UI/CSS.
  - Gunakan `pathlib.Path` relatif terhadap root proyek untuk memuat dataset `.csv`, file `.joblib`, dan file `.css` — **jangan** hardcode path absolut lokal.
  - Berikan *docstring* ringkas dan nama fungsi/variabel yang deskriptif sesuai standar keterbacaan kode Python (PEP 8).

---

## 4. Kontrak Data & Logika Input–Output

### 4.1. Input Pengguna (Fitur Model)
Semua input harus berupa pilihan terstruktur (*dropdown/selectbox*, *radio*, *slider/time input*) untuk mencegah *typo* terhadap nilai pelatihan model:

| Variabel | Tipe UI | Aturan & Contoh Nilai |
| :--- | :--- | :--- |
| `dari` | `st.selectbox` | Halte asal (mis. Stasiun UI, Fasilkom, Vokasi, FISIP, FIB, FMIPA). Daftar harus identik dengan dataset & encoder. |
| `ke` | `st.selectbox` | Halte tujuan (menggunakan daftar halte yang sama dengan `dari`). |
| `hari` | `st.selectbox` | Senin – Jumat / Akhir Pekan (atau daftar hari persis sesuai dataset Athalia). |
| `jam` | `st.slider` / `st.time_input` | Rentang jam operasional Bikun (mis. `07:00` – `21:00`). Konversi ke tipe/format persis yang diharapkan model saat training. |
| `cuaca` | `st.radio` / `st.selectbox` | `Cerah`, `Berawan`, `Hujan`. |

### 4.2. Output Model & Klasifikasi Kepadatan
- **Target Model:** `banyak penumpang` (numerik dari `XGBRegressor`).
- **Normalisasi Hasil:** Pastikan prediksi dibulatkan secara wajar untuk tampilan pengguna dan di-*clamp* minimal `0` (mencegah angka negatif dari regresi).
- **Status Kepadatan (Default):**
  - 🟢 **Lengang** (Hijau): `< 20` penumpang
  - 🟡 **Sedang** (Kuning): `20–35` penumpang
  - 🔴 **Padat** (Merah): `> 35` penumpang
  *(Catatan: Sesuaikan ambang batas ini bila kapasitas armada di dataset sintetik menggunakan skala berbeda.)*

---

## 5. Spesifikasi UI/UX & Fitur Front-End
1. **Validasi Wajib:** Cegah proses inferensi dan tampilkan pesan peringatan yang ramah jika `dari == ke`.
2. **Aksi Prediksi:** Gunakan tombol pemicu utama (konsisten menggunakan satu label, mis. `"Prediksi Kepadatan"` atau `"Cek Kepadatan"`).
3. **Kartu Hasil Prediksi Utama:**
   - Tampilkan estimasi `banyak penumpang` secara menonjol (`st.metric` atau kartu Custom CSS).
   - Sertakan indikator warna dan status kepadatan (*Lengang* / *Sedang* / *Padat*).
4. **Grafik Tren Kepadatan Harian (Plotly):**
   - Jalankan simulasi prediksi untuk rute (`dari` → `ke`), `hari`, dan `cuaca` yang sama melintasi seluruh jam operasional (`07:00` – `21:00`).
   - Render grafik interaktif (*line chart* atau *bar chart*) dengan Plotly dan tandai jam yang sedang dipilih pengguna agar perbandingan *peak hours* vs jam lengang terlihat jelas.
5. **Custom CSS & Bahasa UI:**
   - Seluruh label, pesan error, dan keterangan grafik di aplikasi wajib menggunakan **Bahasa Indonesia** yang natural untuk mahasiswa UI.
   - Simpan styling kustom dengan rapi (hindari CSS inline berlebihan yang berantakan) dan pastikan kontras warna tetap terbaca di *light/dark theme* Streamlit.

---

## 6. Aturan Kerja Agent & Verifikasi
- **Cache Model:** Selalu bungkus pemuatan file `.joblib` dengan `@st.cache_resource` agar aplikasi tidak memuat ulang model setiap kali widget berubah.
- **Jangan Asumsi Nilai Kategori:** Sebelum mengubah daftar halte, hari, cuaca, atau format fitur `jam`, periksa skrip generator data / notebook training / encoder yang ada di repositori terlebih dahulu.
- **Verifikasi Setelah Perubahan:**
  - Uji inferensi model secara cepat (memastikan input dari UI menghasilkan bentuk kolom/tipe data yang diterima `XGBRegressor` tanpa error).
  - Pastikan aplikasi Streamlit dapat dijalankan (`streamlit run app.py` atau entry point proyek) tanpa runtime error atau warning fatal.
- **Kebersihan Repositori:** Jangan sertakan file sementara, `__pycache__/`, atau artefak environment ke dalam perubahan proyek.
