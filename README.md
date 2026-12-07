# RESTALOG — Restorasi Foto Film Analog

Aplikasi web sederhana untuk membantu merestorasi **citra digital hasil pemindaian film analog**. Aplikasi menerima foto berformat JPG/JPEG atau PNG, mendeteksi area yang diperkirakan rusak, merekonstruksi area tersebut, lalu menyediakan opsi peningkatan kontras.

> **Status project:** prototype / final project mata kuliah Pengolahan Citra Digital. Hasil restorasi bergantung pada kemampuan model U-Net yang digunakan dan parameter pemrosesan. Aplikasi ini tidak memindai film negatif secara langsung; input-nya adalah file foto yang sudah berbentuk digital.

## 1. Tujuan Project

Project ini bertujuan membuat foto hasil pemindaian film analog lebih mudah dilihat dan disimpan sebagai arsip digital dengan mengurangi artefak seperti debu, goresan, atau noda yang dikenali model, serta meningkatkan kontras lokal bila diperlukan.

Aplikasi menggabungkan tiga tahap utama:

1. **U-Net — deteksi kerusakan.** Model memprediksi probabilitas kerusakan pada setiap piksel. Prediksi tersebut diolah menjadi *damage mask* yang menandai area yang akan diperbaiki.
2. **Image Inpainting — rekonstruksi area rusak.** Mask digunakan oleh OpenCV untuk mengisi area yang ditandai. Pengguna dapat memilih algoritma **Telea** atau **Navier-Stokes**.
3. **CLAHE — peningkatan kontras lokal.** CLAHE bersifat opsional. Implementasi menerapkannya pada kanal luminance (L) di ruang warna LAB agar perubahan kontras tidak langsung diterapkan terpisah pada kanal RGB.

CLAHE tidak mengembalikan warna yang pudar, melakukan pewarnaan ulang (*colorization*), atau menjamin detail objek yang hilang dapat dipulihkan. Inpainting juga dapat kurang optimal jika kerusakan terlalu luas atau menutupi objek penting.

## 2. Fitur Aplikasi

- Unggah foto JPG, JPEG, atau PNG.
- Ambil foto langsung melalui kamera perangkat.
- Pilih foto contoh dari folder `samples/` (opsional).
- Deteksi kerusakan menggunakan model U-Net.
- Pilih metode inpainting: Telea atau Navier-Stokes.
- Aktifkan/nonaktifkan CLAHE dan atur kekuatannya.
- Lihat perbandingan sebelum dan sesudah restorasi.
- Lihat hasil setiap tahap, histogram, dan heatmap probabilitas deteksi U-Net.
- Unduh hasil restorasi dan damage mask dalam format PNG.
- Lihat persentase area yang ditandai rusak, ukuran foto, dan waktu proses.

## 3. Alur Pemrosesan

```text
Foto hasil scan (JPG/PNG)
          |
          v
      Preprocessing
  (decode, resize bila perlu,
   normalisasi input U-Net)
          |
          v
   U-Net Damage Detection
          |
          v
      Damage Mask
          |
          v
   OpenCV Image Inpainting
     /               \
  Telea          Navier-Stokes
     \               /
          |
          v
   CLAHE (opsional)
          |
          v
    Hasil restorasi
          |
          v
 Perbandingan dan unduh PNG
```

### Detail implementasi saat ini

- Ukuran input U-Net: `512 × 512` piksel.
- Untuk foto besar, prediksi dilakukan per-petak (`512 × 512`) dengan overlap 25%, kemudian hasil probabilitas petak digabung.
- Pengaturan awal deteksi: threshold bawah `0.25`, threshold atas `0.50`, dan dilasi mask `1` piksel.
- Metode inpainting awal: `Telea`, radius `3` piksel.
- CLAHE aktif secara default, dengan `clip_limit=1.5`, `tile_grid=4`, dan `strength=0.6`.
- Ukuran sisi terpanjang foto dibatasi hingga `2000` piksel secara default agar pemrosesan lebih ringan.

Nilai tersebut merupakan nilai bawaan aplikasi dan dapat diubah melalui bagian **Pengaturan lanjutan**. Pengaturan terbaik tetap perlu ditentukan melalui pengujian pada dataset dan foto yang digunakan.

## 4. Struktur Folder

```text
restorasi-app/
├── app.py                  # Antarmuka aplikasi Streamlit
├── pipeline.py             # Fungsi deteksi, inpainting, CLAHE, dan utilitas citra
├── requirements.txt        # Daftar dependency Python
├── README.md               # Dokumentasi project
├── .streamlit/
│   └── config.toml         # Tema dan konfigurasi Streamlit
├── models/
│   ├── README.txt          # Petunjuk lokasi model
│   └── best_unet.keras     # File model terlatih (harus disediakan terpisah)
└── samples/
    └── README.txt          # Petunjuk menambahkan foto contoh (opsional)
```

**Penting:** file `best_unet.keras` belum disertakan di ZIP project ini. Aplikasi tidak dapat memproses foto tanpa model tersebut. Minta file model terlatih kepada pemilik project/anggota tim yang menyimpannya, lalu letakkan persis di `models/best_unet.keras`.

Di notebook Kaggle, lokasi checkpoint yang tercantum pada file project adalah:

```text
/kaggle/working/checkpoints/best_unet.keras
```

Salin atau unduh checkpoint tersebut dari Kaggle, kemudian tempatkan di folder `models/` pada project lokal. Jika model akan disimpan di GitHub, perhatikan batas ukuran file GitHub; untuk file model yang besar, gunakan Git LFS atau GitHub Releases dan tuliskan instruksi pengunduhannya di bagian ini.

## 5. Persyaratan

- Python **3.11** direkomendasikan.
- Python 3.12 atau 3.13 juga dapat dipertimbangkan selama semua dependency tersedia untuk lingkungan tersebut.
- Koneksi internet saat pertama kali memasang dependency.
- File model `best_unet.keras`.

Versi dependency yang digunakan project tercantum di `requirements.txt`, termasuk Streamlit `1.68.0` dan TensorFlow `2.21.0`. Streamlit 1.68.0 mensyaratkan Python 3.11 atau lebih baru, sedangkan TensorFlow 2.21.0 mendukung Python 3.10–3.13; karena itu Python 3.11 menjadi pilihan yang cocok untuk keduanya.

Referensi versi:
- [Streamlit 1.68.0 di PyPI](https://pypi.org/project/streamlit/1.68.0/)
- [TensorFlow 2.21.0 di PyPI](https://pypi.org/project/tensorflow/2.21.0/)

## 6. Cara Menjalankan di Komputer Lokal

### A. Unduh dan ekstrak project

1. Unduh ZIP project atau clone repository GitHub.
2. Ekstrak ZIP jika menggunakan file ZIP.
3. Buka terminal/Command Prompt pada folder `restorasi-app` (folder yang berisi `app.py` dan `requirements.txt`).

Jika menggunakan Git:

```bash
git clone <URL_REPOSITORY>
cd restorasi-app
```

Ganti `<URL_REPOSITORY>` dengan alamat repository GitHub project.

### B. Buat virtual environment

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell menolak aktivasi karena execution policy, jalankan perintah berikut pada jendela PowerShell yang sama, lalu ulangi aktivasi:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### C. Pasang dependency

Pastikan virtual environment sudah aktif, lalu jalankan:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Instalasi TensorFlow dapat memerlukan waktu dan ruang penyimpanan yang cukup besar.

### D. Masukkan file model

Pastikan file model tersedia pada lokasi berikut:

```text
restorasi-app/models/best_unet.keras
```

Nama file dan folder harus sama persis. Jika file model belum tersedia, aplikasi akan menampilkan pesan bahwa model belum ada dan menghentikan proses.

### E. Jalankan aplikasi

Dari folder project yang sama, jalankan:

```bash
streamlit run app.py
```

Streamlit biasanya akan membuka aplikasi di browser. Jika tidak terbuka otomatis, akses alamat lokal yang ditampilkan di terminal, biasanya:

```text
http://localhost:8501
```

Untuk menghentikan aplikasi, tekan `Ctrl + C` pada terminal.

## 7. Cara Menggunakan Aplikasi

1. Buka aplikasi melalui browser.
2. Pilih **Unggah** untuk memasukkan foto JPG/PNG, atau pilih tab **Kamera** untuk mengambil foto.
3. Alternatifnya, pilih foto contoh yang sudah diletakkan di folder `samples/`.
4. Periksa pratinjau foto, lalu klik **Restorasi foto**.
5. Tunggu sampai proses deteksi, inpainting, dan CLAHE (jika aktif) selesai.
6. Periksa tab hasil:
   - **Sebelum dan sesudah:** perbandingan interaktif foto asli dan hasil akhir.
   - **Tahap demi tahap:** foto asli, area kerusakan yang terdeteksi, hasil inpainting, dan hasil CLAHE jika aktif.
   - **Histogram:** perbandingan distribusi intensitas sebelum dan sesudah CLAHE.
   - **Diagnostik deteksi:** heatmap probabilitas kerusakan dari U-Net.
7. Klik **Unduh hasil (PNG)** untuk menyimpan foto hasil restorasi atau **Unduh mask (PNG)** untuk menyimpan mask kerusakan.

Pengaturan seperti sensitivitas deteksi, resolusi analisis, metode inpainting, radius, dan CLAHE tersedia pada bagian **Pengaturan lanjutan**. Setelah mengubah pengaturan, klik **Restorasi foto** lagi untuk menjalankan pemrosesan ulang.

## 8. Menambahkan Foto Contoh (Opsional)

Letakkan file JPG/JPEG/PNG langsung di dalam folder `samples/`:

```text
samples/
├── contoh_1.jpg
├── contoh_2.png
└── foto_uji.jpeg
```

Foto tersebut akan muncul pada pilihan **Pilih foto contoh** di aplikasi. Subfolder di dalam `samples/` tidak dipindai oleh aplikasi saat ini.

## 9. Troubleshooting

**Pesan `Model belum ada di models/best_unet.keras`**

- Pastikan file model sudah disalin ke folder `models/`.
- Pastikan nama file tepat `best_unet.keras`, bukan misalnya `best_unet (1).keras`.

**Perintah `streamlit` tidak dikenali**

- Pastikan virtual environment sudah aktif.
- Jalankan `python -m pip install -r requirements.txt` lagi.
- Coba jalankan aplikasi dengan `python -m streamlit run app.py`.

**Dependency gagal dipasang**

- Periksa versi Python dengan `python --version`.
- Gunakan Python 3.11 dan buat ulang virtual environment jika sebelumnya memakai versi Python yang tidak kompatibel.
- Perbarui pip dengan `python -m pip install --upgrade pip`.

**Tidak ada kerusakan yang terdeteksi**

- Periksa tab **Diagnostik deteksi** untuk melihat heatmap keluaran model.
- Coba turunkan nilai **Sensitivitas (threshold bawah)** pada Pengaturan lanjutan, lalu jalankan restorasi kembali.
- Jika kerusakan tidak terlihat pada heatmap, model mungkin belum mengenali pola kerusakan pada foto tersebut. Penyesuaian threshold tidak dapat menggantikan kebutuhan training dengan data yang representatif.

**Hasil inpainting kurang memuaskan**

- Coba bandingkan Telea dan Navier-Stokes.
- Sesuaikan radius inpainting dan mask/dilasi.
- Kerusakan yang sangat luas atau menutupi objek penting memang lebih sulit direkonstruksi oleh inpainting klasik.

**Hasil CLAHE terlihat terlalu kuat atau grain bertambah**

- Nonaktifkan CLAHE untuk membandingkan hasil.
- Turunkan nilai **Kekuatan CLAHE** atau **Clip limit**.
- CLAHE dapat meningkatkan kontras noise/grain, sehingga tidak selalu menghasilkan tampilan yang lebih baik.

## 10. Catatan dan Batasan

- Aplikasi ini merupakan prototype akademik, bukan perangkat restorasi arsip profesional.
- Akurasi deteksi bergantung pada kualitas, karakteristik, dan cakupan data training U-Net.
- Model `best_unet.keras` harus berasal dari proses training yang sesuai dengan preprocessing aplikasi: input RGB, ukuran `512 × 512`, dan normalisasi piksel ke rentang `0–1`.
- Threshold dan parameter bawaan adalah konfigurasi awal, bukan hasil optimasi universal untuk semua foto.
- Telea dan Navier-Stokes merupakan metode inpainting klasik; hasilnya dapat terbatas pada area kerusakan yang besar atau kompleks.
- CLAHE hanya meningkatkan kontras lokal dan tidak menggantikan restorasi warna atau rekonstruksi detail yang hilang.
- Aplikasi membatasi sisi terpanjang citra menjadi maksimal 2000 piksel secara default. Pengguna dapat mengubah pengaturan tersebut, dengan konsekuensi waktu dan kebutuhan memori pemrosesan.

## 11. Teknologi yang Digunakan

- [Python](https://www.python.org/)
- [Streamlit](https://streamlit.io/) — antarmuka aplikasi web.
- [TensorFlow / Keras](https://www.tensorflow.org/) — memuat model U-Net.
- [OpenCV](https://opencv.org/) — pemrosesan citra, inpainting, CLAHE, dan operasi mask.
- [NumPy](https://numpy.org/) — manipulasi array citra.
- [Pillow](https://python-pillow.org/) — pemrosesan/resizing citra.
- [Matplotlib](https://matplotlib.org/) — visualisasi histogram.