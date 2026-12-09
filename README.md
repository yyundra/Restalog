# RESTALOG --- Restorasi Foto Film Analog

Aplikasi web sederhana untuk membantu merestorasi **citra digital hasil
pemindaian film analog**. Aplikasi menerima foto berformat JPG/JPEG atau
PNG, mendeteksi area yang diperkirakan rusak, merekonstruksi area
tersebut, lalu menyediakan opsi peningkatan kontras.

> **Status project:** prototype / final project mata kuliah Pengolahan
> Citra Digital. Hasil restorasi bergantung pada kemampuan model U-Net
> yang digunakan dan parameter pemrosesan. Aplikasi ini tidak memindai
> film negatif secara langsung; input-nya adalah file foto yang sudah
> berbentuk digital.

## 1. Tujuan Project

Project ini bertujuan membuat foto hasil pemindaian film analog lebih
mudah dilihat dan disimpan sebagai arsip digital dengan mengurangi
artefak seperti debu, goresan, atau noda yang dikenali model, serta
meningkatkan kontras lokal bila diperlukan.

Aplikasi menggabungkan tiga tahap utama:

1.  **U-Net --- deteksi kerusakan.** Model memprediksi probabilitas
    kerusakan pada setiap piksel. Prediksi tersebut diolah menjadi
    *damage mask* yang menandai area yang akan diperbaiki.
2.  **Image Inpainting --- rekonstruksi area rusak.** Mask digunakan
    oleh OpenCV untuk mengisi area yang ditandai. Pengguna dapat memilih
    algoritma **Telea** atau **Navier-Stokes**.
3.  **CLAHE --- peningkatan kontras lokal.** CLAHE bersifat opsional.
    Implementasi menerapkannya pada kanal luminance (L) di ruang warna
    LAB agar perubahan kontras tidak langsung diterapkan terpisah pada
    kanal RGB.

CLAHE tidak mengembalikan warna yang pudar, melakukan pewarnaan ulang
(*colorization*), atau menjamin detail objek yang hilang dapat
dipulihkan. Inpainting juga dapat kurang optimal jika kerusakan terlalu
luas atau menutupi objek penting.

## 2. Fitur Aplikasi

-   Unggah foto JPG, JPEG, atau PNG.
-   Ambil foto langsung melalui kamera perangkat.
-   Pilih foto contoh dari folder `samples/` (opsional).
-   Deteksi kerusakan menggunakan model U-Net.
-   Pilih metode inpainting: Telea atau Navier-Stokes.
-   Aktifkan/nonaktifkan CLAHE dan atur kekuatannya.
-   Lihat perbandingan sebelum dan sesudah restorasi.
-   Lihat hasil setiap tahap, histogram, dan heatmap probabilitas
    deteksi U-Net.
-   Unduh hasil restorasi dan damage mask dalam format PNG.
-   Lihat persentase area yang ditandai rusak, ukuran foto, dan waktu
    proses.

## 3. Alur Pemrosesan

``` text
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

-   Model U-Net dilatih menggunakan patch berukuran `256 × 256` piksel
    dengan input RGB.
-   Pembagian data dilakukan berdasarkan foto sumber dengan rasio
    `80:20` (training:validation) sebelum proses cropping untuk mencegah
    patch dari foto yang sama masuk ke kedua subset.
-   Setiap foto training menghasilkan 3 crop, dengan sampling yang
    diupayakan memuat area kerusakan; setiap foto validation
    menghasilkan 5 patch pada empat sudut dan bagian tengah.
-   Saat inferensi foto beresolusi penuh, prediksi dilakukan menggunakan
    patch `256 × 256` dengan overlap 50% (`128` piksel), lalu
    probability map setiap patch digabungkan.
-   Probability map dikonversi menjadi damage mask menggunakan threshold
    yang ditentukan pada tahap evaluasi model. Pengaturan threshold
    bukan kontrol lanjutan yang perlu diubah pengguna aplikasi.
-   Mask dapat diperluas menggunakan operasi dilasi sebelum proses
    inpainting.
-   Metode inpainting yang dievaluasi adalah Telea dan Navier-Stokes
    dengan beberapa nilai radius. Konfigurasi aplikasi menggunakan
    metode dan radius yang dipilih berdasarkan evaluasi.
-   CLAHE diterapkan pada kanal luminance di ruang warna LAB. Parameter
    implementasi yang digunakan pada pipeline akhir mengikuti
    konfigurasi eksperimen.
-   Ukuran sisi terpanjang foto dibatasi hingga `3500` piksel pada
    notebook uji upload agar pemrosesan lebih ringan.

## 4. Struktur Folder

``` text
Restalog/
├── .streamlit/
│   └── config.toml
├── models/
│   └── best_unet_crop256.keras
├── samples/
│   └── (foto contoh untuk demo)
├── app.py
├── pipeline.py
├── requirements.txt
├── README.md
└── .gitignore
```

**Model:** File `best_unet_crop256.keras` disertakan di dalam repository
pada folder `models/`. Model tersebut menggunakan preprocessing berbasis
patch/cropping berukuran `256 × 256` piksel. Pengguna tidak perlu
mengunduh model secara terpisah untuk menjalankan aplikasi.

## 5. Persyaratan

-   Python 3.11 atau lebih baru.
-   Dependency sesuai `requirements.txt`.
-   File model `best_unet_crop256.keras` yang sudah disertakan.

Versi dependency yang digunakan project tercantum di `requirements.txt`,
termasuk Streamlit `1.68.0` dan TensorFlow `2.21.0`. Streamlit 1.68.0
mensyaratkan Python 3.11 atau lebih baru, sedangkan TensorFlow 2.21.0
mendukung Python 3.10--3.13; karena itu Python 3.11 menjadi pilihan yang
cocok untuk keduanya.

Referensi versi: - [Streamlit 1.68.0 di
PyPI](https://pypi.org/project/streamlit/1.68.0/) - [TensorFlow 2.21.0
di PyPI](https://pypi.org/project/tensorflow/2.21.0/)

## 6. Cara Menjalankan di Komputer Lokal

### A. Unduh dan ekstrak project

1.  Unduh ZIP project atau clone repository GitHub.
2.  Ekstrak ZIP jika menggunakan file ZIP.
3.  Buka terminal/Command Prompt pada folder `Restalog` (folder yang
    berisi `app.py` dan `requirements.txt`).

Jika menggunakan Git:

``` bash
git clone https://github.com/yyundra/Restalog.git
cd Restalog
```

### B. Buat virtual environment

**Windows (PowerShell):**

``` powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell menolak aktivasi karena execution policy, jalankan
perintah berikut pada jendela PowerShell yang sama, lalu ulangi
aktivasi:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

``` bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### C. Pasang dependency

Pastikan virtual environment sudah aktif, lalu jalankan:

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Instalasi TensorFlow dapat memerlukan waktu dan ruang penyimpanan yang
cukup besar.

### D. Verifikasi Model

Pastikan file model tersedia pada lokasi:

`models/best_unet_crop256.keras`

Model sudah disertakan dalam repository sehingga tidak memerlukan proses
pengunduhan tambahan.

### E. Jalankan aplikasi

Dari folder project yang sama, jalankan:

``` bash
streamlit run app.py
```

Streamlit biasanya akan membuka aplikasi di browser. Jika tidak terbuka
otomatis, akses alamat lokal yang ditampilkan di terminal, biasanya:

``` text
http://localhost:8501
```

Untuk menghentikan aplikasi, tekan `Ctrl + C` pada terminal.

## 7. Cara Menggunakan Aplikasi

1.  Buka aplikasi melalui browser.
2.  Pilih **Unggah** untuk memasukkan foto JPG/PNG, atau pilih tab
    **Kamera** untuk mengambil foto.
3.  Alternatifnya, pilih foto contoh yang sudah diletakkan di folder
    `samples/`.
4.  Periksa pratinjau foto, lalu klik **Restorasi foto**.
5.  Tunggu sampai proses deteksi, inpainting, dan CLAHE selesai.
6.  Periksa tab hasil:
    -   **Sebelum dan sesudah:** perbandingan interaktif foto asli dan
        hasil akhir.
    -   **Tahap demi tahap:** foto asli, area kerusakan yang terdeteksi,
        hasil inpainting, dan hasil CLAHE jika aktif.
    -   **Histogram:** perbandingan distribusi intensitas sebelum dan
        sesudah CLAHE.
    -   **Diagnostik deteksi:** heatmap probabilitas kerusakan dari
        U-Net.
7.  Klik **Unduh hasil (PNG)** untuk menyimpan foto hasil restorasi atau
    **Unduh mask (PNG)** untuk menyimpan mask kerusakan.

## 8. Menambahkan Foto Contoh (Opsional)

Letakkan file JPG/JPEG/PNG langsung di dalam folder `samples/`:

``` text
samples/
├── contoh_1.jpg
├── contoh_2.png
└── foto_uji.jpeg
```

Foto tersebut akan muncul pada pilihan **Pilih foto contoh** di
aplikasi. Subfolder di dalam `samples/` tidak dipindai oleh aplikasi
saat ini.

## 9. Troubleshooting

**Pesan `Model belum ada di models/best_unet.keras`**

-   Pastikan file model sudah disalin ke folder `models/`.
-   Pastikan nama file tepat `best_unet_crop256.keras`, bukan misalnya
    `best_unet_crop256 (1).keras`.

**Perintah `streamlit` tidak dikenali**

-   Pastikan virtual environment sudah aktif.
-   Jalankan `python -m pip install -r requirements.txt` lagi.
-   Coba jalankan aplikasi dengan `python -m streamlit run app.py`.

**Dependency gagal dipasang**

-   Periksa versi Python dengan `python --version`.
-   Gunakan Python 3.11 dan buat ulang virtual environment jika
    sebelumnya memakai versi Python yang tidak kompatibel.
-   Perbarui pip dengan `python -m pip install --upgrade pip`.

## 10. Catatan dan Batasan

-   Aplikasi ini merupakan prototype akademik, bukan perangkat restorasi
    arsip profesional.
-   Akurasi deteksi bergantung pada kualitas, karakteristik, dan cakupan
    data training U-Net.
-   Model `best_unet_crop256.keras` dilatih menggunakan input RGB
    berukuran `256 × 256` dan mask biner. Preprocessing saat inferensi
    harus konsisten dengan preprocessing saat training.
-   Pengujian pada 44 pasangan foto autentik menunjukkan bahwa deteksi
    kerusakan pada foto nyata masih memiliki keterbatasan, terutama pada
    goresan tipis atau kerusakan berkontras rendah. Hasil kuantitatif
    dapat berbeda bergantung pada threshold dan data evaluasi.
-   Ground truth pada pengujian foto autentik dibentuk secara
    aproximatif dari perbedaan foto rusak dan foto hasil restorasi
    manual; karena itu, mask referensi tidak selalu merepresentasikan
    kerusakan secara sempurna.
-   Threshold terbaik yang dipilih melalui sweep pada benchmark yang
    sama merupakan hasil kalibrasi pada benchmark tersebut, bukan
    evaluasi independen pada test set terpisah.
-   Inpainting hanya memperbaiki area yang masuk ke dalam mask.
    Kerusakan yang tidak terdeteksi U-Net dapat tetap terlihat pada
    hasil akhir.
-   CLAHE hanya meningkatkan kontras lokal dan tidak menggantikan
    restorasi warna atau rekonstruksi detail yang hilang.

## 11. Teknologi yang Digunakan

-   [Python](https://www.python.org/)
-   [Streamlit](https://streamlit.io/) --- antarmuka aplikasi web.
-   [TensorFlow / Keras](https://www.tensorflow.org/) --- memuat dan
    menjalankan model U-Net.
-   [OpenCV](https://opencv.org/) --- pemrosesan citra, inpainting,
    CLAHE, dan operasi mask.
-   [NumPy](https://numpy.org/) --- manipulasi array citra.
-   [Pillow](https://python-pillow.org/) --- pemrosesan/resizing citra.
-   [Matplotlib](https://matplotlib.org/) --- visualisasi histogram.
