# Sistem Pemindai & Penghilangan Bayangan Citra Dokumen (*Hybrid Prior-Guided Document Shadow Removal*)

> **Mata Kuliah:** `EF234517` — Pengolahan Citra Digital dan Visi Komputer (PCVK)  
> **Program Studi:** Sarjana Teknik Informatika, Institut Teknologi Sepuluh Nopember (ITS)  
> **Tim Pengembang:** **Kelompok 2 - PCVK (T)** (5 Anggota)  
> **Target Luaran:** Aplikasi PCVK Lokal Siap Demo + 3 Notebook Audit Eksperimen + Makalah Ilmiah + Slide Presentasi  
> **Fase Eksekusi:** Rencana Final 7 Hari (*Scope Freeze*, Minggu 16)

---

## Ringkasan Proyek

Proyek ini membangun sistem pemindai dokumen yang menggabungkan **Pengolahan Citra Digital (PCD) Klasik** sebagai penghasil peta informasi pencahayaan (*white-box illumination prior*) dengan **Visi Komputer / Deep Learning (CV)** sebagai penyempurna citra (*refinement*). Peta iluminasi klasik (`Prior PCD`) disuntikkan sebagai **kanal ke-4** pada arsitektur usulan **`ResFreqAttnUNet`** sehingga jaringan berfokus menghapus bayangan dan menjaga ketajaman teks tanpa harus menebak profil pencahayaan global dari nol.

### Ringkasan Capaian Empiris Awal (Baseline yang Sudah Terverifikasi)

| Komponen / Pengujian | Metrik Kunci | Hasil Terukur |
| :--- | :--- | :--- |
| **Hybrid 4-Ch `ResFreqAttnUNet` (`SD7K-test`, `512px`)** | PSNR / SSIM / RMSE LAB | **`32,31 dB`** / **`0,9816`** / **`1,94`** |
| **Hybrid 4-Ch Resolusi Penuh (`50` sampel asli)** | PSNR Full-Res (Aditif) | **`30,27 dB`** *(target peningkatan ke Multiplicative Gain LAB)* |
| **Generalisasi Lintas-Domain (`Kligler's Dataset`, `28` foto)** | PSNR OOD | **`26,48 dB`** *(naik +13,23 dB dari kondisi awal `13,25 dB`)* |
| **Modul Auto-Crop (`78` foto perspektif sintetis SD7K)** | IoU / Sukses ≥ 0,90 / Galat Sudut | **`0,9751`** / **`94,9%`** / **`2,2 px` (`0,14%` diagonal)** |
| **Deployment ONNX 4-Channel (CPU, tanpa CUDA)** | Ukuran / Paritas / Latensi CPU | **`~101,75 MB`** / `max_abs_diff = 1,88e-05` / **`~593,74 ms`** *(termasuk `Prior PCD`)* |

---

## 1. Kesesuaian dengan Tujuan Mata Kuliah PCVK

Rancangan ini disusun untuk memenuhi syarat mata kuliah dalam menerapkan **teknik PCVK di dalam kelas maupun di luar kelas** secara seimbang dan terukur dalam sebuah aplikasi nyata serta makalah ilmiah.

| Kategori | Teknik yang Diterapkan | Peran di Dalam Sistem |
| :--- | :--- | :--- |
| **Teknik Dalam Kelas (PCD Klasik)** | Konversi ruang warna `RGB -> CIELAB & HSV` | Memisahkan kanal luminansi ($L$) dari krominansi ($a, b$) serta memanfaatkan saturasi ($S$) untuk deteksi kertas. |
| | `Gaussian Blur`, `Canny Edge Detection`, `HoughLinesP`, Kontur & `approxPolyDP` | Ekstraksi tepi dokumen, penggabungan kandidat wilayah kertas, dan pencarian 4 titik sudut secara otomatis. |
| | Transformasi Geometri (`Homography` / *4-Point Perspective Transform*) | Meluruskan dokumen miring dari kamera HP menjadi citra datar (*top-down view*). |
| | Transformasi Morfologi (`Opening`, `Closing`, `Black-Top-Hat`) & `Selective Median Filter` | Memisahkan goresan teks gelap dari latar kertas untuk mengestimasi `bg_local` dan `bg_bright` (`Prior PCD`). |
| | *Bicubic / Multiplicative Gain Upsampling* | Mengembalikan koreksi pencahayaan dari resolusi kerja `512x512` ke resolusi asli kamera tanpa mengaburkan huruf. |
| **Teknik Luar Kelas (CV Modern & Deployment)** | **`ResFreqAttnUNet` 4-Channel** (`ResNet34` + `ASPP` + `CBAM` + `High-Frequency Branch`) | Menghapus bayangan halus maupun pekat serta menekan artefak *halo* secara adaptif dipandu `Prior PCD`. |
| | Inferensi Lintas-Platform **`ONNX Runtime`** | Menjalankan model DL secara mandiri di CPU (`~0,59 detik`) maupun GPU tanpa ketergantungan instalasi CUDA saat demo. |
| | **OCR `Tesseract 5 LSTM` (`ind+eng`)** & **Searchable PDF** | Mengukur dampak hilangnya bayangan terhadap keterbacaan teks (`CER`/`WER`) dan mengekspor PDF yang dapat dicari/disalin. |

---

## 2. Arsitektur Sistem *End-to-End* (Pipeline 4 Tahap)

```text
                       [ Input Citra Dokumen (RGB) ]
                  (Upload File / Kamera Webcam / Foto HP)
                                     |
                                     v
  +---------------------------------------------------------------------+
  | Tahap 1 (PCD Opsional): Auto-Crop & Koreksi Perspektif              |
  | - Toggle On/Off (langsung dilewati bila foto sudah ter-crop rapi)   |
  | - Multi-kandidat: Otsu L/S + Canny L + Union (Relative Black-Hat)   |
  |   + HoughLinesP -> Edge-Support Scoring -> Homography Warp          |
  | - Fallback otomatis ke editor 4 titik manual jika confident=False   |
  +----------------------------------+----------------------------------+
                                     |
                                     v
  +---------------------------------------------------------------------+
  | Tahap 2 (PCD Klasik Inti - Kanal ke-4): Generator Prior Iluminasi   |
  | 1. Konversi RGB -> CIELAB (ambil kanal Luminance L)                 |
  | 2. Morphological Closing + Black-Top-Hat Relatif (pemisahan teks)   |
  | 3. Selective Median + Gaussian Smoothing -> estimasi lokal bg_local |
  | 4. Dilasi morfologi proporsional (~80x80 @640px) + Gaussian Blur    |
  |    -> amplop terang global bg_bright                                |
  | 5. Prior_PCD = clip(bg_local / bg_bright, 0, 1)                     |
  +----------------------------------+----------------------------------+
                                     |
                                     | Tensor 4-Channel [R, G, B, Prior_PCD] @512x512
                                     v
  +---------------------------------------------------------------------+
  | Tahap 3 (CV / Deep Learning): ResFreqAttnUNet 4-Ch (ONNX Runtime)   |
  | - Encoder ResNet34 Pretrained + ASPP Bottleneck + Attention CBAM    |
  | - High-Frequency Branch (tepi huruf) + Injeksi Prior pada Input     |
  | - Output residual pencahayaan (3-Ch) -> single-file ONNX (~101,75MB)|
  +----------------------------------+----------------------------------+
                                     |
                                     v
  +---------------------------------------------------------------------+
  | Tahap 4 (Pasca-Pemrosesan, OCR & Ekspor): Full-Res & Searchable PDF |
  | - Upsampling Resolusi Penuh: Uji A/B Additive RGB vs Multiplicative |
  |   Gain LAB (Gain pada kanal L, koreksi aditif halus pada a/b)       |
  | - Ekstraksi teks OCR (Tesseract 5: ind+eng) + metrik latensi        |
  | - Ekspor otomatis Searchable PDF (citra bersih + lapisan teks)      |
  +---------------------------------------------------------------------+
```

### Detail Tiap Tahap

1. **Tahap 1 — Auto-Crop & Koreksi Perspektif Opsional (`src/auto_crop.py`):**
   - Mendukung sakelar **Toggle `On/Off`** (`auto_crop=False` melewati tahap ini jika input sudah rapi, misalnya saat evaluasi SD7K/Kligler).
   - Saat aktif, sistem mengevaluasi kandidat area kertas dari `Otsu L`, `Otsu S`, `Canny L`, `union` (berbasis *relative black-hat* yang tahan bayangan), dan perpotongan garis lurus `HoughLinesP`, lalu memilih kuadrilateral terbaik lewat *edge-support scoring* sebelum melakukan `Homography Warp`.
   - Jika skor keyakinan rendah (`confident == False`, misalnya warna meja mirip kertas atau sisi kertas menempel tepi frame), UI langsung menawarkan penyesuaian **4 titik sudut manual** via kanvas interaktif.

2. **Tahap 2 — PCD Klasik Inti / Generator Kanal ke-4 (`src/classical_prior.py`):**
   - Mengonversi citra ke `CIELAB`, mengambil kanal $L$, memisahkan goresan teks dari latar kertas lewat `Morphological Closing + Black-Top-Hat`, lalu menghitung `bg_local` (`Selective Median + Gaussian Smoothing`) dan `bg_bright` (`Dilasi morfologi + Gaussian Blur`).
   - **Standarisasi Teknis:** Ambang *black-top-hat* diseragamkan ke bentuk relatif $\frac{\text{close}(L) - L}{\text{close}(L) + 1} > \tau$ (konsisten dengan modul auto-crop sehingga tidak gagal di area bayangan pekat) dan ukuran kernel dilasi dibuat proporsional terhadap dimensi citra (acuan `80x80` pada `640px`).
   - Menghasilkan peta prior ternormalisasi $\text{Prior\_PCD} = \text{clip}(\text{bg\_local} / \text{bg\_bright}, 0, 1)$ yang invarian terhadap perubahan eksposur global dan digabung menjadi tensor `[R, G, B, Prior_PCD]`.

3. **Tahap 3 — Deep Learning Refinement (`ResFreqAttnUNet` 4-Ch -> ONNX):**
   - **`ResFreqAttnUNet`** diposisikan secara eksplisit dan jujur sebagai **arsitektur usulan (*proposed custom modular architecture*)** — hasil sintesis blok standar teruji (`ResNet34` + `ASPP` + `CBAM` + `High-Frequency Branch`) yang mengadaptasi konsep pemisahan frekuensi `FSENet`, pemandu latar `BGShadowNet`, dan arsitektur satu-tahap dengan atensi multi-skala `DDSR-Net` ke dalam satu model CNN ringan yang cepat di CPU melalui ONNX (`~101,75 MB`, opset 18, `~593,74 ms` CPU sudah termasuk `Prior PCD`).
   - Modifikasi `3 -> 4` kanal hanya dilakukan pada konvolusi pintu masuk *feature extractor*; jalur rekonstruksi/residual tetap `RGB (3-Ch)`.

4. **Tahap 4 — Pasca-Pemrosesan Resolusi Penuh, OCR, & Searchable PDF:**
   - **Peningkatan Tanpa Retraining (Uji A/B pada `50` sampel resolusi penuh):** Membandingkan baseline *Bicubic Additive Residual* (`30,27 dB`) melawan **Multiplicative Gain Upsampling di ruang CIELAB** — menerapkan rasio penguatan (*gain*) multiplikatif pada kanal luminansi $L$ agar kontras teks di area bayangan tidak memudar, serta koreksi aditif berfrekuensi rendah pada kanal krominansi $(a, b)$.
   - **OCR & Searchable PDF:** Menjalankan `pytesseract` (`ind+eng`) untuk pratinjau hasil ekstraksi teks di aplikasi serta menghasilkan berkas **Searchable PDF** (`image_to_pdf_or_hocr`) berisi citra bebas bayangan resolusi penuh dengan lapisan teks yang dapat dicari dan disalin.

---

## 3. Dataset, Anti-Leakage, & Strategi Evaluasi *Decoupled*

### 3.1 Komposisi Dataset

| Dataset | Jumlah & Pembagian | Peran |
| :--- | :--- | :--- |
| **DocShadow-SD7K** *(Utama)* | `5.944` train / `534` valid / `760` test | Pelatihan dan evaluasi kuantitatif utama. Split `train/valid` dikelompokkan berdasarkan tanda tangan target unik (`file_size_CRC`, `379` grup dokumen: `349` train, `30` valid, `seed=42`) di `sd7k_dataset.py` agar varian bayangan dari halaman yang sama tidak bocor antar split. |
| **Audit `SD7K-test` Resmi vs Clean** | `760` citra resmi + subset *clean* | Pemeriksaan pada `notebookfc318bd29a.ipynb` mendeteksi adanya indikasi overlap target pada split `test` bawaan resmi SD7K terhadap `train`. Agar transparan secara ilmiah, makalah melaporkan **dua angka**: `SD7K-test Resmi (760)` dan **`SD7K-test Clean`** (setelah menyisihkan sampel yang targetnya identik/near-duplicate dengan `train`). |
| **Kligler's Dataset** *(Lintas-Domain)* | `28` citra uji | Uji generalisasi *out-of-distribution (OOD)* pada foto dengan karakteristik pencahayaan dan kertas berbeda. |
| **Foto Nyata Kamera HP Kelompok** | `15–20` foto + transkrip GT manual | Koleksi foto anggota kelompok (catatan tulisan tangan, buku cetak, struk, formulir, kertas berwarna, posisi miring di meja) untuk uji *end-to-end*, *fallback* 4 titik, dan metrik `CER`/`WER`. |

#### Bukti Empiris Pemilihan Dataset Latih (SD7K vs Kligler)

| Bahan Belajar Model (Training) | Hasil di `SD7K-test` (`760` foto) | Hasil di `Kligler` (`28` foto) | Kesimpulan |
| :--- | :---: | :---: | :--- |
| Input Asli (Belum Diproses) | `16,02 dB` | `13,25 dB` | Kondisi awal berbayangan |
| Dilatih di **Kligler** (`~272` foto) | `21,17 dB` | `30,18 dB` | *Overfit* ke gaya Kligler, anjlok di foto baru |
| **Dilatih di SD7K (Hybrid 4-Ch)** | **`32,31 dB`** | **`26,48 dB`** | **Akurat di SD7K dan tergeneralisasi kuat (`+13,23 dB`) di Kligler** |

---

### 3.2 Solusi Kendala SD7K: Protokol Evaluasi *Decoupled* (3 Tingkat)

Karena **DocShadow-SD7K** dan **Kligler** berisi pasangan citra yang sudah *ter-crop* rapi dan sejajar (*pixel-aligned*) tanpa latar meja maupun distorsi perspektif, evaluasi dipisahkan ke dalam tiga tingkat yang saling melengkapi:

- **Tier A — Kualitas Restorasi Piksel (`Auto-Crop = OFF`):**
  - Data: `SD7K-test` (versi **Resmi** & **Clean**) serta `Kligler (28)`.
  - Metrik: `PSNR`, `SSIM`, `RMSE LAB`, `RMSE Shadow / Non-Shadow / All` (memakai pseudo-mask deterministik yang disimpan ke disk agar identik untuk semua metode), serta latensi CPU/GPU.
- **Tier B — Ketepatan Geometri (`Auto-Crop = ON`):**
  - Data: `78` foto perspektif sintetis yang dibentuk dari sampel `SD7K-test` di atas latar meja beragam (`wood`, `fabric`, `gray`) + foto HP miring dari anggota.
  - Metrik: `IoU` poligon, rasio sukses `IoU >= 0,90`, median galat sudut (`px` dan `% diagonal`), serta kalibrasi `confident` (*false-confident rate*).
  - *Status saat ini (notebook `notebookfc318bd29a.ipynb`):* **IoU rata-rata `0,9751`**, **`94,9%` sukses (`IoU >= 0,90`)**, median galat sudut **`2,2 px` (`0,14%` diagonal)**.
- **Tier C — Evaluasi *End-to-End* & Keterbacaan Teks (`Auto-Crop = ON/OFF`):**
  - Data: `15–20` foto kamera HP anggota beserta transkrip *ground truth* manual.
  - Metrik: **`CER` & `WER`** (`jiwer`) membandingkan `Input Asli`, **`Input + Tesseract Sauvola` (kontrol binarisasi adaptif)**, `PCD Klasik`, `DL 3-Ch`, dan `Hybrid 4-Ch`, serta total latensi pemrosesan.

---

## 4. Metodologi Seleksi Model (Tangga Ablasi Terkontrol 5-Metode)

Untuk menjawab secara ketat *"mengapa model `.onnx` akhir ini yang dipilih"* dalam batas waktu eksekusi **1 minggu**, seleksi model disusun sebagai **tangga ablasi terkontrol (*controlled ablation ladder*)** yang mengisolasi satu komponen di setiap langkah:

| # | Metode Pembanding | Peran Ilmiah dalam Tangga Seleksi | Sumber Bobot / Training | Status |
|:-:|:--|:--|:--|:--|
| 1 | **PCD Klasik Murni** *(Imahayashi-style)* | Baseline non-DL: menguji batas metode morfologi murni dan membuktikan munculnya *halo*/pergeseran warna di gambar gelap. | Tanpa training | **Selesai** |
| 2 | **Vanilla U-Net (3-Ch)** | Baseline DL standar: menjawab *"apakah U-Net polos sudah cukup?"* dan membuktikan kontribusi blok `ResNet34 + ASPP + CBAM + High-Freq`. | **1 run training baru** (12 epoch di Kaggle GPU, protokol identik) | *Pending* (Hari 1–2) |
| 3 | **`ResFreqAttnUNet` (3-Ch)** | Mengisolasi desain arsitektur usulan tanpa masukan `Prior PCD`. | Training 12 epoch SD7K (`fp32 + TF32`) | **Selesai** *(perlu evaluasi di Kligler 28)* |
| 4 | **`Hybrid Prior-Guided ResFreqAttnUNet` (4-Ch)** | **Kandidat Utama:** mengisolasi kontribusi nyata kanal `Prior PCD` pada arsitektur, split, dan epoch yang identik dengan #3. | Training 12 epoch SD7K (`fp32 + TF32`) | **Selesai** |
| 5 | **Official `FSENet` (ICCV 2023)** | Pembanding SOTA eksternal (pembuat dataset SD7K) untuk mengukur posisi akurasi vs kecepatan CPU & kelayakan `.onnx`. | **Inference-only** bobot resmi `CXH-Research/DocShadow-SD7K` | *Pending* (Hari 1–2) |

> **Catatan *Scope Freeze* & Rigor Statistik:**
> - **Pembatasan Ruang Lingkup (1 Minggu):** `BGShadowNet` (2-tahap, CVPR 2023) dan `DDSR-Net` (belum memiliki kode resmi, MIR 2025) diposisikan sebagai landasan konseptual pada **Tinjauan Pustaka (*Related Work*)**, bukan dilatih ulang dari nol agar jadwal integrasi aplikasi, makalah, dan PPT tetap aman.
> - **Uji Signifikansi:** Selisih antar metode (khususnya `3-Ch` vs `Hybrid 4-Ch`) akan diuji per citra pada `SD7K-test` menggunakan uji **Wilcoxon signed-rank** beserta **Bootstrap 95% Confidence Interval**.

### Rekapitulasi Benchmark Sementara (`760` Citra `SD7K-test` @512px)

| Skenario | PSNR (dB) ↑ | SSIM ↑ | RMSE LAB ↓ | Shadow RMSE ↓ | CPU ONNX (ms) ↓ | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Input Asli | `16,02` | `0,8911` | `10,74` | — | — | Selesai |
| 1. PCD Klasik Murni | `19,76` | `0,9075` | `7,99` | *Pending* | `46,67` | Selesai (Shadow RMSE menyusul) |
| 2. Vanilla U-Net (3-Ch) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | **Jadwal Hari 1–2** |
| 3. `ResFreqAttnUNet` (3-Ch) | `32,15` | `0,9815` | `1,94` | `6,90` | `562,93` | Selesai (tambah Kligler 28) |
| **4. Hybrid `ResFreqAttnUNet` (4-Ch)** | **`32,31`** | **`0,9816`** | **`1,94`** | **`6,75`** | **`593,74`** | **Selesai (Kandidat Utama)** |
| 5. Official `FSENet` *(Inference-Only)* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | **Jadwal Hari 1–2** |

*(Tabel di atas akan dilengkapi juga dengan kolom `SD7K-test Clean`, `Kligler (28)`, dan `Full-Res A/B Upsampling` pada Hari 3–4.)*

---

## 5. Rancangan Aplikasi PCVK Lokal Siap Demo

Untuk menghindari risiko kegagalan server jarak jauh, batasan memori, maupun persyaratan sertifikat HTTPS kamera pada hari demo, aplikasi dijalankan **secara lokal** menggunakan arsitektur **Web App Lokal (`FastAPI` + `HTML5 Canvas / Vanilla JS`)** di `http://localhost:8000` *(alternatif desktop `PySide6` opsional apabila diputuskan demikian oleh tim)*.

### Fitur Utama Antarmuka Demo

1. **Input Fleksibel:** Unggah foto dari file (`JPG`/`PNG`) atau ambil langsung dari kamera/webcam melalui browser (`http://localhost` mengizinkan `getUserMedia` tanpa HTTPS).
2. **Sakelar `Auto-Crop On/Off` + Editor 4 Titik Sudut:** Menampilkan kotak deteksi otomatis pada HTML5 `<canvas>`; bila `confident == False` atau pengguna ingin koreksi, keempat titik sudut (`TL, TR, BR, BL`) dapat digeser langsung.
3. **Panel Transparansi PCD & CV:**
   - Visualisasi peta **`Prior PCD`** (membuktikan peran modul PCD klasik secara visual saat presentasi).
   - Slider **Before / After** + fitur **Zoom 1:1** untuk memeriksa ketajaman teks pada resolusi penuh.
4. **Panel Evaluasi Hilir:** Pratinjau teks hasil **OCR (`Tesseract 5`)**, rincian **latensi per tahap** (Auto-Crop, Prior PCD, ONNX Inference, Upsampling, OCR), serta tombol unduh **Searchable PDF**.

---

## 6. Struktur Repositori Target, 3 Notebook Audit, & Kontrak Antarmodul

### 6.1 Struktur Direktori Repositori

File bertanda **`[Ada]`** sudah tersedia di repositori saat ini; sisanya merupakan target kelengkapan integrasi minggu final:

```text
FP_PCVK/
├── Rencana_Kerja_Kelompok_FP_PCVK.md   [Ada] Dokumen rencana awal & benchmark awal
├── sd7k_dataset.py                     [Ada] Split anti-leakage (size_CRC), cache 640px, Dataset 4-Ch
├── notebookfc318bd29a.ipynb            [Ada] Notebook Anggota 1 (validasi dataset, auto-crop, sintetis)
├── README.md                           [Ada] Blueprint final eksekusi FP (dokumen ini)
│
├── notebooks/                          [Target Audit Dosen]
│   ├── 01_dataset_split_and_autocrop.ipynb
│   ├── 02_model_comparison_and_onnx_export.ipynb
│   └── 03_upsampling_and_ocr_evaluation.ipynb
│
├── src/                                [Target Modul Produksi]
│   ├── auto_crop.py                    # Ekstraksi fungsi scan_document() dari notebookfc318bd29a.ipynb
│   ├── classical_prior.py              # compute_illumination_prior() & compute_pseudo_shadow_mask()
│   ├── models.py                       # Definisi VanillaUNet & ResFreqAttnUNet (3-Ch / 4-Ch)
│   ├── inference.py                    # Runner ONNX Runtime 4-Ch
│   ├── upsampling.py                   # Additive Residual vs Multiplicative Gain (LAB)
│   └── ocr_pdf.py                      # Tesseract 5 (CER/WER jiwer + ekspor Searchable PDF)
│
├── app/                                [Target Aplikasi Demo Lokal]
│   ├── main.py                         # Backend FastAPI (endpoints /process, /ocr, /export-pdf)
│   └── static/                         # Frontend HTML5 Canvas (drag 4 sudut, slider, zoom 1:1)
│
├── weights/                            # Model .onnx hasil seleksi & checkpoint (gitignored jika besar)
├── samples/                            # 15-20 foto HP nyata kelompok + transkrip ground-truth OCR
└── docs/                               # Draf makalah ilmiah, grafik ablasi, & slide PPT
```

### 6.2 Paket 3 Notebook Audit untuk Dosen

1. **`notebooks/01_dataset_split_and_autocrop.ipynb`** *(dirapikan dari `notebookfc318bd29a.ipynb`)*  
   Memuat validasi triplet SD7K, pembuktian split anti-leakage `train/valid` (`30` grup target), audit overlap `SD7K-test Resmi vs Clean`, serta evaluasi modul *Auto-Crop* dan *Homography Warp* (`78` citra perspektif sintetis).
2. **`notebooks/02_model_comparison_and_onnx_export.ipynb`** *(inti jawaban seleksi model)*  
   Menjalankan dan membandingkan **5 metode pembanding** (`PCD Klasik`, `Vanilla U-Net`, `ResFreqAttnUNet 3-Ch`, `Hybrid 4-Ch`, dan `Official FSENet inference-only`) pada split yang sama, menampilkan perbandingan visual (*crop zoom* teks & area halo), uji statistik Wilcoxon, benchmark latensi, serta proses ekspor ke **`.onnx`** dan uji paritas numerik terhadap PyTorch.
3. **`notebooks/03_upsampling_and_ocr_evaluation.ipynb`** *(evaluasi resolusi penuh & aplikasi)*  
   Menampilkan uji A/B pasca-pemrosesan (*Additive RGB* vs *Multiplicative Gain LAB*) pada `50` sampel resolusi penuh dan evaluasi `CER`/`WER` pada `15–20` foto kamera HP nyata (termasuk kontrol `Input + Tesseract Sauvola`).

### 6.3 Kontrak Antarmuka Antarmodul (`src/`)

Agar kelima anggota dapat bekerja paralel tanpa konflik integrasi:

```python
# 1. src/auto_crop.py
def scan_document(
    img_rgb: np.ndarray,
    auto_crop: bool = True,
    manual_pts: list[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, dict]:
    """Mengembalikan (warped_rgb, info) dengan info memuat 'corners' dan 'confident'."""

# 2. src/classical_prior.py
def compute_illumination_prior(img_rgb: np.ndarray, ref_size: int = 640) -> np.ndarray:
    """Mengembalikan peta Prior_PCD float32 (H, W) dalam rentang [0, 1]."""

# 3. src/inference.py
class ShadowRemovalONNX:
    def predict_512(self, img_rgb_512: np.ndarray, prior_512: np.ndarray) -> np.ndarray:
        """Menjalankan inferensi ONNX 4-Ch [R,G,B,Prior_PCD] -> keluaran RGB 512x512 [0,1]."""

# 4. src/upsampling.py
def upsample_full_res(
    img_full_rgb: np.ndarray,
    img_512_rgb: np.ndarray,
    pred_512_rgb: np.ndarray,
    mode: str = "gain_lab",  # "additive_rgb" | "gain_lab"
) -> np.ndarray:
    """Mengembalikan citra bebas bayangan pada resolusi asli kamera."""

# 5. src/ocr_pdf.py
def evaluate_ocr_and_pdf(img_rgb: np.ndarray, lang: str = "ind+eng") -> dict:
    """Mengembalikan {'text': str, 'pdf_bytes': bytes, 'latency_ms': float}."""
```

---

## 7. Pembagian Kerja 5 Anggota & Jadwal Eksekusi 7 Hari

### 7.1 Pembagian Peran Tim

| Anggota | Fokus Kode & Eksperimen (Hari 1–4) | Kontribusi Makalah & PPT (Hari 5–6) |
| :--- | :--- | :--- |
| **Anggota 1** | Ekstrak `src/auto_crop.py` dari `notebookfc318bd29a.ipynb`; rapikan `01_dataset_split_and_autocrop.ipynb`; koordinasi pengumpulan `15–20` foto HP nyata + transkrip GT. | Bagian Dataset, Anti-Leakage, & Evaluasi Geometri Auto-Crop (`IoU`, galat sudut, contoh *fallback*). |
| **Anggota 2** | Commit `src/classical_prior.py` (standarisasi *relative black-top-hat* & skala kernel) + `src/upsampling.py`; jalankan uji A/B *Additive RGB* vs *Multiplicative Gain LAB* di `50` sampel full-res. | Bagian Metodologi PCD Klasik, diagram alur `Prior PCD`, & hasil uji A/B Upsampling resolusi penuh. |
| **Anggota 3** | Latih `Vanilla U-Net` (12 epoch), jalankan inferensi `Official FSENet`, evaluasi `3-Ch` di `Kligler (28)`, audit `SD7K-test Clean`, uji Wilcoxon, & susun `02_model_comparison_and_onnx_export.ipynb`. | Bagian Arsitektur `ResFreqAttnUNet`, Tabel Seleksi 5-Metode, & Uji Statistik / Generalisasi. |
| **Anggota 4** | Bangun aplikasi demo lokal (`app/main.py` FastAPI + `app/static/` HTML5 Canvas): upload/webcam, toggle auto-crop + drag 4 titik, peta `Prior PCD`, slider Before/After, zoom 1:1, & unduh PDF. | Bagian Arsitektur Aplikasi Sistem, rincian latensi per tahap, & persiapan skenario *live demo*. |
| **Anggota 5** | Bangun `src/ocr_pdf.py` (`pytesseract` + `jiwer`) & `03_upsampling_and_ocr_evaluation.ipynb`; uji `CER`/`WER` 15–20 foto HP (+ kontrol Sauvola); **Lead penyusunan Makalah Ilmiah & Slide PPT**. | Pengeditan akhir Makalah Ilmiah (Abstrak, Pendahuluan, Hasil OCR, Kesimpulan) & Slide Presentasi. |

### 7.2 Milestone Harian (7 Hari Menuju Demo)

- **Hari 1:** Satukan aset kode yang sudah ada (`classical_prior.py`, `models.py`, bobot `.onnx`) ke repo; mulai training `Vanilla U-Net` & setup `FSENet` *inference-only*; seluruh anggota menyetor 3–4 foto HP + transkrip teks ke `samples/`.
- **Hari 2:** Selesaikan `02_model_comparison_and_onnx_export.ipynb`; ekstrak `src/auto_crop.py`; kerangka Web App `FastAPI` + kanvas 4 titik sudah bisa menerima gambar.
- **Hari 3:** Kunci angka evaluasi **Tier A** (`SD7K Resmi & Clean`, `Kligler 3-Ch/4-Ch`, `Shadow/Non-Shadow RMSE`, `Wilcoxon`) dan uji A/B **Upsampling** (`50` sampel full-res).
- **Hari 4:** Selesaikan `03_upsampling_and_ocr_evaluation.ipynb` (`CER`/`WER` + kontrol Sauvola); integrasi penuh `Auto-Crop -> Prior PCD -> ONNX -> Gain Upsampling -> OCR & Searchable PDF` di aplikasi lokal.
- **Hari 5 (Code Freeze):** Pembekuan kode aplikasi & angka eksperimen; seluruh tim fokus menyusun **Makalah Ilmiah** dan mengekspor gambar perbandingan visual.
- **Hari 6:** Finalisasi **Makalah Ilmiah** & penyusunan **Slide PPT** (12–15 slide padat: Masalah → Pipeline PCD+CV → Tangga Seleksi 5-Model → Hasil Kuantitatif/OCR → Live Demo).
- **Hari 7:** **Gladi Bersih Demo** (siapkan 3 foto cadangan lokal: dokumen datar, dokumen miring di meja bertekstur, dan dokumen bayangan tangan pekat) & pengumpulan luaran.

---

## 8. Instalasi & Cara Menjalankan (Panduan Singkat)

### 8.1 Prasyarat Lingkungan

- **Python:** `3.11+`
- **Tesseract OCR Engine (untuk OCR & Searchable PDF):**
  - Pada Windows, pasang *installer* Tesseract 5 dan pastikan opsi bahasa **Indonesian (`ind`)** dan **English (`eng`)** dicentang, lalu tambahkan direktori instalasi (mis. `C:\Program Files\Tesseract-OCR`) ke `PATH`.

### 8.2 Instalasi Dependensi Python

```powershell
# Buat & aktifkan virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Dependensi utama aplikasi, PCD, inferensi ONNX, OCR, & evaluasi
pip install opencv-python numpy pillow scikit-image scipy onnxruntime fastapi uvicorn python-multipart pytesseract jiwer matplotlib pandas

# Opsional (khusus training / notebook pembanding PyTorch di GPU)
pip install torch torchvision
```

### 8.3 Menjalankan Aplikasi & Skrip Evaluasi *(Setelah Modul `app/` & `src/` Disatukan)*

```powershell
# Menjalankan Web App Demo Lokal (akses di http://localhost:8000)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# Atau cukup jalankan langsung:
python app/main.py
```

---

## 9. Referensi Ilmiah

### A. Referensi Utama Domain *Document Shadow Removal*
1. **Imahayashi et al. (*Optical Review* / Springer, 2023):** *Shadow removal from document image based on background estimation employing selective median filter and black-top-hat transform* — Landasan modul **PCD Klasik (`Prior PCD`)**. DOI: `10.1007/s10043-023-00806-y`.
2. **Li et al. (*ICCV*, 2023):** *High-Resolution Document Shadow Removal via A Large-Scale Real-World Dataset and A Frequency-Aware Shadow Erasing Net* (**FSENet** & Dataset **SD7K**) — Sumber dataset utama, konsep *High-Frequency Branch*, dan pembanding SOTA eksternal. arXiv: `2308.14221` | GitHub: `https://github.com/CXH-Research/DocShadow-SD7K`.
3. **Zhang et al. (*CVPR*, 2023):** *Document Image Shadow Removal Guided by Color-Aware Background* (**BGShadowNet**) — Landasan konseptual pendekatan *Background / Prior-Guided*. DOI: `10.1109/CVPR52729.2023.00181`.
4. **Wang et al. (*Machine Intelligence Research* / Springer, 2025):** *DDSR-Net: Direct Document Shadow Removal Leveraging Multi-scale Attention* — Landasan konseptual *Direct Shadow Removal* 1-tahap dengan *Multi-Scale Channel & Spatial Attention*. DOI: `10.1007/s11633-024-1522-4`.

### B. Referensi Blok Arsitektur Penyusun Model
5. **Ronneberger et al. (*MICCAI*, 2015):** *U-Net: Convolutional Networks for Biomedical Image Segmentation* — Arsitektur baseline `Vanilla U-Net` & struktur encoder-decoder.
6. **He et al. (*CVPR*, 2016):** *Deep Residual Learning for Image Recognition* — Backbone encoder `ResNet-34` & pembelajaran residual.
7. **Chen et al. (*IEEE TPAMI*, 2018):** *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation* — Modul bottleneck multi-skala `ASPP`.
8. **Woo et al. (*ECCV*, 2018):** *CBAM: Convolutional Block Attention Module* — Mekanisme atensi *Channel & Spatial* pada `ResFreqAttnUNet`.
