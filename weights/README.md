# Folder Bobot Model (`weights/`)

Taruh file bobot model hasil training dan ekspor ONNX di direktori ini agar otomatis terbaca oleh aplikasi demo (`app/main.py`) dan modul inferensi (`src/inference.py`):

- **`hybrid_4ch.onnx`** *(utama)* — Model `ResFreqAttnUNet` 4-Channel (`[R, G, B, Prior_PCD]`, `~101,75 MB`, opset 18).
- **`dl_3ch.onnx`** *(pembanding)* — Model `ResFreqAttnUNet` 3-Channel (`[R, G, B]`).
- **`vanilla_unet_3ch.pth` / `.onnx`** *(pembanding baseline)* — Hasil training 12 epoch dari `notebooks/02_model_comparison_and_onnx_export.ipynb`.
- **Checkpoint PyTorch (`.pth` / `.pt`)** untuk arsitektur di `src/models.py` serta bobot resmi `FSENet` (`CXH-Research/DocShadow-SD7K`) bila dijalankan secara lokal.

> **Catatan:** Apabila `weights/hybrid_4ch.onnx` belum diletakkan di folder ini, aplikasi web tetap dapat berjalan normal menggunakan *fallback* `PCD Klasik Murni` sehingga seluruh antarmuka web, *Auto-Crop*, dan ekspor PDF tetap bisa diuji kapan saja.
