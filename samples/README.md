# Folder Foto Uji Nyata Kelompok (`samples/`)

Taruh **15–20 foto dokumen nyata dari kamera *smartphone* anggota kelompok** di direktori ini beserta transkrip *ground-truth* manualnya untuk evaluasi **Tier C (`CER` & `WER` OCR)** dan uji *end-to-end* `Auto-Crop` + *Shadow Removal*.

## Checklist Variasi Foto yang Disarankan
- Catatan tulisan tangan di kertas bergaris / polos
- Halaman buku cetak / diktat kuliah
- Struk belanja / *invoice* / formulir
- Kertas berwarna atau latar meja yang mirip warna kertas *(uji fallback 4 titik)*
- Dokumen difoto miring (distorsi perspektif) + bayangan tangan/benda pekat

## Format Transkrip Ground-Truth (`samples/ground_truth.json`)
Buat berkas `samples/ground_truth.json` dengan pemetaan nama file foto ke teks *ground truth*-nya (disarankan diketik dan di-*cross-check* oleh dua anggota):

```json
{
  "foto_01_catatan.jpg": "Isi teks dokumen baris demi baris sesuai foto...",
  "foto_02_struk.jpg": "TOKO MAJU JAYA ..."
}
```
