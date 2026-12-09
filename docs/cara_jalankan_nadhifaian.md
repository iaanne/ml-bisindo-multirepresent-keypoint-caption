# Cara menjalankan percobaan Nadhifa dan Ian

Notebook yang dipakai adalah `notebooks/nadhifaian.ipynb`. Notebook ini tetap
berada di dalam proyek `ml-bisindo-multimodal-keypoint-caption` yang sama.
Fungsi, skrip, dan modelnya memakai `src/`, `scripts/`, dan `configs/` yang sama
dengan `benchmark_bisindo.ipynb`.

## Ringkasan percobaan

| Peran | Sumber data | Jumlah |
| --- | --- | --- |
| Latih | Semua video Nadhifa | 516 |
| Validasi | Satu video per huruf dari Nadhifa | 26 |
| Uji | Video Ian berstatus `terpilih` | 260 |

Model yang dilatih ada enam, yaitu `bilstm_ctc`, `stark`, `slgtformer`,
`cnn_bilstm`, `r3d_18`, dan `video_swin`. Seed awal yang dipakai adalah `42`.

Manifest adalah berkas CSV yang berisi daftar video beserta kelas dan asalnya.
Cache adalah hasil ekstraksi yang disimpan supaya tidak perlu membaca ulang
video setiap kali latih.

## Prasyarat

Jalankan semua perintah dari folder utama proyek:

```bash
cd /home/archian/Kuliah/Semester5/ML/Projek/ml-bisindo-multimodal-keypoint-caption
```

Pastikan hal berikut sudah ada.

- Python virtual environment `.venv-fast/bin/python`.
- Video Nadhifa di dalam folder `dataset_bisindo/nadhifa/`. Notebook akan
  membaca file `.mp4` langsung dari folder `drive-download-*` yang sudah
  diekstrak, jadi zip tidak perlu dibuka manual.
- Video Ian di `dataset_bisindo/raw_videos_fixed/` dan berkas
  `dataset_bisindo/annotations_fixed.csv`.

## Cara menjalankan dengan Jupyter

```bash
.venv-fast/bin/python -m jupyter lab
```

Buka `notebooks/nadhifaian.ipynb`, lalu pilih **Kernel**, **Restart Kernel and
Run All Cells**. Jalankan dari sel paling atas karena setiap sel bergantung
pada hasil sel sebelumnya.

Ekstraksi keypoint dan frame memakan waktu beberapa menit. Latih keenam model
juga memakan waktu lama, terutama `video_swin`.

## Cara menjalankan tanpa antarmuka

Perintah ini menjalankan seluruh notebook dan menyimpan salinan hasil eksekusi
sebagai `notebooks/nadhifaian.executed.ipynb`.

```bash
.venv-fast/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute \
  --ExecutePreprocessor.timeout=-1 \
  notebooks/nadhifaian.ipynb \
  --output nadhifaian.executed.ipynb
```

Flag `timeout=-1` menghapus batas waktu tiap sel supaya proses latih tidak
terputus.

## Berkas yang dibuat notebook

| Berkas | Isi |
| --- | --- |
| `configs/data_nadhifaian.yaml` | Konfigurasi jalur khusus percobaan ini |
| `dataset_bisindo/nadhifa_staged/` | Tautan ke video Nadhifa, dikelompokkan per huruf |
| `data/manifest_nadhifaian.csv` | Daftar 776 video, Nadhifa dan Ian |
| `data/quality_report_nadhifaian.csv` | Tingkat deteksi tangan dari MediaPipe |
| `data/cache/keypoints_nadhifaian/` | Fitur keypoint untuk tiga model pertama |
| `data/cache/frames_nadhifaian/` | Frame untuk tiga model terakhir |
| `data/splits_nadhifaian/person/seed_42.json` | Pembagian latih, validasi, dan uji |
| `results_nadhifaian/<model>/person/seed_42/summary.json` | Metrik akhir per model |

Symlink adalah tautan yang menunjuk ke berkas asli tanpa menyalin isinya.
Kalau folder `dataset_bisindo/nadhifa/` dipindahkan, jalankan ulang sel nomor 2
supaya tautannya diperbarui.

Semua berkas di atas memakai nama sendiri, jadi hasil percobaan Ian lama di
`results/` dan `data/splits/` tidak tertimpa. Notebook lama
`benchmark_bisindo.ipynb` tetap bisa dipakai seperti sebelumnya.

## Mengubah percobaan

Untuk memakai seed lain, ubah daftar `seeds` di sel pembagian data dan nilai
`seed` di sel latih. Keduanya harus sama.

Untuk mencoba Nadhifa dan Ian sebagai satu data latih, ubah sel pembagian data
supaya `train` mengambil semua baris manifest, lalu siapkan data uji dari
sumber lain. Struktur lainnya tidak perlu diubah.

## Catatan data

Huruf Y pada Nadhifa hanya memiliki 16 video, nomor 021 sampai 036. Huruf lain
memiliki 20 video, nomor 021 sampai 040. Nomor Ian mulai dari 041, jadi tidak
ada bentrok penamaan pada cache.
