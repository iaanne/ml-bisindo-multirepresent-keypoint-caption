# BISINDO Multi-Representasi — Keypoint + Caption

Repository ini berisi notebook preprocessing, training, evaluasi LOSO, dan artefak hasil preprocessing untuk dataset BISINDO. Fokus utamanya adalah kombinasi representasi **raw frame** dan **keypoint dua tangan**, dengan dukungan training enam model dan evaluasi Leave-One-Subject-Out (LOSO).

## Ringkasan

| Item | Nilai |
|---|---:|
| Kelas | 46 |
| Video valid | 3.614 |
| Subjek | Ian, Kayla, Nadhifa, Trisha |
| Frame total | 86.018 |
| Representasi | Raw frame 224×224 + keypoint 126 dimensi |
| Evaluasi | LOSO, default `FOLD=0` |

Distribusi video per subjek:

| Subjek | Video valid |
|---|---:|
| Ian | 857 |
| Kayla | 918 |
| Nadhifa | 920 |
| Trisha | 919 |

## Struktur repository

Repo GitHub hanya menyimpan notebook dan dokumentasi. Folder dataset besar **tidak di-commit** ke GitHub.

```text
ml-bisindo-multirepresent-keypoint-caption/
├── README.md
├── .gitignore
└── bisindo_hybrid_fixed.ipynb
```

Folder `upload_bisindo/` di-ignore dan harus diunduh terpisah dari Google Drive. Setelah diekstrak, strukturnya menjadi:

```text
upload_bisindo/
└── bisindo-processed/
    ├── frames.zip
    ├── keypoints.zip
    ├── bboxes.zip
    ├── dataset.csv
    ├── videos_qc.csv
    ├── excluded_videos.csv
    ├── label_map.json
    ├── qc_summary.json
    ├── preprocess_status.csv
    ├── deployment_src.zip
    └── manifest.json
```

## Notebook utama

File:

```text
bisindo_hybrid_fixed.ipynb
```

Notebook memakai satu flag utama:

```python
MODE = 'local'   # 'local' | 'kaggle'
```

### Mode lokal

Digunakan untuk:

- Section 1: setup dan konfigurasi
- Section 2: QC video
- Section 3: preprocessing
- Section 4: build upload package

Output lokal penting:

```text
data/dataset.csv
data/label_map.json
data/frames/
data/keypoints/
data/bboxes/
upload_bisindo/bisindo-processed/
```

### Mode Kaggle

Digunakan untuk:

- Section 5: verifikasi dataset
- Section 6: load dataset dan label map
- Section 7: LOSO split, Dataset, dan DataLoader
- Section 8: helper training, checkpoint, class weight
- Section 8b: opsional, load checkpoint dari sesi lain
- Section 9–14: training 6 model
- Section 15: evaluasi dan perbandingan
- Section 16: error analysis dan fusion
- Section 17: export deploy bundle

## Artefak dataset

Folder:

```text
upload_bisindo/bisindo-processed/
```

berisi artefak hasil preprocessing, bukan video mentah.

| File | Deskripsi |
|---|---|
| `frames.zip` | Frame RGB 224×224, satu folder per kelas |
| `keypoints.zip` | Keypoint MediaPipe 126 dimensi per frame |
| `bboxes.zip` | Bounding box tangan per video |
| `dataset.csv` | Manifest frame, keypoint, bbox, label, dan metadata video |
| `videos_qc.csv` | Metadata QC seluruh video |
| `excluded_videos.csv` | Daftar video yang dibuang beserta alasannya |
| `label_map.json` | Pemetaan label ke index, sudah di-freeze |
| `qc_summary.json` | Ringkasan hasil QC |
| `preprocess_status.csv` | Status preprocessing per video |
| `deployment_src.zip` | Source code arsitektur dan utilitas inference |
| `manifest.json` | Daftar artefak package |

## Format `dataset.csv`

Kolom:

```text
video_id,frame_index,frame_path,keypoint_path,bbox_path,label,kategori,subjek,take,mirror
```

Contoh:

```csv
A_Ian_041,0,frames/A/A_Ian_041_f000.jpg,keypoints/A/A_Ian_041_f000.npy,bboxes/A/A_Ian_041_bbox.npy,A,abjad,ian,041,0
```

Catatan:

- Path bersifat relatif terhadap folder `data/` setelah diekstrak di Kaggle.
- `mirror` bernilai `0` atau `1`.
- Jumlah frame tiap video bisa berbeda. Notebook melakukan sampling/padding ke `MAX_FRAMES=16`.

## Format keypoint

Satu file `.npy` berisi 126 nilai:

```text
2 tangan × 21 joint × 3 koordinat
```

Jika hanya satu tangan yang terdeteksi, slot tangan lainnya berisi nol.

Koordinat dinormalisasi terhadap:

- anchor: wrist / joint 0
- scale: jarak wrist ke middle finger MCP / joint 9

## Catatan preprocessing penting

- Video Ian memiliki metadata orientasi `rotation=180`.
- Frame Ian pada artefak final sudah dikoreksi pasca-preprocessing sehingga orientasinya selaras dengan subjek lain.
- Koreksi rotasi tidak mengubah flag `mirror`.
- Hand crop memakai `bboxes/*.npy` saat training.
- Fallback hand crop: bbox frame sebelumnya, lalu center crop.
- Augmentasi frame: color jitter, blur, grayscale.
- Augmentasi keypoint: noise dan joint dropout.
- Tidak memakai flip horizontal, rotasi acak, atau crop acak karena dapat mengubah makna gestur.
- Package upload tidak menyimpan `raw_video/` atau folder `_tmp_*`.

## Split LOSO

Default:

```text
FOLD = 0
test  = Ian
train = Kayla + Nadhifa + Trisha
val   = 15% stratified dari train pool
```

Ganti `FOLD` untuk subjek lain.

## Model

| Nama | Representasi |
|---|---|
| `3DCNN` | Raw frame |
| `CNN_BiLSTM` | Raw frame |
| `VideoSwin` | Raw frame |
| `BiLSTM_CTC` | Keypoint |
| `STARK` | Keypoint |
| `SLGTformer` | Keypoint |

`deployment_src.zip` berisi `model_arch.py` dengan fungsi:

```python
build_model(name)
```

Fungsi ini mengembalikan instance arsitektur yang sesuai dengan model yang dilatih.

## Fusion

Section 16 memakai late fusion soft voting:

```text
model raw-frame terbaik + model keypoint/ctc terbaik
bobot 50:50
```

Fusion tidak memakai semua model sekaligus. Fusion dilewati jika tidak ada minimal satu model frame dan satu model keypoint/ctc.

## Cara pakai di Kaggle

1. Upload `bisindo_hybrid_fixed.ipynb` sebagai Kaggle Notebook.
2. Buat Kaggle Dataset dengan slug:

```text
bisindo-processed
```

3. Upload isi folder `upload_bisindo/bisindo-processed/` langsung ke root dataset.
4. Di notebook, klik **Add Data**, lalu pilih `bisindo-processed`.
5. Set:

```python
MODE = 'kaggle'
```

6. Gunakan akselerator **GPU T4 x2** dan aktifkan **Internet ON**.
7. Jalankan Section 5–17.

Path input di Kaggle:

```text
/kaggle/input/bisindo-processed/
```

Section 5 akan mengekstrak dataset ke:

```text
/kaggle/working/data/
```

## Training dengan checkpoint dari sesi lain

Jika model sudah dilatih terpisah, upload file:

```text
best_<nama_model>_f0.pth
```

ke dataset lain, misalnya:

```text
bisindo-models
```

Lalu di notebook:

1. jalankan Section 1, 5, 6, 7, 8
2. jalankan Section 8b untuk memuat checkpoint
3. lewati Section 9–14
4. lanjut Section 15–17

Section 15 dapat mengevaluasi semua model yang berhasil dimuat, termasuk hanya dua model.

## Output training

Output utama di Kaggle:

```text
/kaggle/working/hasil_perbandingan.csv
/kaggle/working/tabel_perbandingan_final.csv
/kaggle/working/cm_*.png
/kaggle/working/perbandingan_model.png
/kaggle/working/deploy_bundle/
```

## Deploy bundle

Folder:

```text
deploy_bundle/
```

berisi:

```text
model_<nama>.pth
model_arch.py
label_map.json
preprocess_config.json
deploy_meta.json
```

## Download dataset dari Google Drive

File besar tidak disimpan di GitHub karena `frames.zip` berukuran sekitar 1,44 GB dan melewati batas file GitHub (100 MB). Folder `upload_bisindo/` sudah di-ignore oleh `.gitignore`.

Download paket dataset di sini:

**Google Drive:**

https://drive.google.com/file/d/1W0XkPVtW1iX0gIfFn3456PaxuaFZ5m_8/view?usp=sharing

Link download langsung:

https://drive.google.com/uc?export=download&id=1W0XkPVtW1iX0gIfFn3456PaxuaFZ5m_8

### Cara memasang dataset

1. Download file `upload_bisindo.zip` dari Google Drive.
2. Extract hasil download ke root repository, sehingga menjadi:

```text
ml-bisindo-multirepresent-keypoint-caption/
├── README.md
├── .gitignore
├── bisindo_hybrid_fixed.ipynb
└── upload_bisindo/
    └── bisindo-processed/
        ├── frames.zip
        ├── keypoints.zip
        ├── bboxes.zip
        ├── dataset.csv
        └── ...
```

3. Pastikan path berikut ada:

```text
upload_bisindo/bisindo-processed/dataset.csv
upload_bisindo/bisindo-processed/label_map.json
upload_bisindo/bisindo-processed/frames.zip
upload_bisindo/bisindo-processed/keypoints.zip
upload_bisindo/bisindo-processed/bboxes.zip
upload_bisindo/bisindo-processed/deployment_src.zip
```

4. Folder `upload_bisindo/` dan file `upload_bisindo.zip` sudah masuk `.gitignore`, jadi tidak akan ikut ter-commit.

### Upload ke Kaggle

Setelah diekstrak, buat Kaggle Dataset dengan slug:

```text
bisindo-processed
```

Upload **isi** folder:

```text
upload_bisindo/bisindo-processed/
```

langsung ke root dataset, bukan folder `upload_bisindo/`-nya.

Jika Google Drive menampilkan peringatan bahwa file terlalu besar untuk dipindai, pilih **Download anyway**.

## Lisensi

Tentukan lisensi repository dan dataset sebelum dipublikasikan.
