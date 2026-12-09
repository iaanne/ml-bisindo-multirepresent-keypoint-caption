# Deployment Lokal BISINDO

Dua jalur UI yang tersedia:

| Jalur | Berkas | Status |
|---|---|---|
| Web (disarankan) | `server.py` (FastAPI) + `frontend/` (React + Vite) | Aktif, kamera live lewat WebSocket |
| Streamlit lama | `app_lokal.py` | Masih bisa dipakai, kamera berbasis snapshot |

## Isi folder

```
deployment/
  server.py              # FastAPI: /api/health, /api/models, /ws/predict, menyajikan frontend/dist di "/"
  config.py              # BASE = folder ini, BUNDLE = BASE/deploy_bundle, DEVICE
  inference.py           # load .pth, softmax, fusion soft voting, Debouncer
  preprocess_runtime.py  # hand-crop, keypoint 126-dim, buffer frame, MediaPipe Hands
  assets/                # hand_landmarker.task untuk MediaPipe 1.x
  model_arch.py          # 6 definisi model (salinan notebook Section 9-14)
  app_lokal.py           # UI Streamlit (jalur lama)
  deploy_bundle/         # artefak dari Kaggle Section 17
    model_*.pth          # 6 bobot model
    label_map.json       # 46 kelas + urutan indeks
    preprocess_config.json
    deploy_meta.json     # model terbaik per cabang + bobot fusion + hasil evaluasi
    eval_metrics.json    # metrik per model untuk halaman Perbandingan (params, latency)
    model_arch.py
  frontend/
    src/                 # React + TypeScript (Vite)
    dist/                # hasil `npm run build`, disajikan server.py
    package.json
```

## Pilih subjek uji (fold)

Aplikasi bisa memakai bobot dari fold lain, jadi tiap peraga (ian, nadhifa, kayla, trisha) bisa dicoba. Pilihannya ada di Pengaturan, bagian **Subjek uji (fold)**.

Server mencari bundle dengan urutan berikut, lalu memakai `fold` dari `deploy_meta.json` atau dari nama folder:

| Letak | Arti |
|---|---|
| `deploy_bundle_merged/` | bundle utama (satu fold) |
| `deploy_bundle/` | cadangan kalau yang merged tidak ada |
| `deploy_bundles/fold_<k>/` | satu folder per fold |
| `deploy_bundle_merged/fold_<k>/` | bentuk lain, sama saja |

Isi minimal satu folder fold: `model_*.pth`, `deploy_meta.json`, `label_map.json`. Model yang tidak punya bobot di fold itu otomatis tidak muncul di pilihan algoritma. Notebook mengekspor folder ini ke `deploy_bundle/folds/fold_<k>/` untuk setiap fold yang dilatih.

```bash
# contoh: salin hasil unduhan Kaggle
cp -r ~/Downloads/deploy_bundle/folds deployment/deploy_bundle_merged/
```

Endpoint terkait: `GET /api/folds`, `POST /api/fold {"fold": 0}`. Ganti fold melepas bobot fold lama dari GPU karena GPU 6 GB tidak cukup untuk dua set model sekaligus.

`deploy_bundle/` harus berada tepat di samping `config.py`; path-nya dihitung dari lokasi
`config.py`, bukan dari folder kerja.

## Instalasi

Dari akar proyek `ml-bisindo-multirepresent-keypoint-caption`:

```bash
pip install -r requirements.txt
```

`requirements.txt` sudah memuat `fastapi` dan `uvicorn[standard]` untuk `server.py`.
`preprocess_runtime.py` mendukung dua generasi MediaPipe secara otomatis:

| Terpasang | Backend yang dipakai | Butuh aset |
|---|---|---|
| 0.10.x | `mp.solutions.hands` | tidak |
| 1.x | `tasks` HandLandmarker | `assets/hand_landmarker.task` (sudah disertakan) |

Cek backend yang aktif:

```bash
python -c "from preprocess_runtime import HandExtractor; print(HandExtractor()._backend)"
```

Hasilnya `solutions` atau `tasks`. Kalau `tasks` dan aset hilang, unduh ulang:

```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

simpan sebagai `deployment/assets/hand_landmarker.task`, atau set `BISINDO_HAND_MODEL` ke
path file itu. Tanpa aset, prediksi kamera tidak berjalan.

Untuk GPU, pasang `torch`/`torchvision` dari indeks CUDA resmi, bukan PyPI biasa. Versi CPU
tetap jalan, tetapi lambat untuk model besar (lihat Catatan).

## Menjalankan web (FastAPI + React)

Dari folder `deployment`:

```bash
python -m uvicorn server:app --port 8000
```

Buka `http://127.0.0.1:8000`. Halaman React dan API dilayani port yang sama, jadi tidak ada
CORS atau URL backend terpisah.

- `GET /api/health` → status bundle, device, model terpasang
- `GET /api/models` → daftar model frame/keypoint
- `WS /ws/predict` → kirim frame kamera, terima label + probabilitas

Kalau `frontend/src` diubah, build ulang `dist`:

```bash
cd frontend
npm install
npm run build
```

`server.py` hanya menyajikan `dist`, bukan `src`; tanpa build ulang perubahan tidak terlihat.

## Menjalankan Streamlit (jalur lama)

```bash
streamlit run deployment/app_lokal.py
```

Pilih **Demo** untuk tampilan tanpa kamera/MediaPipe/checkpoint (label simulasi), atau
**Prediksi model** untuk inferensi sungguhan. Kamera Streamlit berbasis snapshot: tiap
pengambilan menambah satu frame ke buffer, prediksi dijalankan lewat tombol.

## Konfigurasi fusion saat ini

Dari `deploy_meta.json`: `best_frame_model = CNN_BiLSTM`, `best_kp_model = SLGTformer`,
`fusion_weights = {frame: 0.5, keypoint: 0.5}`. Fusion adalah soft voting saat inferensi—
tidak ada satu `fusion.pth`; yang dimuat dua model terpisah.

Hasil pada test set (`test_subject = ian`, fold 0):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| CNN_BiLSTM (frame) | 32.36 | 0.288 |
| SLGTformer (keypoint) | 14.65 | 0.110 |
| Fusion 50:50 | 21.81 | 0.181 |

Fusion di sini **lebih rendah** dari CNN_BiLSTM saja, karena model dipilih per cabang, bukan
dengan membandingkan semua pasangan. Angka ini juga dari test set yang sama dengan pemilihan
model, jadi cenderung optimistis.

## Catatan penting

- Keypoint = **126 dim** (2 tangan × 63). Satu tangan → slot lainnya nol.
- `flip_webcam` default `False`; aktifkan hanya kalau feed kamera sudah mirror.
- Debounce 3 frame mencegah huruf E keluar sebelum tangan kedua gabung jadi B.
- `model_arch.py` di `deploy_bundle/` **wajib** sama persis dengan arsitektur saat training.
- Di mesin CPU-only, `SLGTformer` (365 MB) dan `VideoSwin` (337 MB) lambat untuk inferensi
  per frame. Untuk realtime, pakai GPU atau model frame yang lebih ringan.
- Hosting publik (Vercel/Render/Azure) belum dikerjakan; fokus saat ini pipeline lokal.
