# Deployment Lokal BISINDO (Phase 1)

## Isi folder

```
deployment/
├── app_lokal.py            # Streamlit: mode selector + webcam + TTS + debounce
├── inference.py            # load .pth, softmax, fusion soft voting, Debouncer
├── preprocess_runtime.py   # flip kanonik, hand-crop, keypoint 126-dim, buffer 16 frame
├── model_arch.py           # 6 definisi model (salinan notebook Section 9-14)
├── config.py               # baca deploy_bundle + DEVICE
├── deploy_bundle/          # HASIL DOWNLOAD DARI KAGGLE (belum ada di sini)
│   ├── model_*.pth         # 6 bobot
│   ├── label_map.json      # 46 kelas + urutan
│   ├── preprocess_config.json
│   ├── deploy_meta.json    # model terbaik + bobot fusion
│   └── model_arch.py
└── frontend/               # Phase 2: mock React + design.md (prediksi disimulasikan)
```

## Cara pakai

1. Di Kaggle, jalankan notebook dengan `MODE='kaggle'`. Section 17 menghasilkan
   `/kaggle/working/deploy_bundle/` — download seluruh folder itu ke `deployment/deploy_bundle/`.
2. Install dependensi lokal:

   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan:

   ```bash
   streamlit run deployment/app_lokal.py
   ```

4. Pilih **Raw Frame** / **Keypoint** / **Fusion**, pilih model, klik kamera berulang
   sampai buffer terisi (~16 frame), lalu klik **Prediksi**.

## Catatan penting

- Mock React (Phase 2) ada di `frontend/`; backend FastAPI dan koneksi model belum
  dibuat. Untuk prediksi sungguhan, pakai deploy lokal Streamlit dulu.
- Keypoint = **126 dim** (2 tangan). Satu tangan → slot lainnya nol.
- Flip/rotasi/crop acak **tidak** dipakai saat training; preprocessing sudah kanonik.
- `flip_webcam` default `False` (cv2/Streamlit memberi gambar raw). Aktifkan toggle
  "Feed kamera sudah mirror" hanya kalau feed sudah ter-flip.
- Debounce 3 frame mencegah prediksi E keluar sebelum tangan kedua gabung jadi B.
- `model_arch.py` **wajib** sama persis dengan arsitektur saat training.
- Hosting (Vercel/Render/Azure) ditunda sampai pipeline lokal stabil.
