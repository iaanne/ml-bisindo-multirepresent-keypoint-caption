# Cara menjalankan pipeline v2 di Kaggle

Notebook: `notebooks/bisindo_pipeline_pretrainedmodel.ipynb`
Aplikasi demo: `deployment/app_lokal.py`

## Prasyarat

1. Dua dataset Kaggle terpasang:
   - `dataset all 6 model`: berisi `dataset.csv`, `frames/`, `keypoints/`, `bboxes/`, `label_map.json`.
   - `dataset all train test`: berisi split train, val, test. Kalau tidak ada, notebook menghitung LOSO sendiri.
2. GPU dipilih di panel Session, misalnya T4 atau P100.
3. Internet aktif supaya bobot pretrained R3D-18, ResNet18, dan Swin3D-T bisa diunduh.

Format data yang diharapkan:

- `dataset.csv` punya kolom `video_id`, `frame_index`, `frame_path`, `keypoint_path`, `bbox_path`, `label`, `subjek`.
- Keypoint berbentuk `.npy`, 126 dimensi untuk dua tangan.
- `label_map.json` berisi `classes` dan `num_classes`.

## Konfigurasi per orang

Ubah `MODELS_TO_RUN` di Section 1:

```python
MODELS_TO_RUN = ["3DCNN", "STARK"]              # Ian
MODELS_TO_RUN = ["CNN_BiLSTM", "BiLSTM_CTC"]    # Kayla
MODELS_TO_RUN = ["VideoSwin", "SLGTformer"]     # Nadhifa
```

## Urutan menjalankan

1. Jalankan Section 1 sampai 4.
2. Periksa keluaran:
   - `audit_report.json`: rotasi, mirror, jumlah kelas per subjek.
   - `split_meta.json`: sumber split dan `split_hash`.
   - Gambar contoh frame di akhir Section 3. Semua subjek harus tegak.
3. Smoke test: `EPOCHS = 1`, `RUN_FOLDS = [0]`, satu model.
4. Kalau lolos, isi semua model dan naikkan `EPOCHS`.
5. Jalankan Section 9 untuk tabel, Section 9b untuk error analysis, Section 10 untuk fusion.

## Resume training

Dalam satu sesi, setiap epoch menyimpan `last.pth`. Kalau sel dijalankan ulang, training lanjut dari epoch terakhir.

Antar commit Kaggle:

1. Setelah commit selesai, buat dataset Kaggle dari outputnya.
2. Di commit berikutnya, lampirkan dataset itu sebagai input.
3. Jalankan Section 1 sampai 4. Section 4b memulihkan checkpoint.
4. Jalankan Section 8. Training lanjut, dan run yang sudah selesai dilewati.

Untuk model berat seperti VideoSwin, set `EPOCH_BLOCK` kecil, misalnya 5 atau 10, lalu jalankan Section 8 beberapa kali.

## Menggabungkan hasil

- Section 12 menggabungkan `summary.json` dari beberapa orang. Isi `SOURCE_DIRS`.
- Section 11b menggabungkan `deploy_bundle` menjadi `deploy_bundle_merged`. Isi `BUNDLE_SOURCE_DIRS`.

Hasil gabungan harus punya `split_hash` yang sama. Kalau berbeda, muncul peringatan.

## Menjalankan demo webcam

1. Unduh `deploy_bundle_merged` dari output Kaggle.
2. Letakkan di `deployment/deploy_bundle_merged/`.
3. Jalankan:

```bash
.venv-fast/bin/python -m streamlit run deployment/app_lokal.py
```

`deployment/config.py` otomatis memakai `deploy_bundle_merged` kalau ada. `deployment/inference.py` memuat `model_arch.py` dari bundle tersebut.

## Catatan

- `MIRROR_POLICY` default `report`. Periksa audit dulu. Kalau ada subjek yang seluruhnya mirror, ubah ke `align_majority`.
- Kalau OOM, turunkan `BATCH_FRAME`, `BATCH_SWIN`, dan set `ACCUM_STEPS = 2`.
- `USE_CLASS_WEIGHT = True` membantu kalau jumlah video per kata tidak rata.
- Model frame berat. Untuk demo real-time, pakai model keypoint seperti STARK atau SLGTformer.

## Keluaran

- `audit_report.json`, `split_meta.json`, `split_fold*.csv`
- `results/<model>/fold_<k>/seed_<s>/` berisi `summary.json`, `history.csv`, `best.pth`, `last.pth`, probabilitas
- `hasil_perbandingan.csv`, `error_analysis.csv`, `fusion_summary.csv`
- `cm_<model>.png`, `perclass_f1_<model>.csv`, `report_<model>.txt`
- `deploy_bundle/`, `deploy_bundle_merged/`
- `merged_perbandingan.csv`
