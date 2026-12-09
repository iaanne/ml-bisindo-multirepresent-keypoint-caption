# Reproduksi run Kaggle: 6 model, LOSO 4 fold

Status: selesai dan tersimpan. Dokumen ini mencatat konfigurasi persis yang menghasilkan bundle 6 model.

## Ringkasan

- Akun: `adrianfarrela`
- Dataset: `trishagarnis/bisindo-processed`
- Kernel: `adrianfarrela/notebook54ea2ebb17`
- Split: LOSO 4 fold, seed 42, split_hash `b4ae3bbd049548c36d42c030408ddcc0`
- Preprocess: {'max_frames': 16, 'img_size': 224, 'batch_frame': 8, 'batch_kp': 16, 'hand_dim': 126, 'num_hands': 2, 'epoch_block': 40, 'lr': 0.0001}
- Mirror policy saat run: `unflip_mirrored` (koreksi per subjek)

## Run yang dijalankan

| run | model | fold | epoch | GPU | durasi |
|---|---|---|---|---|---|
| ian_stark | STARK | all | STARK=40 | P100 | 72 mnt |
| ian_3dcnn | 3DCNN | all | 3DCNN=12 | P100 | 210 mnt |
| kayla | CNN_BiLSTM, BiLSTM_CTC | all | CNN_BiLSTM=20, BiLSTM_CTC=40 | P100 | 347 mnt |
| nadhifa_videoswin | VideoSwin | all | VideoSwin=12 | P100 | 213 mnt |
| nadhifa_slgtformer_a | SLGTformer | [0, 1] | SLGTformer=40 | P100 | 54 mnt |
| nadhifa_slgtformer_b | SLGTformer | [2, 3] | SLGTformer=40 | P100 | 56 mnt |

## Hasil test macro-F1 per fold

| model | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| STARK | 0.7429 | 0.8018 | 0.9027 | 0.8448 |
| 3DCNN | 0.4801 | 0.7466 | 0.8598 | 0.7712 |
| VideoSwin | 0.5545 | 0.6986 | 0.8353 | 0.7334 |
| CNN_BiLSTM | 0.4589 | 0.6159 | 0.7799 | 0.6566 |
| BiLSTM_CTC | 0.6440 | 0.6195 | 0.7059 | 0.6717 |
| SLGTformer | 0.5597 | 0.5141 | 0.5799 | 0.5283 |

## Rata-rata per model

| model | test acc | test F1 |
|---|---|---|
| 3DCNN | 0.7154 | 0.7144 |
| BiLSTM_CTC | 0.6881 | 0.6603 |
| CNN_BiLSTM | 0.6343 | 0.6278 |
| SLGTformer | 0.5721 | 0.5455 |
| STARK | 0.8368 | 0.8231 |
| VideoSwin | 0.7220 | 0.7054 |

Rata-rata per fold (test macro-F1):
- fold 0 (ian): 0.5733
- fold 1 (kayla): 0.6661
- fold 2 (nadhifa): 0.7773
- fold 3 (trisha): 0.7010

## Bundle deploy

- Path: `deployment/deploy_bundle_merged`
- Model: 3DCNN, BiLSTM_CTC, CNN_BiLSTM, SLGTformer, STARK, VideoSwin
- Bobot per model dipilih dari fold dengan test F1 tertinggi: {'3DCNN': {'fold': 2, 'seed': 42, 'test_subject': 'nadhifa', 'test_macro_f1': 0.8598451173903519}, 'STARK': {'fold': 2, 'seed': 42, 'test_subject': 'nadhifa', 'test_macro_f1': 0.9027472203871084}, 'CNN_BiLSTM': {'fold': 2, 'seed': 42, 'test_subject': 'nadhifa', 'test_macro_f1': 0.7799284341327418}, 'BiLSTM_CTC': {'fold': 2, 'seed': 42, 'test_subject': 'nadhifa', 'test_macro_f1': 0.7058917703989992}, 'VideoSwin': {'fold': 2, 'seed': 42, 'test_subject': 'nadhifa', 'test_macro_f1': 0.835287395392913}, 'SLGTformer': {'fold': 2, 'seed': 42, 'test_subject': 'nadhifa', 'test_macro_f1': 0.5799338574129215}}
- Fusion default: {'frame': '3DCNN', 'keypoint': 'STARK'} dengan bobot {'frame': 0.78, 'keypoint': 0.22}

## Cara mereproduksi

Di notebook `notebooks/bisindo_pipeline_pretrainedmodel.ipynb`, set variabel berikut per run, lalu push ke Kaggle dengan `SAVE_AND_RUN_ALL` di GPU P100:
```python
MIRROR_POLICY = "unflip_mirrored"   # atau "per_video" untuk koreksi per video
MODELS_TO_RUN = ["STARK"]             # ganti sesuai run
RUN_FOLDS     = "all"                 # atau [0, 1] / [2, 3]
EPOCHS_PER_MODEL = {"STARK": 40}      # sesuai run
```

Catatan: T4 sempat macet QUEUED sangat lama; run berhasil memakai P100.

## Uji koreksi mirror `per_video` (fold 0, Ian)

Kebijakan `per_video` membalik hanya video dengan `mirror=1`. Uji pertama memakai STARK, fold 0, seed 42, 40 epoch.

| model | kebijakan mirror | test acc | test macro-F1 |
|---|---|---|---|
| STARK | unflip_mirrored (baseline) | 0.7679 | 0.7429 |
| STARK | per_video | 0.7831 | 0.7643 |

Selisih macro-F1 +0.0214. Hasil mentah ada di `results/kaggle_runs/pervideo_test/` (`stark_fold0_summary.json`, `audit_report.json`).

Notebook sekarang juga mengekspor `deploy_bundle/folds/fold_<k>/` untuk setiap fold yang dilatih, supaya aplikasi bisa memilih subjek uji lewat Pengaturan.

Lanjutan: 3DCNN fold 0 dengan `per_video`. Notebook disiapkan dengan `RUN_FOLDS = [0]`, `MIRROR_POLICY = "per_video"`, `MODELS_TO_RUN = ["3DCNN", "STARK"]` (STARK dilewati bila hasil lama tersedia lewat `SKIP_DONE`).

## Catatan keterbatasan

- Koreksi mirror `unflip_mirrored` bersifat per subjek. Ian 79,7% video mirror, 20,3% tidak; kebijakan ini membalik semua video Ian, sehingga 20,3% yang sudah normal ikut terbalik.
- `MIRROR_POLICY = "per_video"` ditambahkan untuk mengoreksi hanya video dengan `mirror=1`.
