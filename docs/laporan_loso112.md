# Laporan percobaan LOSO dan enam model

- Mode evaluasi: one_way
- Penutur latih: nadhifa
- Penutur uji: ian
- Resolusi frame: 112 x 112
- Frame per video: 16
- Keypoint per langkah: 42
- Probabilitas blur saat latih: 0.35
- Akumulasi gradien: 2 langkah
- Bobot akhir hanya dari penutur: nadhifa

## Hasil per model

| Model | Akurasi rata-rata | F1 rata-rata |
| --- | --- | --- |
| bilstm_ctc | 0.0385 | 0.0028 |
| stark | 0.0462 | 0.0082 |
| slgtformer | 0.0615 | 0.0319 |
| cnn_bilstm | 0.0885 | 0.0536 |
| r3d_18 | 0.0962 | 0.0507 |
| video_swin | 0.0538 | 0.0178 |

## Fusi

- person: alpha 0.80, akurasi 0.0462, F1 0.0082

## Menjalankan aplikasi

Jalankan dari terminal, bukan dari sel notebook.

```bash
cd /home/archian/Kuliah/Semester5/ML/Projek/ml-bisindo-multimodal-keypoint-caption
/home/archian/Kuliah/Semester5/ML/Projek/ml-bisindo-multimodal-keypoint-caption/.venv-fast/bin/python -m streamlit run app/perbandingan_app.py
```

Untuk mengembalikan konfigurasi lama, salin berkas `configs/data.yaml.bak_loso112`
menjadi `configs/data.yaml`.
