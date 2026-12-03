# BISINDO — Frontend Design

Status: mock React sudah ada di `deployment/frontend/src/`. Prediksi, landmark, dan
latency masih disimulasikan; belum ada koneksi ke backend. Tabel `/model` sengaja
menampilkan `—` sampai hasil evaluasi tersedia.

Inference tetap di backend Python. Frontend tidak pernah memuat `.pth`.

---

## 1. Satu pekerjaan

Antarmuka ini punya satu pekerjaan:

> Menampilkan isyarat yang benar, dan tidak menebak saat bukti belum cukup.

Semua keputusan lain mengikuti kalimat itu.

Konteks pemakaian yang menentukan desain:

- Demo di laptop, layar sering ditonton orang lain dari sudut miring.
- Ruangan kadang terang, kadang redup; layar kadang direkam atau difoto untuk laporan.
- Satu penanda, kamera menghadap depan, 46 kelas: A–Z dan 20 kata.
- Sesi pendek, sekitar 5–15 isyarat. Ini alat demo, bukan dashboard operasional.

Konsekuensinya:

- Label harus terbaca dari dua meter, bukan hanya oleh orang yang duduk di depan laptop.
- Transkrip lebih penting daripada grafik.
- 46 kelas tidak boleh menjadi chart di layar utama.
- Confidence tidak boleh tampil tanpa pembanding; angka tinggi bisa salah.

**Bukan tujuan:** melatih model di browser, menjalankan enam model setiap frame,
menggantikan dashboard evaluasi Kaggle, atau menyimpan video tanpa aksi eksplisit.

---

## 2. Arah visual: Buku Lapangan

BISINDO di proyek ini sedang **didokumentasikan sebagai bahasa**, bukan diprediksi
sebagai konten. Karena itu antarmukanya dibangun seperti satu lembar buku lapangan:
satu pelat kamera, satu entri isyarat, satu transkrip, dan satu deret alat ukur.

Bukan dashboard SaaS. Tidak ada kartu-kartu seukuran sama, tidak ada gradien,
tidak ada glow, tidak ada cincin confidence, tidak ada ilustrasi AI.

Terjemahan arah ini ke keputusan konkret:

| Keputusan | Alasan |
|---|---|
| Kertas terang sebagai default | Sesi sering diproyeksikan dan difoto; latar terang terbaca saat direkam dan tidak memantulkan cahaya ke wajah penanda. |
| Garis rambut 1px, bukan kartu dan shadow | Pemisah informasi tanpa menambah kotak. Kertas tidak punya kartu. |
| Sudut 0–2px | Pelat dan lembar tidak membulat. Kontrol hanya 2px. |
| Serif untuk isyarat, grotesque untuk UI | Isyarat adalah entri kamus; metrik adalah alat. Dua peran, dua suara. |
| Tegak = stabil, italic = sementara | Ketidakpastian ditunjukkan oleh tipografi, bukan badge tambahan. |
| Tidak ada warna hijau "sukses" | Stabil berarti tinta penuh, bukan lampu hijau. |
| Satu animasi: isyarat "menetap" | Satu momen yang disengaja, bukan animasi di setiap komponen. |

Warna aksen hanya satu: **marigold** untuk anotasi, fokus, dan penanda entri aktif.
Merah oksida hanya untuk titik live dan error. Tidak ada pasangan merah–hijau.

Palet gelap bukan tema kedua. Itu inversi token untuk ruangan redup, dan hanya
dikirim kalau demo memang membutuhkannya.

---

## 3. Layout

Satu lembar, maksimal 1280px, gutter 24px. Tanpa sidebar, tanpa nav bertingkat.
Dua rute saja: realtime (`/`) dan perbandingan model (`/model`).

### Desktop

```text
┌──────────────────────────────────────────────────────────────────────┐
│ BISINDO          [ Frame | Keypoint | Fusion ]      ● live   ⚙      │
├────────────────────────────────────────┬─────────────────────────────┤
│                                        │  ISYARAT                    │
│                                        │  terimakasih                │
│            pelat kamera                │  ████████████████░░   91,4% │
│            rasio 4:3, hitam            │  selisih +0,87              │
│                                        │  12:04:31 · 0,2 dtk lalu    │
│  ▮▮▮▮▮▮▮▮▮▮▮▮▮▮▮▯  15/16              │                             │
│  2 tangan · 1280×720 · 29 fps          │  PEMBACAAN LAIN             │
│                                        │  1  maaf     4,1%  ▏        │
│                                        │  2  tolong   2,0%  ▏        │
├────────────────────────────────────────┼─────────────────────────────┤
│ TRANSKRIP                              │  preprocess   18 ms         │
│ 12:04:31  terimakasih   91,4%          │  inference    42 ms         │
│ 12:04:22  halo          88,0%          │  fusion        1 ms         │
│ 12:04:15  ya            79,5%          │  total        61 ms         │
│                                        │  p50 58 · p95 84 · cpu      │
├────────────────────────────────────────┴─────────────────────────────┤
│ DAFTAR ISYARAT (46)   abjad A–Z · kata 20                            │
└──────────────────────────────────────────────────────────────────────┘
abjad  A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
kata   adik · bapak · belajar · halo · ibu · kakak · …
```

- Kolom kamera 7/12, entri 5/12. Di bawahnya transkrip 7/12, alat ukur 5/12.
- Tidak ada panel yang mengambang di atas panel lain.
- `Daftar isyarat` bisa dilipat; default terbuka saat sesi masih kosong.

### Tablet dan mobile

Urutan, bukan sekadar pengecilan:

1. Pelat kamera.
2. Entri isyarat + confidence.
3. Buffer dan jumlah tangan.
4. Pembacaan lain.
5. Transkrip.
6. Alat ukur (dilipat jadi satu baris).
7. Daftar isyarat, model, pengaturan (accordion).

Di mobile, entri isyarat tetap teks terbesar: 52px / 44px / 36px menurut panjang
label, dengan aturan yang sama seperti desktop.

---

## 4. Permukaan

### 4.1 Pelat kamera

- Rasio 4:3, `object-fit: contain`, latar `--plate`. Tangan tidak boleh terpotong.
- Overlay 21 landmark per tangan, garis 1,5px `--annotate`, joint 3px.
  Bounding box hanya muncul di mode debug.
- Buffer ditampilkan sebagai **16 tick** di bawah pelat, bukan progress ring:
  setiap frame yang masuk mengisi satu tick.
- Baris status: `2 tangan · 1280×720 · 29 fps · mirror`.
- Tanpa tangan: overlay hilang, pesan muncul di tengah pelat.
- Preview boleh mirror agar terasa seperti cermin. **Frame yang dikirim ke model
  tidak boleh ikut mirror** kecuali preprocessing kanonik memang menerapkannya.
  Mirror dua kali adalah bug, bukan preferensi.
- Kontrol: mulai/hentikan kamera, reset buffer, pilih kamera. Semua di bawah pelat,
  bukan mengambang di atas video.

### 4.2 Entri isyarat

Ini satu-satunya elemen besar di halaman.

```text
ISYARAT
terimakasih
████████████████░░   91,4%
selisih +0,87 · 12:04:31
```

- Label mikro `ISYARAT` (11px, uppercase, tracking 0.09em), bukan hiasan.
- Headword: Newsreader, tegak saat stabil, italic saat sementara. Ukuran mengikuti
  panjang label, tiga tingkat tetap, bukan `clamp`:
  - 1–4 karakter (A–Z, `ibu`, `ya`): 88px
  - 5–9 karakter (`makan`, `sekolah`, `sama sama`): 72px
  - 10+ karakter (`terimakasih`, `selamat malam`): 56px
  Satu baris, tanpa wrap. Label terpanjang tetap muat di kolom 5/12.
- Confidence: angka persen satu desimal + aturan isi 2px, persegi, tanpa ujung bulat.
- `selisih` = probabilitas teratas dikurangi kandidat kedua. Ini pembanding yang
  membuat confidence bisa dibaca.
- Bila `selisih < 0,15`, tandai `ragu` dalam marigold walau confidence absolut tinggi.
- Bila belum ada bukti, tampilkan `menunggu bukti`, bukan tebakan.

### 4.3 Pembacaan lain

Tiga baris, bukan chart 46 kelas:

```text
PEMBACAAN LAIN
1  maaf       4,1%  ▏
2  tolong     2,0%  ▏
```

Label, nilai tabular, dan aturan tipis sebagai panjang probabilitas. Tanpa warna
per kelas, tanpa legend.

### 4.4 Transkrip

Inti sesi. Satu baris per isyarat stabil, bukan tabel penuh.

- Kolom: waktu, isyarat, confidence.
- Hanya isyarat stabil yang masuk transkrip. Pembacaan sementara hidup di panel
  entri dan tidak pernah dicatat, supaya riwayat tidak berisi tebakan.
- Isyarat sama yang berulang berturut-turut digabung menjadi `×3`.
- Saat mode berubah, satu baris pemisah `mode: keypoint` disisipkan, supaya hasil
  antar-mode tidak tercampur.
- Footer: `12 isyarat · 3 ragu · sesi 4 mnt`, di samping `Bersihkan` dan `Ekspor CSV`.
  Jangan menampilkan rata-rata confidence; angka itu menyembunyikan sebaran.
- Maksimal 50 baris dirender; sisanya di DOM dilepas.
- `Bersihkan` memakai konfirmasi inline, bukan modal. `Ekspor CSV` mengunduh
  waktu, label, jumlah, confidence, mode, dan model yang dipakai.

### 4.5 Alat ukur

Empat angka: preprocess, inference, fusion, total. Di bawahnya p50, p95, device,
jumlah model, fold, dan subjek uji.

- Tahap yang tidak diukur ditulis `—`, bukan `0 ms`.
- Total adalah waktu dinding dari frame diterima sampai prediksi dikirim, bukan
  jumlah tahap.
- Tidak ada grafik latency di layar utama. Grafik, kalau perlu, ada di `/model`.

### 4.6 Model dan rute perbandingan

Header hanya menampilkan model aktif yang singkat: `CNN_BiLSTM + STARK`.
Klik membuka `/model`.

Rute `/model` berisi tabel arsitektur: status (tersedia/tidak), parameter,
macro-F1, accuracy, median latency, fold, subjek uji. Sumbernya hasil evaluasi
offline, bukan dihitung ulang di browser. Nilai yang belum ada ditulis `—`;
tidak ada angka contoh yang dipalsukan.

### 4.7 Daftar isyarat

46 kelas dari `label_map.json`, dikelompokkan menjadi `abjad` (A–Z) dan `kata`
(20 kata), dengan pencarian. Isyarat yang sedang terbaca diberi garis bawah
marigold. Ini referensi untuk penonton demo, bukan kontrol prediksi.

Ejaan mengikuti label map apa adanya (`terimakasih`, `sama sama`). Jangan
"memperbaiki" ejaan di UI, karena label harus sama dengan output model.

### 4.8 Pengaturan

Popover dari ikon gerigi, bukan modal: mode, model frame, model keypoint,
debounce 2–5, ambang confidence (default nonaktif), TTS (default nonaktif),
mirror preview (default aktif), pilih kamera, tema kertas/malam. `Esc` menutup.

---

## 5. Tipografi dan warna

### 5.1 Font

- **Newsreader** untuk entri isyarat dan judul halaman. Alasan: entri kamus,
  bukan UI. Tersedia sebagai variable font dengan optical size.
- **Archivo** untuk seluruh UI, label, tombol, dan angka. Alasan: grotesque yang
  rapat dan tabular pada ukuran kecil.
- Tidak ada font ketiga. Angka memakai `font-variant-numeric: tabular-nums`.
- Muat Newsreader 400/500 + italic 400, Archivo 400/500/600/700. Self-host di
  produksi; jangan bergantung pada Google Fonts saat demo.

```css
--font-entry: "Newsreader", Georgia, serif;
--font-ui: "Archivo", system-ui, sans-serif;
```

Skala tetap dalam rem (bukan `clamp`), karena ini UI produk:

| Token | Ukuran | Font | Berat | Dipakai untuk |
|---|---:|---|---:|---|
| `entry` | 88 / 72 / 56 px | Newsreader | 400 | isyarat terbaca, menurut panjang label |
| `h1` | 32px | Newsreader | 500 | judul rute |
| `h2` | 22px | Archivo | 600 | judul bagian |
| `h3` | 17px | Archivo | 600 | subbagian |
| `body` | 15px | Archivo | 400 | teks |
| `small` | 13px | Archivo | 400/500 | metadata |
| `micro` | 11px | Archivo | 600 | label, tracking 0.09em |

Aturan: entri `letter-spacing: -0.02em`, line-height 1. Body line-height 1.55.
Angka satu desimal memakai koma (`91,4%`), sesuai bahasa Indonesia.

### 5.2 Warna

```css
:root {
  --paper: #F4EFE5;
  --sheet: #FBF8F1;
  --plate: #0F0D0B;
  --ink: #191512;
  --ink-2: #5E5548;
  --ink-3: #8A8072;
  --rule: #D9D0BF;
  --rule-strong: #B9AD99;
  --annotate: #B86E00;
  --live: #C8402A;
  --focus: #B86E00;
}
```

| Token | Pakai | Kontras di atas `--paper` |
|---|---|---|
| `--ink` | teks utama, entri stabil | 15,8:1 |
| `--ink-2` | metadata, entri sementara | 6,4:1 |
| `--ink-3` | placeholder, garis bantu | 3,4:1; hanya non-esensial |
| `--annotate` | fokus, penanda entri, anotasi | 3,5:1; UI dan teks besar saja |
| `--live` | titik live, error | 4,3:1; titik/ikon + teks tinta |
| `--rule` | pemisah 1px | bukan teks |

Tidak ada `--success`. Stabil ditandai tinta penuh dan bentuk, bukan hijau.

Di atas pelat gelap, jangan memakai token tinta. Teks di dalam pelat memakai
`--sheet` atau `--paper`, dan cincin fokus memakai `--sheet`.

Inversi malam, hanya kalau ruangan memang redup:

```css
[data-theme="night"] {
  --paper: #14120F;
  --sheet: #1B1815;
  --plate: #0B0A09;
  --ink: #F2ECE1;
  --ink-2: #B3A896;
  --ink-3: #7E7565;
  --rule: #332E27;
  --rule-strong: #4A4238;
  --annotate: #E0A03C;
  --live: #E2604A;
}
```

### 5.3 Ruang, sudut, bayangan

```css
--space-1: 4px;  --space-2: 8px;   --space-3: 12px;
--space-4: 16px; --space-6: 24px;  --space-8: 32px;
--space-12: 48px; --space-16: 64px;

--radius-control: 2px;
--radius-plate: 0;
--radius-sheet: 0;
--rule-w: 1px;
```

Kedalaman datang dari garis dan bidang gelap pelat, bukan shadow. Satu pengecualian:
popover pengaturan memakai `1px solid var(--rule)` dan
`0 8px 24px rgba(25, 21, 18, 0.12)` karena memang mengambang.

### 5.4 Motion

Satu momen yang disengaja: saat status berubah dari sementara ke stabil, entri
**menetap**.

- Italic → tegak, skala 0.96 → 1.0, tracking 0.01em → -0.02em.
- Durasi 220ms, `cubic-bezier(0.16, 1, 0.3, 1)`.
- Garis marigold 64px menggambar sekali di bawah entri.
- Setelah itu berhenti. Tidak ada loop, tidak ada pulse.

Selain itu hanya transisi 150ms untuk hover dan fokus. Tidak ada animasi saat
halaman dimuat. `prefers-reduced-motion` mematikan semuanya, bukan memperlambat.

---

## 6. Aturan realtime

Ini bagian yang paling menentukan benar atau tidaknya produk.

1. **Gerbang bukti.** Prediksi hanya masuk akal kalau buffer 16 frame penuh dan
   ada tangan pada 4 frame terakhir. Selain itu entri menampilkan `menunggu bukti`.
2. **Debounce 3, reset saat tangan berubah.** Tiga label sama berturut-turut baru
   menjadi stabil. Kalau jumlah tangan berubah di tengah jendela, hitungan direset.
   Ini kasus nyata `E` terbaca sebelum tangan kedua masuk membentuk `B`.
3. **Stabil itu tipografi.** Sementara = italic, stabil = tegak. Tidak perlu badge
   "stabil" yang mengulang informasi.
4. **Ragu diukur dari selisih.** `top1 - top2 < 0,15` berarti `ragu`, walau top1
   di atas 0,8. Jangan biarkan confidence absolut berbohong.
5. **Stale, jangan kosong.** Kalau stream berhenti lebih dari 2 detik, entri terakhir
   tetap tampil dengan opasitas 60% dan teks `terakhir 2,4 dtk lalu`. Jangan
   menampilkan tebakan lama seolah masih live.
6. **Irama.** Preview 30 fps, inference 6 Hz. Jangan mengirim request setiap frame
   kamera dan jangan menumpuk request saat backend lambat.
7. **Ganti mode = bersihkan entri, catat di transkrip.** Saat mode berubah, entri
   dan debounce direset. Transkrip tetap, dan satu baris pemisah `mode: keypoint`
   disisipkan agar hasil antar-mode tidak tercampur.
8. **TTS hanya pada transisi stabil**, hanya kalau diaktifkan, `id-ID`, rate 0.9.
   Tidak pernah untuk prediksi sementara.

---

## 7. Kontrak data

Frontend menerima satu objek per prediksi. Angka probabilitas 0–1; UI yang
memformat menjadi persen.

```json
{
  "ts": "2026-12-04T12:04:31",
  "mode": "fusion",
  "state": "stable",
  "sign": {
    "label": "terimakasih",
    "confidence": 0.914,
    "margin": 0.873
  },
  "alternatives": [
    { "label": "terimakasih", "p": 0.914 },
    { "label": "maaf", "p": 0.041 },
    { "label": "tolong", "p": 0.020 }
  ],
  "parts": {
    "frame": { "label": "terimakasih", "p": 0.880 },
    "keypoint": { "label": "terimakasih", "p": 0.948 }
  },
  "models": {
    "frame": "CNN_BiLSTM",
    "keypoint": "STARK",
    "weights": { "frame": 0.5, "keypoint": 0.5 }
  },
  "input": { "hands": 2, "buffer": 16, "fps": 29.4, "size": "1280x720" },
  "latency": {
    "preprocess": 18, "inference": 42, "fusion": 1,
    "total": 61, "p50": 58, "p95": 84
  },
  "system": { "device": "cpu", "backend": "ok", "models_loaded": 6 }
}
```

Catatan:

- `parts` berasal dari `probs_by_type` di `inference.py`; `sign` adalah hasil akhir
  setelah fusion dan debounce.
- `sign.label` berasal dari debouncer; `confidence` dan `margin` berasal dari
  prediksi terakhir yang menghasilkan label itu. Jangan merata-ratakan confidence
  lintas pembacaan.
- `state` hanya `waiting`, `tentative`, `stable`, `stale`, atau `disabled`.
- `buffer` adalah jumlah frame di buffer, bukan jumlah frame yang sudah diproses.
- `margin` dihitung backend supaya frontend tidak perlu mengurutkan ulang.
- Belum ada kontrak untuk overlay landmark. Kalau ditambahkan, kirim koordinat
  ternormalisasi 0–1 dan jangan kirim video.

---

## 8. State dan copy

| State | Tampilan | Copy |
|---|---|---|
| Kamera belum aktif | pelat kosong, tombol mulai | `Kamera belum aktif.` |
| Izin ditolak | pelat kosong + langkah | `Izin kamera ditolak. Aktifkan izin di browser, lalu muat ulang.` |
| Tidak ada tangan | pelat + pesan tengah | `Tangan belum terdeteksi.` |
| Satu tangan | entri + catatan | `Satu tangan terdeteksi. Beberapa isyarat memerlukan dua tangan.` |
| Buffer kurang | tick belum penuh | `Buffer 9/16 frame. Tahan isyarat sebentar.` |
| Sementara | entri italic | `Membaca…` |
| Ragu | penanda marigold | `Pembacaan ragu.` |
| Stabil | entri tegak | tanpa copy tambahan |
| Stale | entri 60% | `Data terakhir 2,4 detik lalu.` |
| Model hilang | entri `—` | `Model belum dimuat. Periksa deploy_bundle.` |
| Backend mati | banner tipis | `Backend tidak merespons.` |
| Bundle hilang | layar awal | `deploy_bundle tidak ditemukan.` |

Aturan copy: sebut masalah dan langkah berikutnya. Jangan `Error 500`, jangan
`Terjadi kesalahan`, jangan tanda seru.

---

## 9. Struktur file

```text
deployment/frontend/
├── index.html
├── package.json
├── tsconfig.json
├── vite.config.ts
├── design.md
├── README.md
└── src/
    ├── main.tsx
    ├── App.tsx
    ├── app/
    │   ├── routes.tsx          # "/" realtime, "/model" perbandingan
    │   └── AppShell.tsx
    ├── components/
    │   ├── Icons.tsx
    │   ├── camera/
    │   │   ├── CameraPlate.tsx
    │   │   ├── HandOverlay.tsx
    │   │   └── BufferRule.tsx
    │   ├── sign/
    │   │   ├── CurrentEntry.tsx
    │   │   ├── ConfidenceRule.tsx
    │   │   ├── Alternatives.tsx
    │   │   └── SignIndex.tsx
    │   ├── transcript/
    │   │   ├── Transcript.tsx
    │   │   └── TranscriptRow.tsx
    │   ├── instrument/
    │   │   ├── InstrumentStrip.tsx
    │   │   ├── ModelBadge.tsx
    │   │   └── StatusDot.tsx
    │   ├── model/
    │   │   └── ModelTable.tsx
    │   └── settings/
    │       └── SettingsPopover.tsx
    ├── hooks/
    │   ├── useCamera.ts
    │   ├── useSignStream.ts
    │   ├── useSession.ts
    │   └── useNow.ts
    ├── lib/
    │   ├── contract.ts         # tipe JSON di atas
    │   ├── format.ts           # persen, waktu, detik
    │   ├── labels.ts           # salinan beku 46 label
    │   └── mock.ts             # skenario demo + model list
    └── styles/
        ├── tokens.css
        ├── app.css
        └── refine.css
```

Tidak ada state library besar. `useSession` cukup menyimpan transkrip, pengaturan,
dan hitungan sesi (jumlah isyarat, ragu, durasi). Kamera ditangani `useCamera`;
stream prediksi `useSignStream`.

---

## 10. Aksesibilitas dan performa

- Kontras teks minimal 4,5:1; teks besar minimal 3:1. `--annotate` tidak untuk body.
- Fokus selalu terlihat: cincin 2px `--focus`, offset 2px. Di atas pelat gelap
  cincin memakai `--sheet` agar tidak hilang.
- Perubahan entri diumumkan lewat `aria-live="polite"`, dibatasi satu kali per detik.
  Prediksi sementara tidak diumumkan.
- Target sentuh minimal 44px di mobile, 40px di desktop.
- Keyboard: `Space` mulai/hentikan kamera, `R` reset buffer, `M` mirror, `T` TTS,
  `Esc` tutup pengaturan.
- `prefers-reduced-motion` mematikan animasi menetap.
- TTS tidak pernah autoplay dan selalu bisa dimatikan.
- `lang="id"` pada dokumen; TTS `id-ID`.
- Angka tabular supaya lebar tidak bergoyang saat latency berubah.
- Preview kamera 30 fps; inference 6 Hz; transkrip maksimal 50 baris.
- Perubahan prediksi tidak boleh me-render ulang elemen video.
- Target: paint pertama < 1,5 detik, update entri < 100 ms setelah respons.

Permukaan browser ikut didesain: selection `rgba(184, 110, 0, 0.18)`, caret `--ink`,
scrollbar tipis `--rule` dengan thumb `--ink-3`, focus ring seperti di atas,
`text-underline-offset: 3px`.

---

## 11. Kriteria terima

- Isyarat tidak pernah tampil sebagai stabil sebelum buffer penuh dan tiga
  pembacaan sama.
- Perubahan jumlah tangan membatalkan debounce, sehingga `E` tidak menetap saat
  tangan kedua baru masuk menjadi `B`.
- Confidence selalu disertai `selisih` dan dua pembacaan lain.
- `selisih < 0,15` menghasilkan `ragu`, apa pun nilai confidence-nya.
- Latency ditampilkan per tahap, dan tahap yang tidak diukur tampil `—`.
- Stream berhenti → entri menjadi stale dan diberi usia, bukan hilang atau berpura-pura.
- Transkrip bisa dibersihkan dan diekspor, tanpa modal.
- Pada 1280px dan 390px, label isyarat tetap elemen terbesar dan tidak terpotong.
- Tidak ada request inference per frame kamera, tidak ada TTS otomatis, tidak ada
  gradien atau glow di mana pun.

---

## 12. Yang belum diputuskan

1. Transport realtime: WebSocket atau HTTP pendek. Kontrak di atas tidak berubah.
2. Sumber data `/model`: perlu ekspor JSON metrik dari Section 15 (macro-F1,
   accuracy, confusion matrix, latency per model).
3. Apakah tema malam ikut dirilis, atau hanya dipakai saat demo di ruangan redup.
4. Hosting backend untuk demo (Render/Azure). Ditunda sampai pipeline lokal stabil.
5. Confusion matrix di `/model`: gambar statis atau tabel per kelas yang bisa dicari.
