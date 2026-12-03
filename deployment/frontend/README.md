# Phase 2 — React Frontend (mock)

Mock antarmuka React untuk demo BISINDO sudah ada di folder ini. Semua prediksi,
landmark, dan latency masih **disimulasikan**; belum ada koneksi ke backend dan
frontend tidak pernah memuat `.pth`.

Dokumen desain yang menjadi acuan:

```text
design.md
```

Isinya mencakup arah visual, layout, komponen, tipografi, warna, aturan realtime,
kontrak data, dan acceptance criteria.

Arah visualnya **Buku Lapangan**: lembar kertas, pelat kamera hitam, headword
serif untuk isyarat, dan metrik sebagai alat ukur. Bukan dashboard kartu.
Aturan intinya: jangan tampilkan tebakan saat bukti belum cukup.

## Menjalankan

Butuh Node.js 18+.

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # cek TypeScript + build produksi ke dist/
npm run preview  # pratinjau hasil build
```

## Yang sudah dimock

- Dua rute: `#/` realtime dan `#/model` perbandingan.
- Kamera `getUserMedia`, pilih perangkat, mirror preview, dan fallback simulasi
  kalau izin ditolak atau kamera tidak tersedia.
- Buffer 16 tick, gerbang `buffer 16 + tangan terdeteksi pada 4 frame terakhir`
  (mock memakai 4 tick inferensi), debounce 3, dan reset debounce saat jumlah tangan
  berubah. Skenario demo memuat jebakan nyata `E` → `B`.
- Status `disabled`, `waiting`, `tentative`, `stable`, dan `stale`; stream bisa
  ditahan 3 detik dari panel pengaturan untuk melihat state stale.
- Confidence selalu disertai `selisih` dan dua pembacaan lain. `selisih < 0,15`
  ditandai `ragu`, walau confidence absolut tinggi.
- Transkrip hanya menerima isyarat stabil, menggabungkan label berulang menjadi
  `×n`, menyisipkan pemisah saat mode berubah, serta mendukung bersihkan inline
  dan ekspor CSV.
- Pengaturan: mode, model frame, model keypoint, debounce 2–5, ambang confidence,
  TTS `id-ID`, mirror, kamera, dan tema kertas/malam. `Esc` menutup popover.
- Shortcut: `Space` mulai/hentikan kamera, `R` reset buffer, `M` mirror, `T` TTS.
- Tabel `/model` memakai `—` dan status `menunggu`; tidak ada angka contoh yang
  dipalsukan.

## Yang belum dikerjakan

- Transport realtime (WebSocket atau HTTP pendek) dan backend FastAPI.
- Overlay landmark dari hasil deteksi sungguhan. Saat kamera asli aktif, overlay
  hanya menunggu backend; diagram tangan tampil pada mode simulasi.
- Metrik `/model` dari ekspor evaluasi Section 15.
- State `model hilang`, `backend mati`, dan `deploy_bundle tidak ditemukan` masih
  berupa rencana di `design.md`.
- Self-host font. Untuk demo, font masih dimuat dari Google Fonts.

## Struktur

```text
src/
├── App.tsx                 # komposisi rute realtime + popover pengaturan
├── app/                    # shell dan hash router
├── components/             # kamera, entri isyarat, transkrip, alat ukur, model
├── hooks/                  # kamera, stream prediksi mock, sesi, timer
├── lib/                    # kontrak data, label beku, format, skenario mock
└── styles/                 # token, layout, dan lapisan koreksi
```

## Hubungan dengan Phase 1

Phase 1 memakai Streamlit lokal (`../app_lokal.py`).

Rencana Phase 2:

```text
React (Vercel)  →  FastAPI (Render / Azure Container Apps)  →  .pth + MediaPipe
```

- React tidak bisa membaca `.pth`; backend Python wajib.
- TTS memakai `speechSynthesis` browser (`id-ID`), hanya saat isyarat stabil.
- Webcam → buffer 16 frame → stream 6 Hz → JSON label, top-3, selisih, latency.
- Hosting ditunda sampai pipeline lokal stabil.
