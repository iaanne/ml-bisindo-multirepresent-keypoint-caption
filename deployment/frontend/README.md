# Phase 2 — React Frontend (belum diimplementasikan)

Dokumen desain frontend React ada di:

```text
design.md
```

Isinya mencakup arah visual, layout, komponen, tipografi, warna, aturan realtime,
data contract, dan acceptance criteria.

Arah visualnya **Buku Lapangan**: lembar kertas, pelat kamera hitam, headword
serif untuk isyarat, dan metrik sebagai alat ukur. Bukan dashboard kartu.
Aturan intinya: jangan tampilkan tebakan saat bukti belum cukup.

Phase 1 memakai Streamlit lokal (`../app_lokal.py`).

Rencana Phase 2:

```
React (Vercel)  →  FastAPI (Render / Azure Container Apps)  →  .pth + MediaPipe
```

- React tidak bisa membaca `.pth`; backend Python wajib.
- TTS memakai `speechSynthesis` browser (`id-ID`), hanya saat isyarat stabil.
- Webcam → buffer 16 frame → stream 6 Hz → JSON label, top-3, selisih, latency.
- Hosting ditunda sampai pipeline lokal stabil.
