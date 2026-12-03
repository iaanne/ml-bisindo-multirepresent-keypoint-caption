import { BackIcon } from "../Icons";

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Akuisisi & Buffer",
    desc: "Pratinjau kamera berjalan 30 fps (boleh mirror), sedangkan payload ke server dikirim 6 Hz tanpa mirror agar sesuai orientasi latih. Server mengumpulkan 16 frame merata di dalam buffer.",
  },
  {
    step: "02",
    title: "Dua Representasi Input",
    desc: "Cabang Raw Frame memotong area tangan lalu menormalisasi citra ke 224×224 (ImageNet mean/std). Cabang Keypoint mengekstrak 21 titik sendi per tangan (x, y, z) dengan MediaPipe lalu menormalisasi relatif terhadap pergelangan.",
  },
  {
    step: "03",
    title: "Inferensi & Late Fusion",
    desc: "Model dipilih per mode: Frame (3D CNN, CNN+BiLSTM, Video Swin), Keypoint (BiLSTM+CTC, STARK, SLGTformer), atau Fusion yang menggabungkan probabilitas kedua cabang (soft voting 50:50).",
  },
  {
    step: "04",
    title: "Gerbang Bukti & Debounce",
    desc: "Prediksi baru dihitung jika buffer 16 frame penuh dan tangan terdeteksi di 4 frame terakhir. Tiga pembacaan sama berturut-turut baru menetap sebagai isyarat stabil; perubahan jumlah tangan langsung mereset hitungan.",
  },
];

const RULES = [
  {
    term: "Menunggu bukti",
    detail: "Buffer belum 16 frame atau tangan belum terdeteksi — sistem menolak menebak.",
  },
  {
    term: "Sementara (italic)",
    detail: "Prediksi sudah muncul tetapi belum lolos debounce berturut-turut; tidak dicatat ke transkrip.",
  },
  {
    term: "Ragu (selisih < 0,15)",
    detail: "Selisih probabilitas kandidat #1 dan #2 terlalu tipis, ditandai marigold walau confidence absolut tinggi.",
  },
  {
    term: "Stale (> 2 detik)",
    detail: "Jika aliran data berhenti lebih dari 2 detik, entri terakhir ditahan pada opasitas 60% beserta usianya.",
  },
];

export function MethodologyPage() {
  return (
    <div className="page">
      <div className="page__head">
        <a className="back" href="#/">
          <BackIcon />
          Kembali ke realtime
        </a>
        <h1 className="page__title">Metodologi &amp; alur sistem</h1>
        <p className="page__note">
          Ringkasan arsitektur multi-representasi BISINDO, protokol evaluasi
          Leave-One-Subject-Out (LOSO), dan aturan inferensi realtime.
        </p>
      </div>

      <section className="method-section" aria-labelledby="method-flow-title">
        <h2 className="section-title" id="method-flow-title">
          Alur inferensi realtime
        </h2>
        <div className="method-grid">
          {PIPELINE_STEPS.map((item) => (
            <div className="method-item" key={item.step}>
              <span className="method-item__num num">{item.step}</span>
              <h3 className="method-item__title">{item.title}</h3>
              <p className="method-item__desc">{item.desc}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="method-section" aria-labelledby="method-arch-title">
        <h2 className="section-title" id="method-arch-title">
          Perbandingan dua cabang model
        </h2>
        <div className="method-cols">
          <div className="method-col">
            <h3 className="method-item__title">Cabang Raw Frame</h3>
            <p className="method-item__desc">
              Membaca urutan piksel RGB <code>(B, 16, 3, 224, 224)</code> secara langsung.
              Mencakup <strong>3D CNN</strong>, <strong>CNN + BiLSTM</strong>, dan{" "}
              <strong>Video Swin Transformer</strong>. Menangkap konteks visual penuh termasuk
              orientasi telapak dan ekspresi gerak.
            </p>
          </div>
          <div className="method-col">
            <h3 className="method-item__title">Cabang Keypoint</h3>
            <p className="method-item__desc">
              Membaca koordinat sendi tangan dari MediaPipe tanpa piksel latar. Mencakup{" "}
              <strong>BiLSTM + CTC</strong>, <strong>STARK</strong>, dan{" "}
              <strong>SLGTformer</strong>. Lebih ringan secara komputasi dan tahan terhadap
              perubahan pencahayaan atau latar belakang.
            </p>
          </div>
        </div>
      </section>

      <section className="method-section" aria-labelledby="method-rules-title">
        <h2 className="section-title" id="method-rules-title">
          Aturan keandalan &amp; evaluasi LOSO
        </h2>
        <dl className="method-rules">
          {RULES.map((rule) => (
            <div className="method-rule" key={rule.term}>
              <dt>{rule.term}</dt>
              <dd>{rule.detail}</dd>
            </div>
          ))}
        </dl>
        <p className="model-page__foot">
          Evaluasi offline memakai skema <strong>LOSO (Leave-One-Subject-Out)</strong>:
          satu peraga disisihkan penuh sebagai data uji di tiap fold agar akurasi mengukur
          generalisasi gerakan, bukan pengenalan identitas peraga.
        </p>
      </section>
    </div>
  );
}
