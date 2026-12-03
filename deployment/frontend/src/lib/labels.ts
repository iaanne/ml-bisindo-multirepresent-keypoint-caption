export type LabelCategory = "abjad" | "kata";

export interface LabelInfo {
  label: string;
  category: LabelCategory;
}

/**
 * Salinan beku dari data/label_map.json.
 * Ejaan harus sama persis dengan output model. Jangan "memperbaiki"
 * `terimakasih` atau `sama sama` di UI.
 */
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

const WORDS = [
  "adik",
  "bapak",
  "belajar",
  "halo",
  "ibu",
  "kakak",
  "maaf",
  "makan",
  "minum",
  "sama sama",
  "sekolah",
  "selamat malam",
  "selamat pagi",
  "selamat siang",
  "selamat sore",
  "teman",
  "terimakasih",
  "tidak",
  "tolong",
  "ya",
];

export const LABELS: LabelInfo[] = [
  ...LETTERS.map((label): LabelInfo => ({ label, category: "abjad" })),
  ...WORDS.map((label): LabelInfo => ({ label, category: "kata" })),
];

export const LETTERS_ONLY = LABELS.filter((item) => item.category === "abjad");
export const WORDS_ONLY = LABELS.filter((item) => item.category === "kata");
