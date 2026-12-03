import { useMemo, useState } from "react";
import { LABELS } from "../../lib/labels";
import { BackIcon, SearchIcon } from "../Icons";

type CategoryFilter = "all" | "abjad" | "kata";

interface SignDirectoryPageProps {
  currentLabel: string | null;
}

export function SignDirectoryPage({ currentLabel }: SignDirectoryPageProps) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<CategoryFilter>("all");

  const groups = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const filtered = LABELS.filter((item) => {
      if (category !== "all" && item.category !== category) return false;
      if (needle && !item.label.toLowerCase().includes(needle)) return false;
      return true;
    });
    return {
      abjad: filtered.filter((item) => item.category === "abjad"),
      kata: filtered.filter((item) => item.category === "kata"),
    };
  }, [query, category]);

  const total = groups.abjad.length + groups.kata.length;

  return (
    <div className="page">
      <div className="page__head">
        <a className="back" href="#/">
          <BackIcon />
          Kembali ke realtime
        </a>
        <h1 className="page__title">Daftar isyarat</h1>
        <p className="page__note">
          46 kelas BISINDO dari <code>label_map.json</code> yang dikenali sistem: 26 abjad
          (A–Z) dan 20 kata dasar. Ejaan mengikuti label model apa adanya.
        </p>
      </div>

      <div className="dir-toolbar">
        <div className="mode-switch" role="group" aria-label="Filter kategori isyarat">
          <button
            type="button"
            aria-pressed={category === "all"}
            onClick={() => setCategory("all")}
          >
            Semua (46)
          </button>
          <button
            type="button"
            aria-pressed={category === "abjad"}
            onClick={() => setCategory("abjad")}
          >
            Abjad (26)
          </button>
          <button
            type="button"
            aria-pressed={category === "kata"}
            onClick={() => setCategory("kata")}
          >
            Kata (20)
          </button>
        </div>

        <div className="index__search dir-search">
          <SearchIcon />
          <label className="sr-only" htmlFor="dir-sign-search">
            Cari isyarat
          </label>
          <input
            id="dir-sign-search"
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Cari huruf atau kata…"
            autoComplete="off"
          />
        </div>
      </div>

      <div className="dir-body">
        {groups.abjad.length > 0 ? (
          <div className="dir-group">
            <h2 className="section-title">Abjad ({groups.abjad.length})</h2>
            <div className="dir-grid">
              {groups.abjad.map((item) => (
                <span
                  key={item.label}
                  className={
                    item.label === currentLabel ? "dir-chip is-current" : "dir-chip"
                  }
                  aria-current={item.label === currentLabel ? "true" : undefined}
                >
                  {item.label}
                </span>
              ))}
            </div>
          </div>
        ) : null}

        {groups.kata.length > 0 ? (
          <div className="dir-group">
            <h2 className="section-title">Kata ({groups.kata.length})</h2>
            <div className="dir-grid dir-grid--words">
              {groups.kata.map((item) => (
                <span
                  key={item.label}
                  className={
                    item.label === currentLabel ? "dir-chip is-current" : "dir-chip"
                  }
                  aria-current={item.label === currentLabel ? "true" : undefined}
                >
                  {item.label}
                </span>
              ))}
            </div>
          </div>
        ) : null}

        {total === 0 ? (
          <p className="index__empty">Isyarat tidak ditemukan untuk kata kunci tersebut.</p>
        ) : null}
      </div>
    </div>
  );
}
