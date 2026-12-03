import { useEffect, useMemo, useRef, useState } from "react";
import { LABELS } from "../../lib/labels";
import { SearchIcon } from "../Icons";

interface SignIndexProps {
  currentLabel: string | null;
}

export function SignIndex({ currentLabel }: SignIndexProps) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(true);
  const touched = useRef(false);

  useEffect(() => {
    if (!touched.current && currentLabel) setOpen(false);
  }, [currentLabel]);

  const groups = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const filtered = needle
      ? LABELS.filter((item) => item.label.toLowerCase().includes(needle))
      : LABELS;
    return {
      abjad: filtered.filter((item) => item.category === "abjad"),
      kata: filtered.filter((item) => item.category === "kata"),
    };
  }, [query]);

  const total = groups.abjad.length + groups.kata.length;

  return (
    <section className="index" aria-labelledby="index-heading">
      <div className="index__head">
        <button
          type="button"
          className="index__toggle"
          aria-expanded={open}
          aria-controls="sign-index-body"
          onClick={() => {
            touched.current = true;
            setOpen((value) => !value);
          }}
        >
          <span className="section-title" id="index-heading">
            DAFTAR ISYARAT
          </span>
          <span className="index__count num">46</span>
          <svg
            width="10"
            height="10"
            viewBox="0 0 10 10"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d={open ? "M2 7l3-4 3 4" : "M2 3l3 4 3-4"} />
          </svg>
        </button>

        {open ? (
          <div className="index__search">
            <SearchIcon />
            <label className="sr-only" htmlFor="sign-search">
              Cari isyarat
            </label>
            <input
              id="sign-search"
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Cari isyarat"
              autoComplete="off"
            />
          </div>
        ) : null}
      </div>

      {open ? (
        <div id="sign-index-body">
          {groups.abjad.length > 0 ? (
            <div className="index__group">
              <span className="index__group-label">abjad</span>
              <div className="index__items">
                {groups.abjad.map((item) => (
                  <span
                    key={item.label}
                    className={
                      item.label === currentLabel
                        ? "index__item is-current"
                        : "index__item"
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
            <div className="index__group">
              <span className="index__group-label">kata</span>
              <div className="index__items">
                {groups.kata.map((item) => (
                  <span
                    key={item.label}
                    className={
                      item.label === currentLabel
                        ? "index__item is-current"
                        : "index__item"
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
            <p className="index__empty">Isyarat tidak ditemukan.</p>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
