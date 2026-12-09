import type { ModelCatalog } from "../../hooks/useModelCatalog";

interface FoldPickerProps {
  catalog: ModelCatalog;
}

/**
 * Dropdown fold dan subjek uji yang selalu terlihat di header.
 * Satu fold = satu peraga yang disisihkan sebagai data uji, jadi memilih fold
 * berarti memilih bobot model yang tidak pernah melihat peraga itu saat latihan.
 */
export function FoldPicker({ catalog }: FoldPickerProps) {
  const disabled = catalog.switching || catalog.folds.length === 0;

  return (
    <label className="fold-picker" htmlFor="fold-select-header">
      <span className="fold-picker__label">Subjek uji</span>
      <select
        id="fold-select-header"
        className="fold-picker__select"
        value={catalog.fold}
        disabled={disabled}
        title="Pilih fold dan peraga yang dipakai sebagai data uji"
        onChange={(event) => void catalog.selectFold(Number(event.target.value))}
      >
        {catalog.folds.length === 0 ? (
          <option value={catalog.fold}>
            {catalog.subject ?? "—"} · fold {catalog.fold}
          </option>
        ) : (
          catalog.folds.map((item) => (
            <option
              key={item.fold}
              value={item.fold}
              disabled={!item.available}
              title={`${item.subject ?? "?"} · fold ${item.fold} · ${item.model_count} model`}
            >
              {item.subject ?? "?"} · fold {item.fold}
              {item.available ? "" : " · bobot belum ada"}
            </option>
          ))
        )}
      </select>
    </label>
  );
}
