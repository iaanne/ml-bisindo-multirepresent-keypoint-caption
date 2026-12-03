import type { Settings } from "../../lib/contract";

interface ModelBadgeProps {
  settings: Settings;
}

export function ModelBadge({ settings }: ModelBadgeProps) {
  const label =
    settings.mode === "frame"
      ? settings.frameModel
      : settings.mode === "keypoint"
        ? settings.keypointModel
        : `${settings.frameModel} + ${settings.keypointModel}`;

  return (
    <a
      className="model-badge"
      href="#/model"
      title="Bandingkan model"
      aria-label={`Bandingkan model: ${label}`}
    >
      {label}
    </a>
  );
}
