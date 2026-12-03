interface BufferRuleProps {
  buffer: number;
  total?: number;
}

export function BufferRule({ buffer, total = 16 }: BufferRuleProps) {
  return (
    <div className="buffer">
      <div
        className="buffer__ticks"
        role="img"
        aria-label={`Buffer ${buffer} dari ${total} frame`}
      >
        {Array.from({ length: total }, (_, index) => (
          <span
            key={index}
            className={index < buffer ? "tick tick--on" : "tick"}
            aria-hidden="true"
          />
        ))}
      </div>
      <span className="buffer__count num" aria-hidden="true">
        {buffer}/{total}
      </span>
    </div>
  );
}
