interface HandOverlayProps {
  hands: number;
  landmarks?: number[][][];
  mirror?: boolean;
}

type Point = [number, number];

const MOCK_LANDMARKS: Point[] = [
  [0, 0],
  [-0.1, -0.02],
  [-0.17, -0.08],
  [-0.22, -0.15],
  [-0.25, -0.22],
  [-0.07, -0.12],
  [-0.09, -0.27],
  [-0.1, -0.4],
  [-0.11, -0.52],
  [0, -0.14],
  [0.01, -0.31],
  [0.01, -0.46],
  [0.01, -0.58],
  [0.07, -0.13],
  [0.09, -0.29],
  [0.1, -0.43],
  [0.11, -0.54],
  [0.14, -0.1],
  [0.17, -0.23],
  [0.18, -0.35],
  [0.19, -0.45],
];

const BONES: Array<[number, number]> = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [0, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [0, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  [5, 9],
  [9, 13],
  [13, 17],
];

function MockHand({
  x,
  y,
  rotate,
  scale,
}: {
  x: number;
  y: number;
  rotate: number;
  scale: number;
}) {
  return (
    <g transform={`translate(${x} ${y}) rotate(${rotate}) scale(${scale})`}>
      {BONES.map(([from, to]) => (
        <line
          key={`${from}-${to}`}
          x1={MOCK_LANDMARKS[from][0]}
          y1={MOCK_LANDMARKS[from][1]}
          x2={MOCK_LANDMARKS[to][0]}
          y2={MOCK_LANDMARKS[to][1]}
          stroke="var(--annotate)"
          strokeWidth="0.006"
          strokeLinecap="round"
          opacity="0.9"
        />
      ))}
      {MOCK_LANDMARKS.map(([px, py], index) => (
        <circle
          key={index}
          cx={px}
          cy={py}
          r="0.011"
          fill="var(--annotate)"
          opacity="0.95"
        />
      ))}
    </g>
  );
}

export function HandOverlay({ hands, landmarks, mirror }: HandOverlayProps) {
  if (landmarks && landmarks.length > 0) {
    return (
      <svg
        className={`plate__diagram${mirror ? " is-mirrored" : ""}`}
        viewBox="0 0 640 480"
        preserveAspectRatio="xMidYMid meet"
        aria-hidden="true"
      >
        {landmarks.map((hand, handIdx) => {
          if (hand.length < 21) return null;
          return (
            <g key={handIdx}>
              {BONES.map(([from, to]) => (
                <line
                  key={`${from}-${to}`}
                  x1={hand[from][0] * 640}
                  y1={hand[from][1] * 480}
                  x2={hand[to][0] * 640}
                  y2={hand[to][1] * 480}
                  stroke="var(--annotate)"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  opacity="0.9"
                />
              ))}
              {hand.map(([px, py], idx) => (
                <circle
                  key={idx}
                  cx={px * 640}
                  cy={py * 480}
                  r="3"
                  fill="var(--annotate)"
                  opacity="0.95"
                />
              ))}
            </g>
          );
        })}
      </svg>
    );
  }

  if (hands < 1) return null;
  return (
    <svg
      className="plate__diagram"
      viewBox="0 0 640 480"
      preserveAspectRatio="xMidYMid meet"
      aria-hidden="true"
    >
      {hands >= 2 ? (
        <>
          <MockHand x={245} y={390} rotate={-7} scale={300} />
          <MockHand x={398} y={390} rotate={7} scale={300} />
        </>
      ) : (
        <MockHand x={320} y={392} rotate={3} scale={310} />
      )}
    </svg>
  );
}
