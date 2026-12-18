/** Colour of a 0-100 score: green from 80, amber from 60, red below. */
export function scoreTone(value: number | null): { stroke: string; text: string } {
  if (value === null) return { stroke: "stroke-slate-300", text: "text-slate-400" };
  if (value >= 80) return { stroke: "stroke-emerald-500", text: "text-emerald-700" };
  if (value >= 60) return { stroke: "stroke-amber-500", text: "text-amber-700" };
  return { stroke: "stroke-rose-500", text: "text-rose-700" };
}

interface ScoreRingProps {
  /** 0-100, or null when there is no score. */
  value: number | null;
  label: string;
  size?: number;
  /** Greyed out: the score is shown but should not be trusted as it is. */
  muted?: boolean;
}

export function ScoreRing({ value, label, size = 120, muted = false }: ScoreRingProps) {
  const stroke = Math.max(6, size / 12);
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;
  const clamped = value === null ? 0 : Math.min(100, Math.max(0, value));
  const tone = scoreTone(muted ? null : value);

  return (
    <figure className="flex flex-col items-center gap-2">
      <div className="relative" style={{ width: size, height: size }}>
        <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="-rotate-90" aria-hidden="true">
          <circle cx={size / 2} cy={size / 2} r={radius} fill="none" strokeWidth={stroke} className="stroke-slate-100" />
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            strokeWidth={stroke}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={circumference * (1 - clamped / 100)}
            className={`${tone.stroke} transition-[stroke-dashoffset] duration-700`}
          />
        </svg>
        <span
          className={`absolute inset-0 flex items-center justify-center font-semibold tabular-nums ${tone.text}`}
          style={{ fontSize: size / 4 }}
        >
          {value === null ? "–" : Math.round(value)}
        </span>
      </div>
      <figcaption className="text-sm font-medium text-slate-600">{label}</figcaption>
      <span className="sr-only">
        {label}: {value === null ? "no score" : `${Math.round(value)} out of 100`}
      </span>
    </figure>
  );
}
