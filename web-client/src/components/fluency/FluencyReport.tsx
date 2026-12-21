import type { ReactNode } from "react";

import { Spinner } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { ScoreRing } from "@/components/ui/ScoreRing";
import { ApiError } from "@/lib/api";
import type { FluencyFeatures, FluencyResult, FluencyState, Pause } from "@/types/fluency";

/** What to tell the user when the fluency request fails. */
export function fluencyErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.status === 0 ? `${error.message}. Is the server running?` : `The fluency analysis failed: ${error.message}.`;
  }
  return "The fluency analysis failed. Please try again.";
}

type MeasureKey = keyof FluencyFeatures;

interface Measure {
  key: MeasureKey;
  label: string;
  format: (value: number) => string;
  hint: string;
  tip: string;
}

/** The scored measures, in the order shown, with what each means and what to do when it is low. */
const MEASURES: Measure[] = [
  {
    key: "mean_length_of_run",
    label: "Run length",
    format: (v) => `${v.toFixed(1)} syllables`,
    hint: "How much you say between pauses and fillers.",
    tip: "Say more between pauses: plan the next idea while you finish the current one, and link ideas with words like \"and\", \"because\" or \"so\".",
  },
  {
    key: "repetitions_per_100_words",
    label: "Repetitions",
    format: (v) => `${v.toFixed(1)} per 100 words`,
    hint: "Words or phrases said twice in a row, like \"I I think\".",
    tip: "Repeating words while you search for the next one shows hesitation. Pause briefly instead, or use a set phrase like \"let me think\".",
  },
  {
    key: "articulation_rate",
    label: "Speaking speed",
    format: (v) => `${v.toFixed(1)} syllables/s`,
    hint: "How fast you speak, not counting pauses.",
    tip: "Your speech is slow. Practise answers on familiar topics aloud until the words come without effort.",
  },
  {
    key: "mid_clause_pauses_per_minute",
    label: "Pauses mid-sentence",
    format: (v) => `${v.toFixed(1)} a minute`,
    hint: "Pauses that break a phrase, as in \"I went to the … market\".",
    tip: "Pause at the end of a phrase or sentence, not in the middle of one. Pauses between ideas sound natural; pauses inside them sound like searching for words.",
  },
  {
    key: "pause_ratio",
    label: "Time silent",
    format: (v) => `${Math.round(v * 100)}% of the answer`,
    hint: "The share of your answer spent in pauses.",
    tip: "A lot of your answer is silence. Keep talking while you think, even with simpler words.",
  },
  {
    key: "long_pauses_per_minute",
    label: "Long pauses",
    format: (v) => `${v.toFixed(1)} a minute`,
    hint: "Silences of a second or more.",
    tip: "Long silences stand out. When you need time, fill it with a phrase like \"that's an interesting question\" rather than silence.",
  },
  {
    key: "fillers_per_minute",
    label: "Fillers",
    format: (v) => `${v.toFixed(1)} a minute`,
    hint: "\"um\", \"uh\", \"er\". A few are normal.",
    tip: "You use many fillers. Try a short silent pause instead of \"um\" or \"uh\".",
  },
  {
    key: "part2_coverage",
    label: "Long turn used",
    format: (v) => `${Math.round(v * 100)}% of 2 minutes`,
    hint: "In Part 2 you should keep talking for up to two minutes.",
    tip: "You stopped well before two minutes. Use every point on the cue card and add an example or a story for each.",
  },
];

/** The weakest measures, below 0.6, at most two: what to work on first. */
function tips(result: FluencyResult): Measure[] {
  return MEASURES.filter((m) => (result.subscores[m.key] ?? 1) < 0.6)
    .sort((a, b) => (result.subscores[a.key] ?? 1) - (result.subscores[b.key] ?? 1))
    .slice(0, 2);
}

/** Bar colour of a 0-1 sub-score, on the same thresholds as the 0-100 scores. */
function barColour(subscore: number): string {
  if (subscore >= 0.8) return "bg-emerald-500";
  if (subscore >= 0.6) return "bg-amber-500";
  return "bg-rose-500";
}

function MeasureRow({ measure, value, subscore }: { measure: Measure; value: number; subscore: number }) {
  return (
    <li className="space-y-1" title={measure.hint}>
      <div className="flex items-baseline justify-between gap-3 text-sm">
        <span className="font-medium text-slate-800">{measure.label}</span>
        <span className="tabular-nums text-slate-600">{measure.format(value)}</span>
      </div>
      <div
        className="h-1.5 rounded-full bg-slate-100"
        role="meter"
        aria-label={measure.label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(subscore * 100)}
      >
        <div
          className={`h-1.5 rounded-full ${barColour(subscore)}`}
          style={{ width: `${Math.max(3, subscore * 100)}%` }}
        />
      </div>
      <p className="text-xs text-slate-500">{measure.hint}</p>
    </li>
  );
}

/** Every scored measure: its value and a bar for its 0-1 sub-score. */
export function MeasureList({
  features,
  subscores,
}: {
  features: Partial<Record<MeasureKey, number | null>>;
  subscores: Partial<Record<MeasureKey, number>>;
}) {
  const shown = MEASURES.filter((m) => subscores[m.key] !== undefined && typeof features[m.key] === "number");
  return (
    <ul className="grid gap-4 sm:grid-cols-2">
      {shown.map((m) => (
        <MeasureRow key={m.key} measure={m} value={features[m.key] as number} subscore={subscores[m.key] ?? 0} />
      ))}
    </ul>
  );
}

/**
 * Each measure averaged over several answers, weighted by answer length, so a long Part 2 answer counts more than a
 * short Part 1 one. Part 2 coverage comes from the Part 2 answer alone.
 */
export function averageMeasures(results: FluencyResult[]): {
  features: Partial<Record<MeasureKey, number>>;
  subscores: Partial<Record<MeasureKey, number>>;
} {
  const features: Partial<Record<MeasureKey, number>> = {};
  const subscores: Partial<Record<MeasureKey, number>> = {};
  for (const m of MEASURES) {
    let weight = 0;
    let value = 0;
    let sub = 0;
    for (const r of results) {
      const v = r.features?.[m.key];
      const s = r.subscores[m.key];
      if (typeof v !== "number" || s === undefined || !r.features) continue;
      const w = r.features.answer_seconds;
      weight += w;
      value += v * w;
      sub += s * w;
    }
    if (weight > 0) {
      features[m.key] = value / weight;
      subscores[m.key] = sub / weight;
    }
  }
  return { features, subscores };
}

function PauseMark({ pause }: { pause: Pause }) {
  const style = pause.long
    ? "bg-rose-100 text-rose-800"
    : pause.kind === "mid_clause"
      ? "bg-amber-100 text-amber-800"
      : "bg-slate-100 text-slate-500";
  const what = pause.long ? "long pause" : pause.kind === "mid_clause" ? "pause mid-sentence" : "pause between ideas";
  // A 0.96 s pause is not a long one: do not let rounding show it as 1.0 s.
  const rounded = Math.round(pause.duration * 10) / 10;
  const shown = (!pause.long && rounded >= 1 ? 0.9 : rounded).toFixed(1);
  return (
    <span className={`mx-0.5 rounded px-1 text-xs tabular-nums ${style}`} title={`${what}, ${pause.duration.toFixed(2)} s`}>
      {shown}s
    </span>
  );
}

/** The transcript with each pause shown where it happened, and fillers and repetitions highlighted. */
function MarkedTranscript({ result }: { result: FluencyResult }) {
  const words = result.transcript.words;
  const pauses = [...result.pauses].sort((a, b) => a.start - b.start);
  const fillerStarts = new Set(result.fillers.map((f) => f.start));
  // Strictly before the end: a Parakeet word ends where the next one starts.
  const repeated = (start: number) => result.repetitions.some((r) => start >= r.start && start < r.end);

  const parts: ReactNode[] = [];
  let next = 0;
  words.forEach((word, index) => {
    while (next < pauses.length && (pauses[next].start + pauses[next].end) / 2 < word.start) {
      parts.push(<PauseMark key={`p${next}`} pause={pauses[next]} />);
      next += 1;
    }
    const filler = fillerStarts.has(word.start);
    const style = filler
      ? "rounded bg-violet-100 px-0.5 text-violet-800"
      : repeated(word.start)
        ? "underline decoration-rose-400 decoration-wavy underline-offset-4"
        : "";
    parts.push(
      <span key={`w${index}`}>
        <span className={style}>{word.word}</span>{" "}
      </span>,
    );
  });
  return <p className="leading-loose text-slate-800">{parts}</p>;
}

function Legend() {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-500">
      <li><span className="rounded bg-amber-100 px-1 text-amber-800">0.4s</span> pause mid-sentence</li>
      <li><span className="rounded bg-rose-100 px-1 text-rose-800">1.2s</span> long pause</li>
      <li><span className="rounded bg-slate-100 px-1 text-slate-500">0.5s</span> pause between ideas</li>
      <li><span className="rounded bg-violet-100 px-1 text-violet-800">uh</span> filler</li>
      <li><span className="underline decoration-rose-400 decoration-wavy underline-offset-4">word</span> repeated</li>
    </ul>
  );
}

function FluencyBody({ state }: { state: FluencyState }) {
  if (state.status === "done") {
    const { result } = state;
    if (result.score === null || !result.features) {
      return <p className="text-sm text-slate-500">No speech was recognized to measure.</p>;
    }
    return <FluencyDetail result={result} features={result.features} />;
  }
  if (state.status === "failed") {
    return (
      <p role="alert" className="text-sm text-rose-700">
        {state.message}
      </p>
    );
  }
  return (
    <p className="flex items-center gap-2 text-sm text-slate-500">
      <Spinner className="text-slate-400" /> Measuring your fluency…
    </p>
  );
}

/** Fluency of one answer: score, the measures behind it, what to work on, and where the pauses fell. */
export function FluencyReport({ state }: { state: FluencyState }) {
  return (
    <Card
      title="Fluency features"
      description="Pauses, fillers, speed and repetitions, measured from your recording. Separate from the pronunciation scores."
    >
      <FluencyBody state={state} />
    </Card>
  );
}

function FluencyDetail({ result, features }: { result: FluencyResult; features: FluencyFeatures }) {
  const advice = tips(result);
  return (
    <div className="space-y-6">
      {!result.reliable && (
        <p className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900">
          This answer is short, so the measures below are rough. Answers of 15 seconds or more give a steadier result.
        </p>
      )}
      <div className="grid items-start gap-6 md:grid-cols-[auto_minmax(0,1fr)]">
        <div className="flex flex-col items-center gap-2">
          <ScoreRing value={(result.score ?? 0) * 100} label="Fluency features" size={120} muted={!result.reliable} />
          <p className="text-center text-xs text-slate-500">
            {features.word_count} words in {Math.round(features.answer_seconds)} s
          </p>
        </div>
        <MeasureList features={features} subscores={result.subscores} />
      </div>
      {advice.length > 0 && (
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Work on</p>
          <ul className="mt-1 space-y-1.5">
            {advice.map((m) => (
              <li key={m.key} className="text-sm text-slate-700">
                <span className="font-medium text-slate-900">{m.label}.</span> {m.tip}
              </li>
            ))}
          </ul>
        </div>
      )}
      <div className="space-y-2">
        <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Where you paused</p>
        <Legend />
        <MarkedTranscript result={result} />
      </div>
    </div>
  );
}
