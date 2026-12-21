import { Spinner } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { ApiError } from "@/lib/api";
import type { BandCriterion, BandResult, BandState } from "@/types/band";

const CRITERIA: { key: BandCriterion; label: string }[] = [
  { key: "fluency", label: "Fluency" },
  { key: "pronunciation", label: "Pronunciation" },
  { key: "vocabulary", label: "Vocabulary" },
  { key: "grammar", label: "Grammar" },
];

/** Half the width of a criterion's bar, in bands: a criterion rarely moves the band by more. */
const SCALE = 0.5;

/** What to tell the user when the band request fails. */
export function bandErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 0) return `${error.message}. Is the server running?`;
    if (error.status === 503) return "The band model is not trained yet: run ml/band/training/train.py.";
    return `The band estimate failed: ${error.message}.`;
  }
  return "The band estimate failed. Please try again.";
}

function signed(value: number): string {
  return `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(2)}`;
}

/** How far one criterion moved the band from the average: a bar from the centre, right for up, left for down. */
function CriterionBar({ label, value }: { label: string; value: number | undefined }) {
  const missing = value === undefined;
  const v = value ?? 0;
  const width = `${Math.min(Math.abs(v) / SCALE, 1) * 50}%`;
  const up = v >= 0;
  return (
    <div className="grid grid-cols-[7rem_minmax(0,1fr)_3.5rem] items-center gap-3 text-sm">
      <span className="text-slate-700">{label}</span>
      <div className="relative h-2.5 rounded-full bg-slate-100">
        <div className="absolute inset-y-[-3px] left-1/2 w-px bg-slate-300" />
        {!missing && (
          <div
            className={`absolute inset-y-0 rounded-full ${up ? "left-1/2 bg-sky-600" : "right-1/2 bg-rose-500"}`}
            style={{ width }}
          />
        )}
      </div>
      <span className={`text-right tabular-nums ${missing ? "text-slate-400" : "text-slate-700"}`}>
        {missing ? "–" : signed(v)}
      </span>
    </div>
  );
}

function Estimate({ result }: { result: BandResult }) {
  return (
    <div className="space-y-5">
      <div className="flex flex-col gap-6 sm:flex-row sm:items-center">
        <div className="flex flex-col items-center sm:w-44">
          <span
            className={`text-5xl font-semibold tabular-nums ${result.reliable ? "text-slate-900" : "text-slate-400"}`}
          >
            {result.band.toFixed(1)}
          </span>
          <span className="mt-1 text-sm text-slate-500">Overall band</span>
        </div>
        <div className="flex-1 space-y-2.5">
          <p className="text-xs text-slate-500">
            How each criterion moved your band from the average of {result.baseline.toFixed(1)}, in bands
          </p>
          {CRITERIA.map(({ key, label }) => (
            <CriterionBar key={key} label={label} value={result.criteria[key]} />
          ))}
        </div>
      </div>
      {result.warnings.length > 0 && (
        <ul className="list-disc space-y-0.5 rounded-lg border border-amber-300 bg-amber-50 p-3 pl-8 text-sm text-amber-900">
          {result.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function BandEstimate({ state }: { state: BandState }) {
  return (
    <Card
      title="Estimated IELTS band"
      description="From the pronunciation, fluency, vocabulary and grammar results below"
      action={<span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-600">Estimate</span>}
    >
      {state.status === "running" && (
        <p className="flex items-center gap-2 text-sm text-slate-500" aria-live="polite">
          <Spinner className="text-slate-400" />
          Estimating your band…
        </p>
      )}
      {state.status === "failed" && <p className="text-sm text-rose-700">{state.message}</p>}
      {state.status === "done" && <Estimate result={state.result} />}
      <p className="mt-5 text-xs text-slate-500">
        Predicted by a model trained on 73 recorded IELTS Speaking tests of Nepali candidates, bands 5.5 to 8.5. On
        candidates it had not seen, it was off by about a third of a band on average. An examiner scores a whole test
        of three parts: one answer gives a rough estimate.
      </p>
    </Card>
  );
}
