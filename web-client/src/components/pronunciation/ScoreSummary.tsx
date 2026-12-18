import { Card } from "@/components/ui/Card";
import { ScoreRing } from "@/components/ui/ScoreRing";
import type { PronunciationResult } from "@/types/pronunciation";

const SUB_SCORES = [
  { key: "accuracy", label: "Accuracy", hint: "how close each sound is to the expected one" },
  { key: "fluency", label: "Fluency", hint: "speech rate, pauses and hesitations" },
  { key: "prosodic", label: "Prosody", hint: "rhythm, stress and intonation" },
] as const;

function sentence(reason: string): string {
  return reason.charAt(0).toUpperCase() + reason.slice(1);
}

export function ReliabilityWarning({ reasons }: { reasons: string[] }) {
  return (
    <div role="alert" className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900">
      <p className="font-semibold">These scores may not be reliable.</p>
      {reasons.length > 0 && (
        <ul className="mt-1 list-disc space-y-0.5 pl-5">
          {reasons.map((reason) => (
            <li key={reason}>{sentence(reason)}</li>
          ))}
        </ul>
      )}
      <p className="mt-2 text-amber-800">Record again in a quiet place, closer to the microphone, and say the whole sentence.</p>
    </div>
  );
}

export function ScoreSummary({ result }: { result: PronunciationResult }) {
  const { scores, reliable } = result;
  return (
    <Card
      title="Scores"
      description={result.mode === "read" ? "Read sentence, compared with the text you gave" : "Free speech, compared with the transcript"}
      action={
        <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-600">
          {result.mode === "read" ? "Read sentence" : "Free speech"}
        </span>
      }
    >
      {!reliable && (
        <div className="mb-5">
          <ReliabilityWarning reasons={result.reasons} />
        </div>
      )}
      {scores ? (
        <div className="flex flex-col items-center gap-6 sm:flex-row sm:justify-around">
          <ScoreRing value={scores.total} label="Overall" size={148} muted={!reliable} />
          <div className="grid grid-cols-3 gap-4 sm:gap-8">
            {SUB_SCORES.map(({ key, label, hint }) => (
              <div key={key} title={hint}>
                <ScoreRing value={scores[key]} label={label} size={88} muted={!reliable} />
              </div>
            ))}
          </div>
        </div>
      ) : (
        <p className="text-sm text-slate-600">There was not enough speech to score. Try a longer recording.</p>
      )}
      <p className="mt-5 text-xs text-slate-500">
        Scores run from 0 to 100, learned from expert ratings of English learners. A good learner reading is around 80.
      </p>
    </Card>
  );
}
