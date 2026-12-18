import type { WordResult } from "@/types/pronunciation";

import { STATUS_LABELS, wordStatus } from "./WordList";

function seconds(value: number | null): string {
  return value === null ? "–" : `${value.toFixed(2)} s`;
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

/** Expected vs heard sounds of one word, sound by sound when the analysis has them. */
export function PhoneDetail({ word }: { word: WordResult }) {
  const status = wordStatus(word);
  const wrongPhones = word.phones.filter((phone) => phone.confidence >= 0.5);
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-xl font-semibold text-slate-900">{word.word}</h3>
        <span className="text-sm text-slate-500">
          {STATUS_LABELS[status]}
          {word.start !== null && ` · ${seconds(word.start)} to ${seconds(word.end)}`}
        </span>
      </div>

      <dl className="grid grid-cols-2 gap-3">
        <div className="rounded-lg bg-slate-50 p-3">
          <dt className="text-xs font-medium uppercase tracking-wide text-slate-500">Expected</dt>
          <dd className="mt-1 font-mono text-lg text-slate-900">/{word.expected}/</dd>
        </div>
        <div className={`rounded-lg p-3 ${status === "ok" || status === "guessed" ? "bg-slate-50" : "bg-rose-50"}`}>
          <dt className="text-xs font-medium uppercase tracking-wide text-slate-500">Heard</dt>
          <dd className="mt-1 font-mono text-lg text-slate-900">{word.heard ? `/${word.heard}/` : "nothing"}</dd>
        </div>
      </dl>

      <p className="text-sm text-slate-600">
        {status === "guessed"
          ? "This word is not in the pronunciation dictionary, so its expected sounds are a guess and it is never marked wrong."
          : status === "missing"
            ? "This word does not seem to have been said."
            : `Probability that an examiner would mark this word wrong: ${percent(word.confidence)}.`}
      </p>

      {word.phones.length > 0 && (
        <table className="w-full text-left text-sm">
          <caption className="sr-only">Sounds of {word.word}</caption>
          <thead className="text-xs uppercase tracking-wide text-slate-500">
            <tr>
              <th scope="col" className="py-1 font-medium">Expected</th>
              <th scope="col" className="py-1 font-medium">Heard</th>
              <th scope="col" className="py-1 font-medium">Probably wrong</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {word.phones.map((phone, i) => {
              const wrong = phone.confidence >= 0.5;
              return (
                <tr key={i} className={wrong ? "text-rose-700" : "text-slate-700"}>
                  <td className="py-1.5 font-mono text-base">{phone.expected}</td>
                  <td className="py-1.5 font-mono text-base">{phone.heard || "—"}</td>
                  <td className="py-1.5">
                    <div className="flex items-center gap-2">
                      <div className="h-1.5 w-20 overflow-hidden rounded-full bg-slate-100">
                        <div
                          className={`h-full rounded-full ${wrong ? "bg-rose-500" : "bg-slate-400"}`}
                          style={{ width: percent(phone.confidence) }}
                        />
                      </div>
                      <span className="tabular-nums text-xs">{percent(phone.confidence)}</span>
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      {word.phones.length > 0 && wrongPhones.length === 0 && status !== "ok" && (
        <p className="text-xs text-slate-500">No single sound stands out: the word as a whole was off.</p>
      )}
    </div>
  );
}
