import type { WordResult } from "@/types/pronunciation";

export type WordStatus = "missing" | "mispronounced" | "unclear" | "guessed" | "ok";

export function wordStatus(word: WordResult): WordStatus {
  if (word.missing) return "missing";
  if (word.mispronounced) return "mispronounced";
  if (word.unclear) return "unclear";
  if (word.guessed) return "guessed";
  return "ok";
}

export function isProblem(word: WordResult): boolean {
  return word.missing || word.mispronounced || word.unclear;
}

const STYLES: Record<WordStatus, string> = {
  missing: "bg-rose-50 text-rose-700 line-through decoration-2 ring-1 ring-rose-200 hover:bg-rose-100",
  mispronounced: "bg-rose-50 text-rose-700 ring-1 ring-rose-200 hover:bg-rose-100",
  unclear: "bg-amber-50 text-amber-800 ring-1 ring-amber-200 hover:bg-amber-100",
  guessed: "text-slate-500 underline decoration-dotted underline-offset-4 hover:bg-slate-100",
  ok: "text-slate-800 hover:bg-slate-100",
};

export const STATUS_LABELS: Record<WordStatus, string> = {
  missing: "Not said",
  mispronounced: "Mispronounced",
  unclear: "Unclear",
  guessed: "Not in the dictionary",
  ok: "Fine",
};

interface WordListProps {
  words: WordResult[];
  selected: number | null;
  onSelect: (position: number) => void;
}

/** The words of the recording, problem words highlighted; clicking one shows its sounds. */
export function WordList({ words, selected, onSelect }: WordListProps) {
  if (words.length === 0) return <p className="text-sm text-slate-500">No words were recognized.</p>;
  const statuses = new Set(words.map(wordStatus));
  return (
    <div className="space-y-4">
      <p className="flex flex-wrap gap-x-1 gap-y-2 text-lg leading-relaxed">
        {words.map((word) => {
          const status = wordStatus(word);
          const active = selected === word.position;
          return (
            <button
              key={word.position}
              type="button"
              onClick={() => onSelect(word.position)}
              aria-pressed={active}
              title={STATUS_LABELS[status]}
              className={`rounded-md px-1.5 py-0.5 transition-colors focus-visible:outline-2 focus-visible:outline-slate-900 ${STYLES[status]} ${
                active ? "outline-2 outline-offset-1 outline-slate-900" : ""
              }`}
            >
              {word.word}
            </button>
          );
        })}
      </p>
      <ul className="flex flex-wrap gap-3 text-xs text-slate-500">
        {(["mispronounced", "missing", "unclear", "guessed"] as const)
          .filter((status) => statuses.has(status))
          .map((status) => (
            <li key={status} className="flex items-center gap-1.5">
              <span className={`inline-block rounded px-1.5 ${STYLES[status]}`}>abc</span>
              {STATUS_LABELS[status]}
            </li>
          ))}
      </ul>
    </div>
  );
}
