import { Card } from "@/components/ui/Card";
import type { Transcript } from "@/types/transcript";

interface TranscriptCardProps {
  transcript: Transcript;
}

function seconds(value: number): string {
  return `${value.toFixed(2)} s`;
}

/** What Parakeet heard; hovering a word shows when it was said. */
export function TranscriptCard({ transcript }: TranscriptCardProps) {
  return (
    <Card title="Transcript" description="The words we heard you say. Hover a word to see when you said it.">
      {transcript.words.length === 0 ? (
        <p className="text-sm text-slate-500">No speech was recognized.</p>
      ) : (
        <p className="leading-relaxed text-slate-800">
          {transcript.words.map((word, index) => (
            <span key={index}>
              <span
                title={`${seconds(word.start)} – ${seconds(word.end)}${
                  word.confidence === null ? "" : `, ${Math.round(word.confidence * 100)}% sure`
                }`}
                className="rounded px-0.5 hover:bg-slate-100"
              >
                {word.word}
              </span>{" "}
            </span>
          ))}
        </p>
      )}
    </Card>
  );
}
