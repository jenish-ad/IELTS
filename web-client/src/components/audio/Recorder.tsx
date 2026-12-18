"use client";

import { useEffect } from "react";

import { Button } from "@/components/ui/Button";
import { type Recording, useRecorder } from "@/hooks/useRecorder";

function clock(seconds: number): string {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

const BARS = 24;

/** Live input level, as a row of bars that light up from the left. */
function LevelMeter({ level, active }: { level: number; active: boolean }) {
  const lit = Math.round(level * BARS);
  return (
    <div className="flex h-8 flex-1 items-center gap-0.5" aria-hidden="true">
      {Array.from({ length: BARS }, (_, i) => (
        <span
          key={i}
          className={`w-full rounded-sm transition-[height,background-color] duration-75 ${
            active && i < lit ? (i > BARS * 0.85 ? "bg-rose-500" : "bg-emerald-500") : "bg-slate-200"
          }`}
          style={{ height: active && i < lit ? `${40 + (i / BARS) * 60}%` : "30%" }}
        />
      ))}
    </div>
  );
}

interface RecorderProps {
  /** Called with every new recording, and with null when a new one starts. */
  onRecorded: (recording: Recording | null) => void;
  maxSeconds?: number;
  disabled?: boolean;
}

/** Microphone recorder with a live level meter. Shared by every assessment page. */
export function Recorder({ onRecorded, maxSeconds = 120, disabled = false }: RecorderProps) {
  const { status, level, elapsed, recording, error, start, stop } = useRecorder({ maxSeconds });
  const recordingNow = status === "recording";

  useEffect(() => {
    onRecorded(recording);
  }, [recording, onRecorded]);

  return (
    <div className="space-y-2">
      <div className="flex items-center gap-4">
        {recordingNow ? (
          <Button variant="danger" onClick={stop} className="w-32">
            <span className="size-2.5 rounded-sm bg-white" aria-hidden="true" />
            Stop
          </Button>
        ) : (
          <Button onClick={start} disabled={disabled} loading={status === "requesting"} className="w-32">
            {status !== "requesting" && <span className="size-2.5 rounded-full bg-rose-500" aria-hidden="true" />}
            {recording ? "Record again" : "Record"}
          </Button>
        )}
        <LevelMeter level={level} active={recordingNow} />
        <span className="w-24 text-right text-sm tabular-nums text-slate-500" aria-live="polite">
          {recordingNow ? `${clock(elapsed)} / ${clock(maxSeconds)}` : recording ? clock(recording.seconds) : "0:00"}
        </span>
      </div>
      {error && <p className="text-sm text-rose-600">{error}</p>}
    </div>
  );
}
