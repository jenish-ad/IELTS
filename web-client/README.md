# web-client

Next.js 15 (App Router, TypeScript strict, Tailwind). Pages: `/` (the assessments) and `/pronunciation`.

```bash
cp ../.env.example ../.env   # once, at the repository root (shared with the server): NEXT_PUBLIC_API_URL
npm install
npm run dev                  # http://localhost:3000
npm run lint && npm run build
```

- `src/app/<name>/`: one page per assessment.
- `src/components/ui/`, `src/components/audio/`: shared components. `Recorder` records the microphone and shows a
  live level meter.
- `src/components/<name>/`: one folder per assessment.
- `src/lib/api.ts`: the typed client.
- `src/types/<name>.ts`: the response types, mirroring `server/app/schemas/<name>.py`.

Recording uses MediaRecorder: webm/opus in Chrome and Firefox, mp4 (sent as `.m4a`) in Safari. The microphone
needs a secure context: `localhost` or HTTPS.
