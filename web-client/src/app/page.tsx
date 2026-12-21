import Link from "next/link";

/** One entry per assessment module. Add the next one here when its page exists. */
const ASSESSMENTS = [
  {
    href: "/speaking-test",
    title: "Speaking test",
    description:
      "Answer one question from each part of the IELTS Speaking test, then get the pronunciation, fluency, vocabulary and grammar of all three answers assessed together.",
  },
  {
    href: "/pronunciation",
    title: "Pronunciation",
    description:
      "Record a sentence or a free answer. Get an overall score with accuracy, fluency and prosody, your fluency features, and see which words and sounds to work on.",
  },
];

export default function Home() {
  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-3xl font-semibold tracking-tight text-slate-900">IELTS Speaking practice</h1>
        <p className="mt-2 max-w-2xl text-slate-600">
          Speak, get feedback, try again. Pick an assessment to start.
        </p>
      </div>
      <ul className="grid gap-4 sm:grid-cols-2">
        {ASSESSMENTS.map((assessment) => (
          <li key={assessment.href}>
            <Link
              href={assessment.href}
              className="group block h-full rounded-xl border border-slate-200 bg-white p-6 shadow-sm transition hover:border-slate-400 hover:shadow focus-visible:outline-2 focus-visible:outline-slate-900"
            >
              <h2 className="flex items-center justify-between text-lg font-semibold text-slate-900">
                {assessment.title}
                <span aria-hidden="true" className="text-slate-400 transition group-hover:translate-x-1 group-hover:text-slate-900">
                  →
                </span>
              </h2>
              <p className="mt-2 text-sm text-slate-600">{assessment.description}</p>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}
