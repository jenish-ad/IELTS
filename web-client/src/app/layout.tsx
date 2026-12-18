import type { Metadata } from "next";
import Link from "next/link";

import "./globals.css";

export const metadata: Metadata = {
  title: "IELTS Speaking",
  description: "Practise IELTS Speaking and get feedback on your pronunciation.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900 antialiased">
        <header className="border-b border-slate-200 bg-white">
          <nav className="mx-auto flex max-w-5xl items-center justify-between px-4 py-3 sm:px-6">
            <Link href="/" className="font-semibold tracking-tight text-slate-900">
              IELTS Speaking
            </Link>
            <div className="flex gap-5">
              <Link href="/speaking-test" className="text-sm text-slate-600 hover:text-slate-900">
                Speaking test
              </Link>
              <Link href="/pronunciation" className="text-sm text-slate-600 hover:text-slate-900">
                Pronunciation
              </Link>
            </div>
          </nav>
        </header>
        <main className="mx-auto max-w-5xl px-4 py-8 sm:px-6 sm:py-10">{children}</main>
      </body>
    </html>
  );
}
