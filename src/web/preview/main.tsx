import type { ComponentType } from "react";
import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import manifest from "../generated/manifest.json";

type Entry = { name: string; description: string; file: string };

const modules = import.meta.glob<{ default: ComponentType }>("../generated/*.tsx", {
  eager: true,
});

function currentName(): string {
  return window.location.hash.replace(/^#\/?/, "");
}

function Index({ entries }: { entries: Entry[] }) {
  return (
    <main className="min-h-screen bg-white p-8 text-slate-900">
      <h1 className="text-2xl font-bold">Generated fixtures ({entries.length})</h1>
      <p className="mt-2 text-slate-700">
        Click a fixture to see it full-page. Resize the window below 768px to see the mobile
        collapse (md breakpoint).
      </p>
      <ul className="mt-6 flex flex-col gap-4">
        {entries.map((e) => (
          <li key={e.name}>
            <a className="font-semibold text-blue-700 underline" href={`#/${e.name}`}>
              {e.name}
            </a>
            <p className="text-slate-700">{e.description}</p>
          </li>
        ))}
      </ul>
    </main>
  );
}

function App() {
  const [name, setName] = useState(currentName());
  useEffect(() => {
    const onChange = () => setName(currentName());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  const entries = manifest as Entry[];
  const entry = entries.find((e) => e.name === name);
  const mod = entry ? modules[`../generated/${entry.file}`] : undefined;
  if (!entry || !mod) return <Index entries={entries} />;
  const Fixture = mod.default;
  return (
    <>
      <nav className="fixed right-2 top-2 z-50 rounded bg-slate-900 px-3 py-1 text-sm text-white">
        <a className="underline" href="#/">
          ← all fixtures
        </a>{" "}
        · {entry.name}
      </nav>
      <Fixture />
    </>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
