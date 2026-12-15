import type { ComponentType } from "react";
import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import manifest from "../generated/manifest.json";

type Entry = { name: string; description: string; file: string; sketch?: string };

const modules = import.meta.glob<{ default: ComponentType }>("../generated/*.tsx", {
  eager: true,
});

const sketchAssets = import.meta.glob<string>("../generated/*_sketch.{jpg,jpeg,png}", {
  eager: true,
  import: "default",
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
  const [sideBySide, setSideBySide] = useState(true);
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
  const sketchUrl = entry.sketch ? sketchAssets[`../generated/${entry.sketch}`] : undefined;
  const showSplit = Boolean(sketchUrl) && sideBySide;

  return (
    <>
      <nav className="fixed right-2 top-2 z-50 flex items-center gap-2 rounded bg-slate-900 px-3 py-1 text-sm text-white shadow">
        <a className="underline" href="#/">
          ← all fixtures
        </a>
        <span>· {entry.name}</span>
        {sketchUrl && (
          <button
            type="button"
            className="ml-1 rounded bg-slate-700 px-2 py-0.5 text-xs hover:bg-slate-600"
            onClick={() => setSideBySide((v) => !v)}
          >
            {showSplit ? "Full render" : "Side-by-side"}
          </button>
        )}
      </nav>
      {showSplit ? (
        <div className="grid min-h-screen grid-cols-1 bg-slate-100 md:grid-cols-2">
          <aside className="flex flex-col border-b border-slate-300 bg-slate-50 p-4 md:border-b-0 md:border-r">
            <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
              Original sketch ({entry.name})
            </p>
            <img
              src={sketchUrl}
              alt={`Original sketch ${entry.name}`}
              className="max-h-[90vh] w-full object-contain"
            />
          </aside>
          <section className="overflow-auto bg-white">
            <Fixture />
          </section>
        </div>
      ) : (
        <Fixture />
      )}
    </>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
