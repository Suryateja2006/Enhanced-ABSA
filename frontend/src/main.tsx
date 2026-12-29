import { Fragment, useEffect, useState } from "react";
import type { FormEvent } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const apiBase = import.meta.env.DEV
  ? ""
  : (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");
const scoreFormat = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
const examples = [
  { name: "Restaurant", sentence: "The food was delicious, but the service was painfully slow.", targets: ["food", "service"] },
  { name: "Laptop", sentence: "The screen is sharp but the battery is weak.", targets: ["screen", "battery"] },
  { name: "Sarcasm", sentence: "Great battery life. It died before I could save my work.", targets: ["battery life"] },
];

type Health = {
  mode: "local" | "public";
  ready: boolean;
  model: string | null;
  labels: string[];
};

type TargetResult = {
  target: string;
  span?: [number, number];
  error?: string;
  prediction?: string;
  probabilities?: Record<string, number>;
};

type Prediction = {
  model: string;
  sentence: string;
  targets: TargetResult[];
  elapsed_ms: number;
};

async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(apiBase + path, options);
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    throw new Error(data?.error ?? data?.detail ?? "The prediction service returned an unexpected response.");
  }
  return data as T;
}

function post<T>(path: string, payload: object) {
  return api<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

function errorText(error: unknown) {
  return error instanceof Error ? error.message : "The request failed.";
}

function HighlightedSentence({ result }: { result: Prediction }) {
  // Python spans count Unicode code points, so slice an array of code points.
  const characters = Array.from(result.sentence);
  const spans = result.targets
    .flatMap((target) => (!target.error && target.span ? [target.span] : []))
    .sort(([left], [right]) => left - right);
  const merged: [number, number][] = [];
  for (const [start, end] of spans) {
    const previous = merged.at(-1);
    if (previous && start <= previous[1]) previous[1] = Math.max(previous[1], end);
    else merged.push([start, end]);
  }
  return (
    <blockquote className="sentence-preview">
      {merged.map(([start, end], index) => (
        <Fragment key={start}>
          {characters.slice(merged[index - 1]?.[1] ?? 0, start).join("")}
          <mark>{characters.slice(start, end).join("")}</mark>
        </Fragment>
      ))}
      {characters.slice(merged.at(-1)?.[1] ?? 0).join("")}
    </blockquote>
  );
}

function Results({ result }: { result: Prediction }) {
  return (
    <>
      <p className="run-details">{result.model} · {result.elapsed_ms.toLocaleString()} ms</p>
      <HighlightedSentence result={result} />
      {result.targets.map((item) => (
        <article className="result-card" key={item.target}>
          <header className="result-heading">
            <h3>{item.target}</h3>
            {item.prediction && <span className={"badge " + item.prediction}>{item.prediction}</span>}
          </header>
          {item.error && <p className="target-error">{item.error}</p>}
          {Object.entries(item.probabilities ?? {}).map(([label, score]) => (
            <div className={"score " + label} key={label}>
              <span>{label}</span>
              <progress max={1} value={score} aria-label={item.target + " " + label + " score"} />
              <span className="score-value">{scoreFormat.format(score)}</span>
            </div>
          ))}
        </article>
      ))}
      {result.targets.some((item) => !item.error) && (
        <p className="model-note">These model scores have not been calibrated.</p>
      )}
    </>
  );
}

function downloadResult(result: Prediction) {
  const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "tdbert-prediction.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function App() {
  const [sentence, setSentence] = useState(examples[0].sentence);
  const [targets, setTargets] = useState(examples[0].targets);
  const [draft, setDraft] = useState("");
  const [path, setPath] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [connectionError, setConnectionError] = useState(false);
  const [action, setAction] = useState<"load" | "predict" | null>(null);
  const [message, setMessage] = useState("");
  const [modelError, setModelError] = useState("");
  const [result, setResult] = useState<Prediction | null>(null);
  const local = health?.mode === "local" && !apiBase;
  const status = connectionError ? "API unavailable" : health?.ready ? "Model ready" : health ? "Waiting for model" : "Connecting…";

  useEffect(() => {
    const controller = new AbortController();
    api<Health>("/api/health", { signal: controller.signal })
      .then(setHealth)
      .catch(() => {
        if (!controller.signal.aborted) setConnectionError(true);
      });
    return () => controller.abort();
  }, []);

  function replaceInput(nextSentence: string, nextTargets: string[]) {
    setSentence(nextSentence);
    setTargets(nextTargets);
    setDraft("");
    setResult(null);
    setMessage("");
  }

  function withDraft() {
    const target = draft.trim();
    if (!target) return targets;
    if (targets.some((item) => item.toLowerCase() === target.toLowerCase())) {
      throw new Error("Enter each target once.");
    }
    if (targets.length >= 12) throw new Error("Provide up to 12 targets.");
    return [...targets, target];
  }

  function addTarget() {
    try {
      setTargets(withDraft());
      setDraft("");
      setMessage("");
    } catch (error) {
      setMessage(errorText(error));
    }
  }

  async function loadLocalModel(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setAction("load");
    setModelError("");
    try {
      setHealth(await post<Health>("/api/local-model", { path }));
      setResult(null);
    } catch (error) {
      setModelError(errorText(error));
    } finally {
      setAction(null);
    }
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setMessage("");
    try {
      const submittedTargets = withDraft();
      if (!submittedTargets.length) throw new Error("Add a target to analyze.");
      setTargets(submittedTargets);
      setDraft("");
      setAction("predict");
      setResult(null);
      setResult(await post<Prediction>("/api/predict", { sentence, targets: submittedTargets }));
    } catch (error) {
      setMessage(errorText(error));
    } finally {
      setAction(null);
    }
  }

  return (
    <>
      <aside className="sidebar">
        <a className="brand" href="#analysis">
          <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
          <span>TD-BERT<small>Sentiment workspace</small></span>
        </a>
        <nav aria-label="Workspace"><a href="#analysis" className="active" aria-current="location">Analyze</a></nav>
        <div className="sidebar-footer">
          <div><i className={"status-dot" + (health?.ready ? " online" : "")} />{status}</div>
          <small>DeBERTa-v3-base</small>
        </div>
      </aside>
      <main>
        <section id="analysis" aria-labelledby="page-title">
          <header className="page-header">
            <h1 id="page-title">Aspect sentiment analysis</h1>
            <p>See how a sentence feels about each thing it mentions.</p>
          </header>
          <div className="workspace">
            <section className="panel" aria-labelledby="input-title">
              <header className="panel-header">
                <h2 id="input-title">Input</h2>
                <button type="button" className="text-button" disabled={action !== null}
                        onClick={() => replaceInput("", [])}>Clear</button>
              </header>
              <div className="panel-body">
                {local && (
                  <form onSubmit={loadLocalModel}>
                    <label htmlFor="model-path">Model path</label>
                    <div className="model-path">
                      <input id="model-path" value={path} onChange={(event) => setPath(event.target.value)}
                             required maxLength={4096} placeholder="outputs/models/all_domains/best_model.pt"
                             aria-describedby="path-help" disabled={action !== null} />
                      <button className="secondary" disabled={action !== null || !path.trim()}>
                        {action === "load" ? "Loading…" : "Load model"}
                      </button>
                    </div>
                    <p id="path-help" className="field-help">Enter a trusted checkpoint file or inference bundle folder from this computer.</p>
                    {modelError && <p className="message error" role="alert">{modelError}</p>}
                  </form>
                )}
                {health?.ready && <p className="active-model">{health.model} · {health.labels.join(", ")}</p>}
                {connectionError && <p className="message error" role="status">Could not connect to the prediction service.</p>}
                <form onSubmit={analyze}>
                  <div className="label-row">
                    <label htmlFor="sentence">Sentence</label>
                    <span className="counter">{Array.from(sentence).length.toLocaleString()} / 2,000</span>
                  </div>
                  <textarea id="sentence" rows={4} maxLength={2000} placeholder="Paste an English sentence…"
                            value={sentence} onChange={(event) => setSentence(event.target.value)} required />
                  <label htmlFor="target">Targets</label>
                  <div className="target-box">
                    <ul className="chips" aria-label="Selected targets">
                      {targets.map((target) => (
                        <li key={target}>{target}
                          <button type="button" aria-label={"Remove " + target}
                                  onClick={() => setTargets(targets.filter((item) => item !== target))}>×</button>
                        </li>
                      ))}
                    </ul>
                    <div className="target-entry">
                      <input id="target" value={draft} onChange={(event) => setDraft(event.target.value)}
                             placeholder="e.g. service" maxLength={120} aria-describedby="target-help"
                             onKeyDown={(event) => {
                               if (event.key === "Enter" && !event.nativeEvent.isComposing) {
                                 event.preventDefault();
                                 addTarget();
                               }
                             }} />
                      <button type="button" className="secondary" onClick={addTarget}>Add</button>
                    </div>
                  </div>
                  <p id="target-help" className="field-help">Use terms from the sentence. Press Enter to add each one.</p>
                  <button type="submit" className="primary" disabled={!health?.ready || action !== null}>
                    {action === "predict" ? "Analyzing…" : "Analyze sentiment"} <span aria-hidden="true">→</span>
                  </button>
                </form>
                {message && <p className="message error" role="status">{message}</p>}
              </div>
            </section>
            <section className="panel results-panel" aria-labelledby="results-title">
              <header className="panel-header">
                <h2 id="results-title">Results</h2>
                {result && <button type="button" className="text-button" onClick={() => downloadResult(result)}>Download JSON</button>}
              </header>
              <div className="panel-body results-body" aria-live="polite" aria-busy={action === "predict"}>
                {result ? <Results result={result} /> : (
                  <div className="empty">
                    <div className="empty-chart" aria-hidden="true"><i /><i /><i /><i /></div>
                    <h3>{action === "predict" ? "Analyzing sentiment" : health?.ready ? "Ready to analyze" : "Waiting for a model"}</h3>
                    {local && !health?.ready && <p>Load a checkpoint or bundle to start an analysis.</p>}
                  </div>
                )}
              </div>
            </section>
          </div>
          <div className="example-row">
            <span>Try an example</span>
            {examples.map((example) => (
              <button type="button" className="secondary" key={example.name} disabled={action !== null}
                      onClick={() => replaceInput(example.sentence, example.targets)}>{example.name}</button>
            ))}
          </div>
        </section>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
