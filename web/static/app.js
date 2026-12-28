const byId = (id) => document.getElementById(id);
const form = byId("analysis-form");
const sentence = byId("sentence");
const target = byId("target");
const model = byId("model");
const submit = byId("submit");
const results = byId("results");
const download = byId("download");
const message = byId("form-message");
const emptyResult = results.firstElementChild.cloneNode(true);
const percentage = new Intl.NumberFormat("en", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });
const benchmarkPercentage = new Intl.NumberFormat("en", { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });

const examples = {
  restaurant: {
    sentence: "The food was delicious, but the service was painfully slow.",
    targets: ["food", "service"],
  },
  laptop: {
    sentence: "The screen is sharp, but the battery life is disappointing.",
    targets: ["screen", "battery life"],
  },
  twitter: {
    sentence: "Finally tried the update. The new search is surprisingly fast.",
    targets: ["search"],
  },
};

let targets = [];
let availableModels = [];
let lastResult = null;
let running = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function fetchJson(path, options) {
  const response = await fetch(path, options);
  if (!response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("The server did not return a JSON response.");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status}).`);
  return data;
}

function setMessage(text = "", isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

function renderTargets() {
  const chips = targets.map((value, index) => {
    const chip = element("li", value);
    const remove = element("button", "×");
    remove.type = "button";
    remove.disabled = running;
    remove.setAttribute("aria-label", `Remove ${value}`);
    remove.addEventListener("click", () => {
      targets.splice(index, 1);
      renderTargets();
      target.focus();
    });
    chip.append(remove);
    return chip;
  });
  byId("target-list").replaceChildren(...chips);
}

function addTarget() {
  const value = target.value.trim();
  if (!value) return true;
  if ([...value].length > 120) {
    setMessage("Each target must be 120 characters or fewer.", true);
    return false;
  }
  if (targets.length >= 12) {
    setMessage("You can analyze up to 12 targets at a time.", true);
    return false;
  }
  if (targets.some((item) => item.toLowerCase() === value.toLowerCase())) {
    setMessage("That target is already in the list.", true);
    return false;
  }
  targets.push(value);
  target.value = "";
  setMessage();
  renderTargets();
  return true;
}

function updateCounter() {
  byId("sentence-count").textContent = `${sentence.value.length.toLocaleString("en")} / 2,000`;
}

function updateModel() {
  const selected = availableModels.find((item) => item.id === model.value);
  const labels = selected?.classes === 4 ? "Negative, neutral, positive, conflict" : "Negative, neutral, positive";
  byId("model-help").textContent = selected
    ? labels
    : "A local checkpoint is required to run an analysis.";
  submit.disabled = running || !selected?.checkpoint_present;
}

function resetResults() {
  lastResult = null;
  download.hidden = true;
  results.replaceChildren(emptyResult.cloneNode(true));
}

function useExample(example) {
  sentence.value = example.sentence;
  target.value = "";
  targets = [...example.targets];
  updateCounter();
  renderTargets();
  resetResults();
  setMessage();
}

function setRunning(value) {
  running = value;
  for (const input of [sentence, target, byId("add-target"), byId("clear"), ...document.querySelectorAll("[data-example]")]) {
    input.disabled = value;
  }
  model.disabled = value || !availableModels.some((item) => item.checkpoint_present);
  byId("analysis-form").setAttribute("aria-busy", String(value));
  renderTargets();
  updateModel();
}

function highlightSentence(result) {
  const characters = [...result.sentence];
  const spans = result.targets
    .filter((item) => !item.error)
    .map((item) => item.span)
    .sort(([left], [right]) => left - right);
  const merged = [];
  for (const [start, end] of spans) {
    const last = merged.at(-1);
    if (last && start <= last[1]) last[1] = Math.max(end, last[1]);
    else merged.push([start, end]);
  }
  const quote = element("blockquote", undefined, "sentence-preview");
  let offset = 0;
  for (const [start, end] of merged) {
    quote.append(characters.slice(offset, start).join(""), element("mark", characters.slice(start, end).join("")));
    offset = end;
  }
  quote.append(characters.slice(offset).join(""));
  return quote;
}

function renderResults(result) {
  const modelName = availableModels.find((item) => item.id === result.model_id)?.name;
  const timing = result.elapsed_ms < 1000 ? `${result.elapsed_ms} ms` : `${(result.elapsed_ms / 1000).toFixed(1)} s`;
  const cards = result.targets.map((item) => {
    const card = element("article", undefined, "result-card");
    const heading = element("div", undefined, "result-heading");
    heading.append(element("h3", item.target));
    card.append(heading);
    if (item.error) {
      card.append(element("p", item.error, "target-error"));
      return card;
    }
    heading.append(element("span", item.prediction, `badge ${item.prediction}`));
    for (const [name, score] of Object.entries(item.probabilities)) {
      const scoreRow = element("div", undefined, `score ${name}`);
      const bar = element("progress");
      bar.max = 1;
      bar.value = score;
      bar.setAttribute("aria-label", `${item.target} ${name} score`);
      scoreRow.append(element("span", name), bar, element("span", percentage.format(score), "score-value"));
      card.append(scoreRow);
    }
    return card;
  });
  results.replaceChildren(element("p", `${modelName} · ${timing}`, "run-details"), highlightSentence(result), ...cards);
  if (result.targets.some((item) => !item.error)) {
    results.append(element("p", "These model scores have not been calibrated.", "model-note"));
  }
  lastResult = result;
  download.hidden = false;
}

async function loadModels() {
  try {
    const data = await fetchJson("/api/models");
    availableModels = data.models;
    const joint = element("optgroup");
    joint.label = "All domains";
    const specialists = element("optgroup");
    specialists.label = "Domain-specific";
    for (const item of availableModels) {
      const option = element("option", item.checkpoint_present ? item.name : `${item.name} · Unavailable`);
      option.value = item.id;
      option.disabled = !item.checkpoint_present;
      const group = item.id.startsWith("all_domains") ? joint : specialists;
      group.append(option);
    }
    model.replaceChildren(joint, specialists);
    const initial = availableModels.find((item) => item.checkpoint_present);
    model.value = initial?.id || "";
    model.disabled = !initial;
    byId("service-status").textContent = initial ? "API online" : "No checkpoints";
    byId("status-dot").classList.toggle("online", Boolean(initial));
  } catch (error) {
    model.replaceChildren(element("option", "Models unavailable"));
    byId("service-status").textContent = "API unavailable";
    setMessage(error.message, true);
  }
  updateModel();
}

async function loadBenchmarks() {
  const body = byId("benchmark-rows");
  try {
    const data = await fetchJson("/api/benchmarks");
    const rows = data.results.map((item) => {
      const row = element("tr");
      const heading = element("th", item.name);
      heading.scope = "row";
      row.append(heading);
      const metrics = [
        item.overall.accuracy,
        item.overall.macro_f1,
        item.neutral_only?.accuracy,
        item.single_vs_multi?.single?.macro_f1,
        item.single_vs_multi?.multi?.macro_f1,
      ];
      row.append(...metrics.map((value) => element("td", value == null ? "—" : benchmarkPercentage.format(value))));
      return row;
    });
    if (!rows.length) throw new Error("No benchmark results are available.");
    body.replaceChildren(...rows);
  } catch (error) {
    const row = element("tr");
    const cell = element("td", error.message);
    cell.colSpan = 6;
    row.append(cell);
    body.replaceChildren(row);
  }
}

sentence.addEventListener("input", updateCounter);
model.addEventListener("change", updateModel);
byId("add-target").addEventListener("click", () => {
  addTarget();
  target.focus();
});
target.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.isComposing) {
    event.preventDefault();
    addTarget();
  }
});
byId("clear").addEventListener("click", () => {
  useExample({ sentence: "", targets: [] });
  sentence.focus();
});
for (const button of document.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => {
    useExample(examples[button.dataset.example]);
    sentence.focus();
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (running || submit.disabled || !addTarget()) return;
  if (!sentence.value.trim() || !targets.length) {
    setMessage("Enter a sentence and at least one target.", true);
    return;
  }
  setRunning(true);
  resetResults();
  results.setAttribute("aria-busy", "true");
  results.querySelector("h3").textContent = "Analyzing sentiment";
  results.querySelector("p").textContent = "The first request for a model may take longer while its checkpoint loads.";
  setMessage("Analysis in progress…");
  try {
    const result = await fetchJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: model.value, sentence: sentence.value, targets }),
    });
    renderResults(result);
    setMessage();
  } catch (error) {
    resetResults();
    setMessage(error.message, true);
  } finally {
    results.removeAttribute("aria-busy");
    setRunning(false);
  }
});

download.addEventListener("click", () => {
  if (!lastResult) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(lastResult, null, 2)], { type: "application/json" }));
  const link = element("a");
  link.href = url;
  link.download = `tdbert-${lastResult.model_id}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

function updateNavigation() {
  const section = location.hash === "#benchmarks" ? "#benchmarks" : "#analysis";
  for (const link of document.querySelectorAll(".sidebar nav a")) {
    const current = link.hash === section;
    link.classList.toggle("active", current);
    if (current) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}

window.addEventListener("hashchange", updateNavigation);
updateNavigation();
useExample(examples.restaurant);
loadModels();
loadBenchmarks();
