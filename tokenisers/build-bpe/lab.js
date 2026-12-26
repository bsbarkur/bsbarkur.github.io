(() => {
  "use strict";

  const root = document.getElementById("merge-lab");
  if (!root) return;
  const BUDGET = 11;
  const samples = ["rain", "rain", "rainy", "ಮಳೆ", "ಮಳೆ", "ಮಳೆಗೆ"];
  const encoder = new TextEncoder();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const bytes = text => Array.from(encoder.encode(text));
  const equalPair = (a, b) => a[0] === b[0] && a[1] === b[1];

  function replace(ids, pair, id) {
    const result = [];
    for (let i = 0; i < ids.length; i++) {
      if (ids[i] === pair[0] && ids[i + 1] === pair[1]) {
        result.push(id);
        i++;
      } else result.push(ids[i]);
    }
    return result;
  }

  function train(texts) {
    let documents = texts.map(bytes);
    const vocabulary = Array.from({ length: 256 }, (_, id) => [id]);
    const rules = [];
    for (let rank = 0; rank < BUDGET; rank++) {
      const counts = new Map();
      for (const ids of documents) {
        for (let i = 0; i + 1 < ids.length; i++) {
          const pair = [ids[i], ids[i + 1]];
          const key = pair.join(",");
          if (!counts.has(key)) counts.set(key, { pair, count: 0 });
          counts.get(key).count++;
        }
      }
      let best;
      for (const candidate of counts.values()) {
        if (!best || candidate.count > best.count) best = candidate;
      }
      if (!best) break;
      const id = 256 + rank;
      const before = documents;
      documents = before.map(ids => replace(ids, best.pair, id));
      vocabulary.push([...vocabulary[best.pair[0]], ...vocabulary[best.pair[1]]]);
      rules.push({ ...best, id, before, after: documents });
    }
    return { texts, rules, vocabulary };
  }

  function encode(text, model, count) {
    return model.rules.slice(0, count).reduce((ids, rule) => replace(ids, rule.pair, rule.id), bytes(text));
  }

  const models = {
    balanced: train(samples),
    heavy: train([...Array.from({ length: 5 }, () => samples.slice(0, 3)).flat(), ...samples.slice(3)])
  };
  let preset = "balanced";
  let step = 0;
  let inspected = "ಮಳೆ";
  let testText = "rains ಮಳೆಯು";

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(text, action, className) {
    const node = element("button", className, text);
    node.type = "button";
    node.addEventListener("click", action);
    return node;
  }

  function piece(raw) {
    try {
      const text = decoder.decode(new Uint8Array(raw));
      if (/[\u0000-\u001f\u007f-\u009f]/u.test(text)) throw new Error("Control byte");
      return { text: text.replace(/ /g, "␠"), isBytes: false };
    } catch {
      return { text: raw.map(byte => `0x${byte.toString(16).toUpperCase().padStart(2, "0")}`).join(" "), isBytes: true };
    }
  }

  function token(id, model, highlighted = false) {
    const label = piece(model.vocabulary[id]);
    const node = element("span", `bpe-token${label.isBytes ? " bpe-bytes" : ""}${highlighted ? " bpe-highlight" : ""}`);
    const text = element("span", "bpe-piece", label.text);
    if (!label.isBytes && /[\u0c80-\u0cff]/u.test(label.text)) text.lang = "kn";
    node.append(text, element("span", "bpe-id", `ID ${id}`));
    node.title = `ID ${id}: ${model.vocabulary[id].map(byte => byte.toString(16).toUpperCase().padStart(2, "0")).join(" ")}`;
    return node;
  }

  function strip(ids, model, highlights = new Set()) {
    const node = element("div", "bpe-strip");
    ids.forEach((id, index) => node.append(token(id, model, highlights.has(index))));
    return node;
  }

  root.classList.add("bpe-lab");
  const heading = element("div", "bpe-heading");
  heading.append(element("h3", "", "Watch one merge happen"), element("span", "bpe-budget", "256 bytes + 11 merges"));
  const controls = element("div", "bpe-controls");
  const presetLabel = element("label", "", "Training mix");
  const select = element("select");
  select.id = "bpe-preset";
  for (const [value, text] of [["balanced", "Balanced: 3 English + 3 Kannada"], ["heavy", "English-heavy: 15 English + 3 Kannada"]]) {
    const option = element("option", "", text);
    option.value = value;
    select.append(option);
  }
  presetLabel.append(select);
  const jump = button("Jump to merge 4", () => move(3), "bpe-jump");
  controls.append(presetLabel, jump);
  const corpusNote = element("p", "bpe-note");
  const navigation = element("div", "bpe-navigation");
  const previous = button("← Previous", () => move(step - 1));
  const next = button("Next →", () => move(step + 1));
  const reset = button("Reset", () => {
    preset = "balanced";
    select.value = preset;
    inspected = "ಮಳೆ";
    testText = "rains ಮಳೆಯು";
    input.value = testText;
    move(0);
  }, "bpe-reset");
  const rangeLabel = element("label", "bpe-range-label", "Merge number");
  const range = element("input");
  range.type = "range";
  range.min = "1";
  range.max = String(BUDGET);
  range.value = "1";
  range.id = "bpe-step";
  rangeLabel.append(range);
  navigation.append(previous, rangeLabel, next, reset);
  const status = element("p", "bpe-status");
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  const merge = element("div", "bpe-merge");
  const inspection = element("div", "bpe-inspection");
  const wordLabel = element("label", "bpe-word-label", "Inspect a training word");
  const wordSelect = element("select");
  wordSelect.id = "bpe-training-word";
  wordLabel.append(wordSelect);
  const transformation = element("div", "bpe-transformation");
  const changeNote = element("p", "bpe-note");
  inspection.append(wordLabel, transformation, changeNote);
  const history = element("details", "bpe-history");
  const historySummary = element("summary");
  const historyList = element("ol");
  history.append(historySummary, historyList);
  const holdouts = element("div", "bpe-holdouts");
  holdouts.append(element("h4", "", "Encode words the trainer never saw"), element("p", "bpe-note", "These strips replay the learned rules through the selected merge, in order. Training has stopped while these words are encoded."));
  const holdoutResults = element("div", "bpe-holdout-results");
  const inputLabel = element("label", "bpe-input-label", "Try your own text");
  const input = element("input");
  input.id = "bpe-test-text";
  input.type = "text";
  input.maxLength = 160;
  input.value = testText;
  input.spellcheck = false;
  input.setAttribute("aria-describedby", "bpe-input-note");
  inputLabel.append(input);
  const inputNote = element("p", "bpe-note", "Up to 80 characters. Text stays in this page. ␠ marks a space. 0x labels show bytes that do not form a complete UTF-8 character.");
  inputNote.id = "bpe-input-note";
  const customResult = element("div", "bpe-custom-result");
  holdouts.append(holdoutResults, inputLabel, inputNote, customResult);
  root.append(heading, controls, corpusNote, navigation, status, merge, inspection, history, holdouts);

  function renderEncoding(text, container, model) {
    const ids = encode(text, model, step + 1);
    const title = element("div", "bpe-encoding-heading");
    const source = element("span", "bpe-source", text || "Empty text");
    if (/^[\u0c80-\u0cff]+$/u.test(text)) source.lang = "kn";
    title.append(source, element("span", "bpe-count", `${ids.length} ${ids.length === 1 ? "token" : "tokens"} · ${bytes(text).length} bytes`));
    container.replaceChildren(title, strip(ids, model));
  }

  function renderInspection(model, rule) {
    const index = model.texts.indexOf(inspected);
    const before = rule.before[index];
    const after = rule.after[index];
    const marked = new Set();
    for (let i = 0; i + 1 < before.length; i++) {
      if (equalPair([before[i], before[i + 1]], rule.pair)) {
        marked.add(i);
        marked.add(++i);
      }
    }
    const afterMarked = new Set();
    after.forEach((id, i) => { if (id === rule.id) afterMarked.add(i); });
    transformation.replaceChildren();
    for (const [name, ids, marks] of [["Before", before, marked], ["After", after, afterMarked]]) {
      const lane = element("div", "bpe-lane");
      lane.append(element("p", "bpe-lane-title", `${name} · ${ids.length} ${ids.length === 1 ? "token" : "tokens"}`), strip(ids, model, marks));
      transformation.append(lane);
    }
    const replacements = before.length - after.length;
    changeNote.textContent = replacements ? `This rule replaces ${replacements} ${replacements === 1 ? "pair" : "pairs"} in each copy of this word. Highlighted pieces show the change.` : "This pair does not occur in this word, so its tokens stay the same.";
  }

  function render() {
    const model = models[preset];
    const rule = model.rules[step];
    range.value = String(step + 1);
    range.setAttribute("aria-valuetext", `Merge ${step + 1} of ${model.rules.length}`);
    previous.disabled = step === 0;
    next.disabled = step === model.rules.length - 1;
    status.textContent = `Merge ${step + 1} of ${model.rules.length} · ${257 + step} vocabulary entries after this merge`;
    corpusNote.textContent = preset === "balanced" ? "Train on rain × 2, rainy × 1, ಮಳೆ × 2 and ಮಳೆಗೆ × 1. Pair counts never cross document boundaries. Switch the mix at the same merge number to compare." : "Train on rain × 10, rainy × 5, ಮಳೆ × 2 and ಮಳೆಗೆ × 1. Pair counts never cross document boundaries. Switch the mix at the same merge number to compare.";
    const pairView = element("div", "bpe-pair");
    pairView.append(token(rule.pair[0], model), element("span", "bpe-plus", "+"), token(rule.pair[1], model), element("span", "bpe-arrow", "→"), token(rule.id, model, true));
    const explanation = element("div", "bpe-rule-note");
    explanation.append(element("strong", "", `${rule.count} adjacent ${rule.count === 1 ? "occurrence" : "occurrences"}`), element("span", "", `Create ID ${rule.id}. Replace matching pairs from left to right without overlap.`));
    merge.replaceChildren(pairView, explanation);
    wordSelect.replaceChildren();
    for (const text of [...new Set(samples)]) {
      const copies = model.texts.filter(value => value === text).length;
      const option = element("option", "", `${text} · ${copies} ${copies === 1 ? "copy" : "copies"}`);
      option.value = text;
      wordSelect.append(option);
    }
    wordSelect.value = inspected;
    renderInspection(model, rule);
    historySummary.textContent = `Learned rules so far · ${step + 1}`;
    historyList.replaceChildren();
    for (const past of model.rules.slice(0, step + 1)) {
      const li = element("li");
      const left = past.pair.map(id => `${id} ${piece(model.vocabulary[id]).text}`).join(" + ");
      li.append(element("span", "", `${left} → ${past.id} ${piece(model.vocabulary[past.id]).text}`), element("span", "bpe-history-count", `${past.count} counted`));
      historyList.append(li);
    }
    holdoutResults.replaceChildren();
    for (const text of ["rains", "ಮಳೆಯು"]) {
      const row = element("div", "bpe-encoding");
      renderEncoding(text, row, model);
      holdoutResults.append(row);
    }
    renderEncoding(testText, customResult, model);
  }

  function move(value) {
    const model = models[preset];
    step = Math.max(0, Math.min(value, model.rules.length - 1));
    const rule = model.rules[step];
    const chosen = model.texts.indexOf(inspected);
    if (rule.before[chosen].length === rule.after[chosen].length) {
      inspected = model.texts[rule.before.findIndex((ids, i) => ids.length !== rule.after[i].length)];
    }
    render();
  }

  select.addEventListener("change", () => { preset = select.value; move(step); });
  range.addEventListener("input", () => move(Number(range.value) - 1));
  wordSelect.addEventListener("change", () => {
    inspected = wordSelect.value;
    const model = models[preset];
    renderInspection(model, model.rules[step]);
  });
  input.addEventListener("input", () => {
    testText = Array.from(input.value).slice(0, 80).join("");
    if (input.value !== testText) input.value = testText;
    renderEncoding(testText, customResult, models[preset]);
  });
  move(0);
})();
