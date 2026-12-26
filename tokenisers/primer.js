(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const make = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const number = value => new Intl.NumberFormat('en-US').format(value);
  const precise = value => Number.isFinite(value) ? value.toFixed(2) : 'n/a';
  const wordCount = text => text.trim() ? text.trim().split(/\s+/u).length : 0;
  const strip = (tokens, language) => {
    const list = make('div', 'token-strip');
    list.setAttribute('aria-label', `${language} token pieces and IDs`);
    tokens.forEach((item, index) => {
      const raw = String(item.text);
      const piece = /^<0x/i.test(raw) ? raw : raw.replaceAll(' ', '␠').replaceAll('\n', '↵').replaceAll('\t', '⇥');
      const token = make('span', `token token-${index % 6}${/^<0x/i.test(raw) ? ' byte-token' : ''}`);
      token.append(make('span', 'token-text', piece), make('span', 'token-id', String(item.id)));
      list.append(token);
    });
    return list;
  };
  const renderSampling = () => {
    const alpha = Number($('sampling-alpha').value);
    $('sampling-value').value = alpha.toFixed(1);
    const shares = [0.99 ** alpha, 0.01 ** alpha];
    const sum = shares[0] + shares[1];
    const build = (label, en, kn) => {
      const row = make('div', 'sampling-row');
      const bar = make('div', 'sampling-track');
      const enBar = make('span', 'sampling-english');
      const knBar = make('span', 'sampling-kannada');
      enBar.style.width = `${en * 100}%`;
      knBar.style.width = `${kn * 100}%`;
      bar.append(enBar, knBar);
      row.append(make('span', 'sampling-row-label', label), bar, make('span', 'sampling-percent', `${(en * 100).toFixed(1)}% / ${(kn * 100).toFixed(1)}%`));
      return row;
    };
    $('sampling-bars').replaceChildren(build('Raw corpus', 0.99, 0.01), build(`Sampled · α = ${alpha.toFixed(1)}`, shares[0] / sum, shares[1] / sum));
  };
  $('sampling-alpha').addEventListener('input', renderSampling);
  $('print-page').addEventListener('click', () => window.print());
  renderSampling();

  const study = window.STUDY;
  if (!study || !Array.isArray(study.models) || !study.models.length || !Array.isArray(study.pairs) || !study.pairs.length) {
    $('study-status').textContent = 'The recorded study data is unavailable. Keep data.js beside this page and reload to view exact counts and pieces.';
    return;
  }
  let pairIndex = 0;
  let modelIndex = Math.max(0, study.models.findIndex(model => /o200k_base/i.test(model.name)));
  let group = 'all';
  let compareIndex = -1;
  const models = study.models;
  const pairs = study.pairs;
  const option = (value, label) => {
    const node = make('option', '', label);
    node.value = String(value);
    return node;
  };
  $('model-select').replaceChildren(...models.map((model, index) => option(index, model.name)));
  $('compare-select').replaceChildren(option(-1, 'No second tokeniser'), ...models.map((model, index) => option(index, model.name)));
  $('pair-select').replaceChildren(...pairs.map((pair, index) => option(index, `${index + 1} · ${pair.group} · ${pair.en}`)));
  $('group-select').replaceChildren(option('all', 'All groups'), ...[...new Set(pairs.map(pair => pair.group))].map(value => option(value, value)));
  if (study.flores) $('group-select').append(option('flores', `FLORES-200 · ${number(study.flores.pairs)} pairs`));
  ['compare-select', 'model-select', 'pair-select', 'group-select', 'previous-pair', 'next-pair'].forEach(id => { $(id).disabled = false; });
  $('model-select').value = String(modelIndex);
  const selectedIndices = () => pairs.flatMap((pair, index) => group === 'all' || pair.group === group ? [index] : []);
  const totals = (model, indices) => group === 'flores' && model.flores ? {...model.flores, knWords: study.flores.knWords, enWords: study.flores.enWords} : indices.reduce((sum, index) => {
    const row = model.rows[index];
    if (!row) return sum;
    sum.kn += row.kn.length;
    sum.en += row.en.length;
    sum.knWords += wordCount(pairs[index].kn);
    sum.enWords += wordCount(pairs[index].en);
    return sum;
  }, {kn: 0, en: 0, knWords: 0, enWords: 0, knChanged: 0, enChanged: 0});
  const renderOpening = () => {
    const model = models.find(item => item.name === 'o200k_base') || models[0];
    const row = model.rows[0];
    if (!row) return;
    $('opening-model').textContent = model.name;
    $('opening-lanes').replaceChildren(...['kn', 'en'].map(language => {
      const lane = make('div', 'opening-lane');
      const input = make('p', 'opening-sentence', pairs[0][language]);
      input.lang = language;
      const arrow = make('div', 'path-arrow', '↓');
      arrow.setAttribute('aria-hidden', 'true');
      lane.append(input, arrow, strip(row[language], language === 'kn' ? 'Kannada' : 'English'));
      return lane;
    }));
    $('embedding-rows').replaceChildren(...row.en.map(token => {
      const entry = make('div', 'embedding-row');
      const cells = make('span', 'vector-cells');
      for (let i = 0; i < 5; i++) cells.append(make('i'));
      cells.setAttribute('aria-hidden', 'true');
      entry.append(make('span', '', `E[${token.id}]`), cells);
      return entry;
    }));
  };
  const renderSegmentation = () => {
    const pair = pairs[pairIndex];
    $('pair-select').value = String(pairIndex);
    $('study-status').textContent = `Pair ${pairIndex + 1} of ${pairs.length} · ${pair.group}`;
    const chosen = compareIndex >= 0 && compareIndex !== modelIndex ? [modelIndex, compareIndex] : [modelIndex];
    const blocks = chosen.map(index => {
      const model = models[index];
      const row = model.rows[pairIndex];
      const section = make('div', 'model-segmentation');
      section.append(make('h3', 'segmentation-model-heading', model.name));
      if (!row) { section.append(make('p', '', 'No recorded result for this pair.')); return section; }
      ['kn', 'en'].forEach(language => {
        const block = make('div', 'segmentation-row');
        const heading = make('div', 'language-heading');
        heading.append(make('span', '', language === 'kn' ? 'Kannada · ಕನ್ನಡ' : 'English'), make('span', 'token-count', `${row[language].length} tokens · ${wordCount(pair[language])} whitespace words`));
        const original = make('p', 'original-sentence', pair[language]);
        original.lang = language;
        block.append(heading, original, strip(row[language], language === 'kn' ? 'Kannada' : 'English'));
        section.append(block);
      });
      return section;
    });
    $('segmentation').replaceChildren(...blocks);
    const sources = chosen.map(index => {
      const model = models[index];
      const source = make('a', '', model.source || model.name);
      source.href = model.url;
      const line = make('span', 'source-entry');
      line.append(source, document.createTextNode(` · ${model.algorithm || 'See source for algorithm'} · ${number(model.vocab)} registered IDs · Normalisation ${model.normalizer || 'none'}.`));
      if (model.role === 'Encoder') line.append(make('strong', 'encoder-note', ' Encoder model, included for comparison.'));
      return line;
    });
    $('model-source').replaceChildren(...sources);
  };
  const renderComparison = () => {
    const indices = selectedIndices();
    const values = models.map(model => totals(model, indices));
    const max = Math.max(1, ...values.flatMap(value => [value.kn, value.en]));
    $('sample-scope').textContent = `${group === 'flores' ? `${number(study.flores.pairs)} FLORES-200 devtest pairs` : `${indices.length} original sentence pairs · ${group === 'all' ? 'all sample groups' : group}`} · ${number(values[0].knWords)} Kannada whitespace words · ${number(values[0].enWords)} English whitespace words`;
    $('comparison-chart').replaceChildren(...models.map((model, index) => {
      const row = make('div', 'bar-model');
      const tracks = make('div', 'bar-tracks');
      ['kn', 'en'].forEach(language => {
        const track = make('div', 'bar-track');
        const fill = make('div', `bar-fill ${language}`);
        fill.style.width = `${values[index][language] / max * 88}%`;
        fill.setAttribute('aria-hidden', 'true');
        const count = make('span', 'bar-number', number(values[index][language]));
        count.setAttribute('aria-label', `${language === 'kn' ? 'Kannada' : 'English'} ${number(values[index][language])} tokens`);
        track.append(fill, count);
        tracks.append(track);
      });
      row.append(make('span', 'bar-name', `${model.name}${model.role === 'Encoder' ? ' · encoder' : ''}`), tracks);
      return row;
    }));
    $('comparison-table').replaceChildren(...models.map((model, index) => {
      const value = values[index];
      const row = make('tr', index === modelIndex ? 'selected-model' : '');
      const name = make('th', '', model.name);
      name.scope = 'row';
      if (model.role === 'Encoder') name.append(make('span', 'table-encoder', 'Encoder'));
      row.append(name, ...[number(model.vocab), number(value.kn), number(value.en), precise(value.kn / value.knWords), precise(value.en / value.enWords), `${precise(value.kn / value.en)}×`, `${number(value.knChanged || 0)} / ${number(value.enChanged || 0)}`].map(text => make('td', '', text)));
      return row;
    }));
    const ranked = values.map((value, index) => ({...value, index})).filter(value => models[value.index].role !== 'Encoder').sort((a, b) => a.kn - b.kn);
    const best = ranked[0];
    const selected = values[modelIndex];
    const range = ranked[ranked.length - 1];
    const label = group === 'flores' ? 'FLORES-200' : group === 'all' ? 'the original sample' : `the ${group} group`;
    const summary = make('p', '', `On ${label}, ${models[best.index].name} uses the fewest Kannada tokens among the generative-model tokenisers at ${number(best.kn)}. Their Kannada totals range from ${number(best.kn)} to ${number(range.kn)}.`);
    const detail = make('p', '', `${models[modelIndex].name} uses ${precise(selected.kn / selected.en)} Kannada tokens for each English token in this paired sample. Its Kannada fertility is ${precise(selected.kn / selected.knWords)}, compared with ${precise(selected.en / selected.enWords)} in English.`);
    const sarvam = models.findIndex(model => model.name === 'Sarvam-1');
    const o200k = models.findIndex(model => model.name === 'o200k_base');
    const observations = [summary, detail];
    if (sarvam >= 0 && o200k >= 0 && (group === 'all' || group === 'flores')) {
      observations.push(make('p', '', `The trade-off is visible in absolute counts. Sarvam-1 uses ${number(values[o200k].kn - values[sarvam].kn)} fewer Kannada tokens than o200k_base, but ${number(values[sarvam].en - values[o200k].en)} more English tokens. Which fits better depends on your language mix, the model's task quality, and its pricing.`));
    }
    $('interpretation').replaceChildren(...observations);
    const changed = values.flatMap((value, index) => value.knChanged || value.enChanged ? [`${models[index].name} ${number(value.knChanged || 0)} Kannada / ${number(value.enChanged || 0)} English`] : []);
    $('roundtrip-note').replaceChildren();
    if (changed.length) {
      $('roundtrip-note').append(document.createTextNode('The changed-decode column counts strings whose decoded text differs from the input. No unknown-token substitutions were observed.'));
      const list = make('ul', 'roundtrip-list');
      models.forEach((model, index) => { if (values[index].knChanged || values[index].enChanged) list.append(make('li', '', `${model.name} · ${model.floresNote || 'See source for configured normalisation.'}`)); });
      $('roundtrip-note').append(list);
    } else $('roundtrip-note').textContent = 'All original sample strings decode exactly to their inputs. XLM-R is an encoder, included as a reference and excluded from the generative-model recommendation.';


  };
  $('model-select').addEventListener('change', event => {
    modelIndex = Number(event.target.value);
    renderSegmentation();
    renderComparison();
  });
  $('compare-select').addEventListener('change', event => { compareIndex = Number(event.target.value); renderSegmentation(); });
  $('pair-select').addEventListener('change', event => { pairIndex = Number(event.target.value); renderSegmentation(); });
  $('previous-pair').addEventListener('click', () => { pairIndex = (pairIndex - 1 + pairs.length) % pairs.length; renderSegmentation(); });
  $('next-pair').addEventListener('click', () => { pairIndex = (pairIndex + 1) % pairs.length; renderSegmentation(); });
  $('group-select').addEventListener('change', event => { group = event.target.value; renderComparison(); });
  const shortList = make('div', 'study-shortlist');
  shortList.append(make('h3', '', 'A shortlist to test on your own text'));
  const list = make('ul');
  const allTotals = model => model.rows.reduce((sum, row) => ({kn: sum.kn + row.kn.length, en: sum.en + row.en.length}), {kn: 0, en: 0});
  const sarvamModel = models.find(model => model.name === 'Sarvam-1');
  const gemmaModel = models.find(model => model.name === 'Gemma 3');
  const o200kModel = models.find(model => model.name === 'o200k_base');
  const ayaModel = models.find(model => model.name === 'Aya 23');
  if (sarvamModel?.flores && gemmaModel?.flores && o200kModel?.flores && ayaModel) {
    const sarvam = allTotals(sarvamModel), gemma = allTotals(gemmaModel), o200k = allTotals(o200kModel), aya = allTotals(ayaModel);
    list.append(make('li', '', `For Kannada-heavy input, check Sarvam-1 first for compactness. It uses ${number(sarvam.kn)} Kannada tokens here and ${number(sarvamModel.flores.kn)} on FLORES. Check its handling of leading spaces when exact text matters.`));
    list.append(make('li', '', `For bilingual work, compare Gemma 3/4 with o200k_base. On the originals, Gemma uses ${number(gemma.kn)} Kannada and ${number(gemma.en)} English tokens, versus ${number(o200k.kn)} and ${number(o200k.en)}. On FLORES, Gemma's Kannada count is ${number(gemmaModel.flores.kn)}, slightly below o200k_base's ${number(o200kModel.flores.kn)}. Their order changes with the text.`));
    list.append(make('li', '', `Vocabulary size alone is a poor shortcut. Aya 23 has ${number(ayaModel.vocab)} registered IDs but uses ${number(aya.kn)} Kannada tokens in the originals, versus ${number(o200k.kn)} for o200k_base. Evaluate answer quality and actual pricing separately before choosing a model.`));
    shortList.append(list);
    $('interpretation').after(shortList);
  }
  const cl100k = models.find(model => model.name === 'cl100k_base');
  const o200k = models.find(model => model.name === 'o200k_base');
  if (cl100k && o200k) $('opening-result').textContent = `This Kannada sentence takes ${o200k.rows[0].kn.length} tokens with o200k_base and ${cl100k.rows[0].kn.length} with cl100k_base. The English sentence takes ${o200k.rows[0].en.length} with either one.`;
  renderOpening();
  renderSegmentation();
  renderComparison();
})();
