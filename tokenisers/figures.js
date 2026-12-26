(() => {
  'use strict';

  const algorithms = document.getElementById('algorithms');
  const media = document.getElementById('media');
  const escape = value => String(value).replace(/[&<>"']/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
  const chip = (value, extra = '') => `<span class="tf-chip ${extra}">${escape(value)}</span>`;
  const chips = values => `<div class="tf-tokens">${values.map(value => chip(value)).join('')}</div>`;
  const source = (url, title) => `<a href="${url}">${title}</a>`;

  if (algorithms) {
    algorithms.innerHTML = `
      <article class="tf-lesson" aria-labelledby="tf-bpe-title">
        <p class="tf-kicker">Frequent neighbours</p>
        <h3 id="tf-bpe-title">Byte pair encoding learns a ranked merge list</h3>
        <p>Byte pair encoding, or BPE, counts adjacent pairs in a training corpus, a collection of text. It repeatedly merges the most frequent pair. The byte-level version begins with all 256 possible byte values. Encoding applies the learned ranks to new text.</p>
        <div class="tf-controls">
          <label>Example <select id="tf-bpe-language"><option value="en">English</option><option value="kn">Kannada</option></select></label>
          <label>Process <select id="tf-bpe-mode"><option value="learn">Learn merges</option><option value="encode">Encode new text</option></select></label>
        </div>
        <div class="tf-board" id="tf-bpe-board"></div>
        <div class="tf-controls"><button type="button" id="tf-bpe-next">Merge next pair</button><button type="button" class="tf-secondary" id="tf-bpe-reset">Reset BPE</button></div>
        <p class="tf-status" id="tf-bpe-status" role="status"></p>
        <p class="tf-note">The toy stops after four learned merges and keeps words separate. Ties follow first occurrence. Kannada <span lang="kn">ಕ</span> is U+0C95 and UTF-8 bytes <code>E0 B2 95</code>. These are hexadecimal numbers, which use digits 0 to 9 and letters A to F. A byte token can contain only part of a character. Decode the joined bytes.</p>
        <p class="tf-source">${source('https://aclanthology.org/P16-1162/', 'BPE paper')} · ${source('https://github.com/openai/gpt-2/blob/master/src/encoder.py', 'GPT-2 byte alphabet and ranked encoding')}</p>
      </article>

      <article class="tf-lesson" aria-labelledby="tf-wordpiece-title">
        <p class="tf-kicker">Longest match at each position</p>
        <h3 id="tf-wordpiece-title">WordPiece searches a fixed vocabulary</h3>
        <p>For each word, take the longest vocabulary piece that matches the remaining prefix. In BERT, <code>##</code> marks a continuation inside a word. The marker belongs to the vocabulary entry.</p>
        <div class="tf-board">
          <div class="tf-label">Toy vocabulary</div>
          ${chips(['play', 'p', '##lay', '##ing', '##er'])}
          <div class="tf-word-input"><span class="tf-label">Input word</span><span id="tf-wp-input">playing</span></div>
          <div id="tf-wp-work"></div>
        </div>
        <div class="tf-controls"><button type="button" id="tf-wp-next">Find first piece</button><button type="button" class="tf-secondary" id="tf-wp-reset">Reset WordPiece</button></div>
        <p class="tf-status" id="tf-wp-status" role="status"></p>
        <p class="tf-note">Vocabulary training happens beforehand. This picture shows encoding. BERT returns <code>[UNK]</code> for the whole word if any remainder cannot be matched.</p>
        <p class="tf-source">${source('https://github.com/google-research/bert/blob/master/tokenization.py', 'BERT WordPiece implementation')}</p>
      </article>

      <article class="tf-lesson" aria-labelledby="tf-unigram-title">
        <p class="tf-kicker">Compare complete paths</p>
        <h3 id="tf-unigram-title">Unigram scores alternative segmentations</h3>
        <p>Each piece has a learned probability. Multiply the probabilities along a complete path. The best path can use more tokens than another valid path.</p>
        <div class="tf-board">
          <div class="tf-label">Toy input after space marking</div>
          <div class="tf-input">▁playing</div>
          <p class="tf-note">Here <code>▁</code> marks a space, including an added initial space. Numbers are invented for this example.</p>
          <div class="tf-paths" id="tf-unigram-paths"></div>
          <div class="tf-prune-key" id="tf-unigram-vocab"></div>
        </div>
        <div class="tf-controls"><button type="button" id="tf-unigram-prune" aria-pressed="false">Prune a redundant piece</button></div>
        <p class="tf-status" id="tf-unigram-status" role="status">The two-piece path wins with probability 0.060.</p>
        <p class="tf-note">Training starts with many candidate pieces, fits probabilities, then removes pieces whose removal least hurts corpus likelihood. It repeats toward the vocabulary budget. The toy pruning keeps probabilities fixed to show the removed path.</p>
        <p>SentencePiece is a toolkit that supports Unigram and BPE. Its optional byte fallback splits unknown characters into UTF-8 byte tokens. Byte-level BPE starts with bytes for every input.</p>
        <p class="tf-source">${source('https://aclanthology.org/P18-1007/', 'Unigram paper')} · ${source('https://github.com/google/sentencepiece', 'SentencePiece toolkit')} · ${source('https://github.com/google/sentencepiece/blob/master/doc/special_symbols.md', 'Byte fallback')}</p>
      </article>

      <article class="tf-lesson" aria-labelledby="tf-super-title">
        <p class="tf-kicker">Let a later merge cross a space</p>
        <h3 id="tf-super-title">SuperBPE changes the training boundary</h3>
        <p>Pre-tokenisation divides text into chunks before subword encoding. Stage one learns subwords within word chunks. Stage two removes the whitespace restriction and keeps learning BPE merges. Frequent phrases can become single tokens.</p>
        <div class="tf-controls"><label>Phrase <select id="tf-super-language"><option value="en">by the way</option><option value="kn">ಊಟ ಆಯಿತಾ</option></select></label></div>
        <div class="tf-board" id="tf-super-board"></div>
        <div class="tf-controls"><button type="button" id="tf-super-next">Allow a cross-space merge</button><button type="button" class="tf-secondary" id="tf-super-reset">Reset SuperBPE</button></div>
        <p class="tf-status" id="tf-super-status" role="status"></p>
        <p class="tf-note">These are toy vocabulary outcomes. The Kannada phrase asks whether you have eaten. Real merges depend on the corpus and the stage transition. <code>▁</code> makes spaces visible here.</p>
        <p class="tf-source">${source('https://arxiv.org/abs/2503.13423', 'SuperBPE paper and two-stage curriculum')}</p>
      </article>`;

    const enc = new TextEncoder();
    const dec = new TextDecoder('utf-8', {fatal: true});
    const bytes = text => Array.from(enc.encode(text), byte => byte.toString(16).padStart(2, '0').toUpperCase());
    const readable = token => {
      try {
        const text = dec.decode(Uint8Array.from(token.split(' '), hex => parseInt(hex, 16)));
        return text.startsWith('ಾ') ? `◌${text}` : text;
      } catch {
        return token;
      }
    };
    const merge = (tokens, a, b) => {
      const result = [];
      for (let index = 0; index < tokens.length; index++) {
        if (tokens[index] === a && tokens[index + 1] === b) {
          result.push(`${a} ${b}`);
          index++;
        } else result.push(tokens[index]);
      }
      return result;
    };
    const pairs = corpus => {
      const counts = new Map();
      corpus.forEach(tokens => tokens.slice(0, -1).forEach((a, index) => {
        const key = `${a}|${tokens[index + 1]}`;
        counts.set(key, (counts.get(key) || 0) + 1);
      }));
      return [...counts].map(([pair, count]) => ({pair: pair.split('|'), count})).sort((a, b) => b.count - a.count);
    };
    const bpeData = {
      en: {corpus: ['low', 'low', 'lower'], input: 'lowest'},
      kn: {corpus: ['ಕ', 'ಕ', 'ಕಾ'], input: 'ಕಾಕ'}
    };
    const trained = language => {
      let corpus = bpeData[language].corpus.map(bytes);
      const rules = [];
      const states = [corpus];
      for (let round = 0; round < 4; round++) {
        const best = pairs(corpus)[0];
        rules.push(best);
        corpus = corpus.map(tokens => merge(tokens, ...best.pair));
        states.push(corpus);
      }
      return {rules, states};
    };
    let bpeStep = 0;
    const bpeLanguage = document.getElementById('tf-bpe-language');
    const bpeMode = document.getElementById('tf-bpe-mode');
    const tokenRow = tokens => `<div class="tf-tokens">${tokens.map(token => `<span class="tf-chip" title="UTF-8 ${token}">${escape(readable(token))}</span>`).join('')}</div>`;
    function renderBpe() {
      const language = bpeLanguage.value;
      const learn = bpeMode.value === 'learn';
      const model = trained(language);
      const data = bpeData[language];
      let current = bytes(data.input);
      const encodeStates = [current];
      const applicable = [];
      model.rules.forEach(rule => {
        const next = merge(current, ...rule.pair);
        if (next.length !== current.length) {
          applicable.push(rule);
          current = next;
          encodeStates.push(current);
        }
      });
      const maximum = learn ? 4 : applicable.length;
      bpeStep = Math.min(bpeStep, maximum);
      const corpus = learn ? model.states[bpeStep] : [encodeStates[bpeStep]];
      const counts = pairs(corpus);
      const rules = learn ? model.rules.slice(0, bpeStep) : model.rules;
      document.getElementById('tf-bpe-board').innerHTML = `
        <div class="tf-label">${learn ? 'Training corpus with repetitions' : 'New input and frozen rules'}</div>
        <div class="tf-corpus">${corpus.map((tokens, index) => `<div class="tf-corpus-row"><span class="tf-original" ${language === 'kn' ? 'lang="kn"' : ''}>${escape(learn ? data.corpus[index] : data.input)}</span><span aria-hidden="true">→</span>${tokenRow(tokens)}</div>`).join('')}</div>
        <div class="tf-bpe-details">
          <div><div class="tf-label">${learn ? 'Current pair counts' : 'Next encoding merge'}</div>
          ${learn ? `<div class="tf-pair-list">${counts.slice(0, 4).map((entry, index) => `<div class="tf-pair ${index === 0 && bpeStep < maximum ? 'tf-selected' : ''}"><span>${escape(readable(entry.pair[0]))} + ${escape(readable(entry.pair[1]))}</span><b>${entry.count}</b></div>`).join('') || '<p class="tf-note">No pairs remain.</p>'}</div>` : `<div class="tf-note">${bpeStep < maximum ? `${escape(readable(applicable[bpeStep].pair[0]))} + ${escape(readable(applicable[bpeStep].pair[1]))}` : 'No learned pair remains in this input.'}</div>`}</div>
          <div><div class="tf-label">Learned merge ranks</div><ol class="tf-ranks">${rules.map(rule => `<li>${escape(readable(rule.pair[0]))} + ${escape(readable(rule.pair[1]))} <span aria-hidden="true">→</span> ${escape(readable(rule.pair.join(' ')))}</li>`).join('') || '<li class="tf-muted">No merges yet</li>'}</ol></div>
        </div>`;
      const next = document.getElementById('tf-bpe-next');
      next.disabled = bpeStep >= maximum;
      next.textContent = learn ? 'Merge next pair' : 'Apply next ranked merge';
      document.getElementById('tf-bpe-status').textContent = learn ? `Learned ${bpeStep} of 4 toy merges. ${bpeStep < 4 ? 'The highlighted pair has the highest count.' : 'The merge list is now frozen.'}` : `Applied ${bpeStep} of ${maximum} available merges. ${bpeStep === maximum ? 'Encoding is complete.' : 'Choose the available pair with the earliest learned rank.'}`;
    }
    document.getElementById('tf-bpe-next').addEventListener('click', () => { bpeStep++; renderBpe(); });
    const resetBpe = () => { bpeStep = 0; renderBpe(); };
    document.getElementById('tf-bpe-reset').addEventListener('click', resetBpe);
    bpeLanguage.addEventListener('change', resetBpe);
    bpeMode.addEventListener('change', resetBpe);
    renderBpe();

    let wpStep = 1;
    function renderWordpiece() {
      const work = document.getElementById('tf-wp-work');
      const next = document.getElementById('tf-wp-next');
      document.getElementById('tf-wp-input').innerHTML = wpStep > 0 ? '<span class="tf-consumed">play</span>ing' : 'playing';
      const candidates = wpStep === 0 ? [] : wpStep === 1 ? ['playing ×', 'playin ×', 'playi ×', 'play ✓'] : ['##ing ✓'];
      work.innerHTML = `${wpStep ? `<div class="tf-label">${wpStep === 1 ? 'Try prefixes, longest first' : 'Continue from the next character'}</div>${chips(candidates)}` : ''}<div class="tf-output"><span class="tf-label">Output</span>${wpStep ? chips(wpStep === 1 ? ['play'] : ['play', '##ing']) : '<span class="tf-note">Empty</span>'}</div>`;
      next.textContent = wpStep === 0 ? 'Find first piece' : wpStep === 1 ? 'Match the remainder' : 'Word complete';
      next.disabled = wpStep === 2;
      document.getElementById('tf-wp-status').textContent = ['Search the vocabulary at the start of playing.', 'play is the longest matching prefix. The remainder is ing.', '##ing matches the entire remainder. Output is play + ##ing.'][wpStep];
    }
    document.getElementById('tf-wp-next').addEventListener('click', () => { wpStep++; renderWordpiece(); });
    document.getElementById('tf-wp-reset').addEventListener('click', () => { wpStep = 0; renderWordpiece(); });
    renderWordpiece();

    let pruned = false;
    function renderUnigram() {
      const paths = [
        {pieces: ['▁playing'], math: '0.040', score: '0.040', lengths: [8]},
        {pieces: ['▁play', 'ing'], math: '0.30 × 0.20', score: '0.060', lengths: [5, 3], best: true},
        {pieces: ['▁', 'playing'], math: '0.10 × 0.15', score: '0.015', lengths: [1, 7]}
      ];
      document.getElementById('tf-unigram-paths').innerHTML = paths.map((path, index) => `<div class="tf-path ${path.best ? 'tf-best' : ''} ${pruned && index === 0 ? 'tf-pruned' : ''}"><div class="tf-path-track">${path.pieces.map((piece, number) => `<span style="flex:${path.lengths[number]}">${escape(piece)}</span>`).join('')}</div><div class="tf-path-score"><span>${path.math}</span><b>${path.score}</b><span class="tf-verdict">${pruned && index === 0 ? 'Removed' : path.best ? 'Best path' : 'Alternative'}</span></div></div>`).join('');
      document.getElementById('tf-unigram-vocab').innerHTML = `<span class="tf-label">Candidate piece</span><span class="${pruned ? 'tf-struck' : ''}">▁playing</span><span>${pruned ? 'removed from this toy vocabulary' : 'available at probability 0.040'}</span>`;
      const button = document.getElementById('tf-unigram-prune');
      button.setAttribute('aria-pressed', String(pruned));
      button.textContent = pruned ? 'Restore the piece' : 'Prune a redundant piece';
      document.getElementById('tf-unigram-status').textContent = pruned ? 'The one-piece path is gone. The winning path remains ▁play + ing.' : 'The two-piece path wins with probability 0.060.';
    }
    document.getElementById('tf-unigram-prune').addEventListener('click', () => { pruned = !pruned; renderUnigram(); });
    renderUnigram();

    let superStep = 0;
    function renderSuper() {
      const kannada = document.getElementById('tf-super-language').value === 'kn';
      const words = kannada ? ['▁ಊಟ', '▁ಆಯಿತಾ'] : ['▁by', '▁the', '▁way'];
      const maximum = words.length - 1;
      superStep = Math.min(superStep, maximum);
      const current = superStep ? [words.slice(0, superStep + 1).join(''), ...words.slice(superStep + 1)] : words;
      document.getElementById('tf-super-board').innerHTML = `<div class="tf-stage"><span class="tf-stage-number">1</span><div><div class="tf-label">Within-word learning</div><div class="tf-boundaries">${words.map(word => `<span class="tf-word-boundary">${chip(word)}</span>`).join('')}</div><p class="tf-note">Word boundaries block merges.</p></div></div><div class="tf-stage"><span class="tf-stage-number ${superStep ? 'tf-active-number' : ''}">2</span><div><div class="tf-label">Across-space learning</div>${chips(current)}<p class="tf-note">${superStep ? 'The merged piece includes the visible space marker.' : 'Remove the boundary restriction, then count pairs again.'}</p></div></div>`;
      const next = document.getElementById('tf-super-next');
      next.disabled = superStep === maximum;
      next.textContent = superStep === maximum ? 'Phrase merged' : 'Allow a cross-space merge';
      document.getElementById('tf-super-status').textContent = `${current.length} toy ${current.length === 1 ? 'token' : 'tokens'} now. ${superStep === maximum ? 'The whole phrase occupies one vocabulary entry.' : 'Stage two can merge neighbouring pieces across a space.'}`;
    }
    document.getElementById('tf-super-next').addEventListener('click', () => { superStep++; renderSuper(); });
    document.getElementById('tf-super-reset').addEventListener('click', () => { superStep = 0; renderSuper(); });
    document.getElementById('tf-super-language').addEventListener('change', () => { superStep = 0; renderSuper(); });
    renderSuper();
  }

  if (media) {
    const scene = (x = 95) => `<rect width="320" height="200" fill="#edf4fb"/><circle cx="263" cy="37" r="19" fill="#efaa38"/><path d="M0 128 L55 81 L113 132 L183 74 L265 128 L320 98 V200 H0Z" fill="#c7d9d4"/><path d="M0 155 Q150 139 320 159 V200 H0Z" fill="#006d64"/><path d="M0 174 Q140 160 320 178" fill="none" stroke="#a8c8bd" stroke-width="2"/><g transform="translate(${x} 108)"><path d="M-27 12 H29 L16 26 H-15Z" fill="#efaa38" stroke="#162740" stroke-width="2"/><path d="M0 -35 V12 M0 -32 L22 4 H0Z" fill="#fff" stroke="#162740" stroke-width="2"/></g>`;
    const svgScene = (name, x, overlay = '') => `<svg viewBox="0 0 320 200" role="img" aria-label="${name}" class="tf-scene">${scene(x)}${overlay}</svg>`;
    const grid = '<path d="M80 0V200 M160 0V200 M240 0V200 M0 50H320 M0 100H320 M0 150H320" stroke="#fff" stroke-width="2"/>';
    media.innerHTML = `
      <article class="tf-lesson" aria-labelledby="tf-image-title">
        <p class="tf-kicker">Space</p>
        <h3 id="tf-image-title">An image becomes a sequence of patch vectors</h3>
        <p>A vision transformer cuts an image into patches. A learned projection turns each patch's pixel values into a list of numerical features, a continuous vector. Position information tells the model where each patch came from.</p>
        <div class="tf-board tf-image-board">
          <div class="tf-patch-scene"><div class="tf-label">Original drawn scene with a 4 × 4 grid</div><div class="tf-patch-wrap">${svgScene('A sailboat on water beneath hills and the sun, split into sixteen patches', 95, grid)}<div class="tf-patch-buttons">${Array.from({length: 16}, (_, index) => `<button type="button" aria-label="Inspect patch ${index + 1}, row ${Math.floor(index / 4) + 1}, column ${index % 4 + 1}" aria-pressed="${index === 9}" data-tf-patch="${index}"><span>${index + 1}</span></button>`).join('')}</div></div></div>
          <div class="tf-patch-result" id="tf-patch-result" aria-live="polite"></div>
        </div>
        <p class="tf-note">The grid and numbers are illustrative. A patch number labels its place in this picture. The model receives decimal-valued features for each patch.</p>
        <p class="tf-source">${source('https://arxiv.org/abs/2010.11929', 'Vision Transformer paper')}</p>
      </article>

      <article class="tf-lesson" aria-labelledby="tf-video-title">
        <p class="tf-kicker">Space and time</p>
        <h3 id="tf-video-title">Video adds a time axis</h3>
        <p>Sampled frames can each supply image patches. A tubelet groups the same spatial region over consecutive frames, then projects that block into one vector.</p>
        <div class="tf-board">
          <div class="tf-label">Three consecutive frames of the same scene</div>
          <div class="tf-frames">${[65, 95, 125].map((x, index) => `<div>${svgScene(`Frame ${index + 1}. The boat has moved to the right`, x, '<rect x="80" y="80" width="80" height="80" fill="#3949ab" fill-opacity=".16" stroke="#3949ab" stroke-width="3"/>')}<span class="tf-frame-label">Frame ${index + 1}</span></div>`).join('')}</div>
          <div class="tf-tubelet-row"><svg viewBox="0 0 270 128" role="img" aria-label="The selected eighty by eighty region extends through three frames to form a tubelet"><path d="M49 31L113 7H213V87L149 115H49Z" fill="#e3e8fa" stroke="#3949ab" stroke-width="2"/><path d="M49 31H149V115 M149 31L213 7 M149 71L213 45 M81 19H181V101 M113 7V87H213" fill="none" stroke="#3949ab" stroke-width="1.5"/><text x="57" y="79" fill="#162740" font-size="13">80 × 80</text><text x="168" y="118" fill="#162740" font-size="12">3 frames</text></svg><div><div class="tf-label">One space-time tubelet</div>${chips(['0.12', '−0.31', '0.08', '…'])}<p class="tf-note">Projection produces a continuous vector. Values are illustrative.</p></div></div>
          <div class="tf-sampling"><div class="tf-label">Try sparse sampling</div><div class="tf-timeline" id="tf-video-timeline"></div><div class="tf-controls"><button type="button" id="tf-video-sampling" aria-pressed="false">Keep only the endpoints</button></div><p id="tf-video-status" role="status">All five sampled instants show the boat crossing the middle of the scene.</p></div>
        </div>
        <p class="tf-note">With 16 patches per frame, five frames give 80 patch positions and two give 32, before any pooling. Sparse sampling can miss a brief event between frames. A tubelet's time span also affects which motion it can represent.</p>
        <p class="tf-source">${source('https://arxiv.org/abs/2103.15691', 'ViViT frame sampling and tubelet embeddings')}</p>
        <p>For generation, the ${source('https://openai.com/index/video-generation-models-as-world-simulators/', 'original Sora report')} describes compressing video in space and time, then dividing the compressed representation into patches. A diffusion model removes noise from those patches, and a decoder turns the generated representation into pixels.</p>
      </article>

      <article class="tf-lesson" aria-labelledby="tf-audio-title">
        <p class="tf-kicker">Time and quantisation</p>
        <h3 id="tf-audio-title">Audio can become frames, then discrete codes</h3>
        <p>An audio encoder maps waveform samples into a slower sequence of continuous vectors. A codebook is a learned table of example vectors. Quantisation replaces a frame vector with an approximate match from that table and records its integer ID.</p>
        <div class="tf-board">
          <div class="tf-label">Illustrative waveform split into four time windows</div>
          <svg class="tf-wave" viewBox="0 0 640 115" role="img" aria-label="An illustrative waveform with four consecutive highlighted time windows"><rect x="0" width="160" height="95" fill="#e3e8fa"/><rect x="160" width="160" height="95" fill="#e2efec"/><rect x="320" width="160" height="95" fill="#e3e8fa"/><rect x="480" width="160" height="95" fill="#e2efec"/><path d="${Array.from({length: 321}, (_, index) => `${index ? 'L' : 'M'}${index * 2} ${47 + Math.sin(index * .55) * Math.sin(index * .073) * 31 + Math.sin(index * 1.8) * 5}`).join(' ')}" fill="none" stroke="#162740" stroke-width="1.5"/>${Array.from({length: 4}, (_, index) => `<text x="${index * 160 + 67}" y="111" fill="#162740" font-size="12">t${index + 1}</text>`).join('')}</svg>
          <div class="tf-audio-flow"><span class="tf-flow-label">Encoder</span><span aria-hidden="true">↓</span><span class="tf-flow-label">Continuous frame vectors</span></div>
          <div class="tf-audio-vectors">${['0.21, −0.4, …', '0.65, 0.11, …', '−0.3, 0.82, …', '0.09, −0.6, …'].map(values => `<div>${escape(values)}</div>`).join('')}</div>
          <div class="tf-controls"><button type="button" id="tf-audio-quantise" aria-pressed="false">Show codebook IDs</button></div>
          <div id="tf-audio-codes" hidden><div class="tf-label">Two toy residual codebooks, four frames</div><div class="tf-codebook-table"><div class="tf-codebook-row"><span>Book A</span>${[12, 8, 31, 6].map(id => `<b>${id}</b>`).join('')}</div><div class="tf-codebook-row"><span>Book B</span>${[4, 19, 2, 7].map(id => `<b>${id}</b>`).join('')}</div></div><p class="tf-note">Book A approximates each frame vector. Book B quantises the remaining error. Their entries add together for the decoder.</p></div>
          <p class="tf-status" id="tf-audio-status" role="status">These decimal-valued vectors are continuous representations.</p>
        </div>
        <p class="tf-note">The integers are discrete codebook IDs that identify learned audio vectors. This is a schematic codec pipeline. Audio models can also consume continuous features without quantisation.</p>
        <p class="tf-source">${source('https://arxiv.org/abs/2210.13438', 'EnCodec paper')} · ${source('https://github.com/facebookresearch/audiocraft/blob/main/docs/ENCODEC.md', 'Residual vector quantisation in AudioCraft')}</p>
      </article>`;

    function inspectPatch(index) {
      const x = index % 4 * 80;
      const y = Math.floor(index / 4) * 50;
      media.querySelectorAll('[data-tf-patch]').forEach(button => button.setAttribute('aria-pressed', String(Number(button.dataset.tfPatch) === index)));
      document.getElementById('tf-patch-result').innerHTML = `<div class="tf-label">Patch ${index + 1} at row ${Math.floor(index / 4) + 1}, column ${index % 4 + 1}</div><svg viewBox="${x} ${y} 80 50" role="img" aria-label="Enlarged selected patch from the original scene" class="tf-patch-crop">${scene(95)}</svg><div class="tf-transform">Flatten pixels <span aria-hidden="true">→</span> learned projection</div><div class="tf-vector-strip">${[0.18 + index * .01, -.26, .51 - index * .02].map(value => `<span>${value.toFixed(2).replace('-', '−')}</span>`).join('')}<span>…</span></div><p class="tf-note">Illustrative continuous values, plus position information.</p>`;
    }
    media.querySelectorAll('[data-tf-patch]').forEach(button => button.addEventListener('click', () => inspectPatch(Number(button.dataset.tfPatch))));
    inspectPatch(9);

    let sparse = false;
    function renderSampling() {
      document.getElementById('tf-video-timeline').innerHTML = [35, 95, 155, 215, 275].map((x, index) => `<div class="${sparse && index > 0 && index < 4 ? 'tf-skipped' : ''}">${svgScene(`Sample ${index + 1}${sparse && index > 0 && index < 4 ? ', omitted' : ', kept'}`, x)}<span>${index * 250} ms</span>${sparse && index > 0 && index < 4 ? '<b>Skipped</b>' : '<b>Kept</b>'}</div>`).join('');
      const button = document.getElementById('tf-video-sampling');
      button.textContent = sparse ? 'Restore all five samples' : 'Keep only the endpoints';
      button.setAttribute('aria-pressed', String(sparse));
      document.getElementById('tf-video-status').textContent = sparse ? 'Two samples remain. The middle of the crossing is unseen. A brief event there would be missed.' : 'All five sampled instants show the boat crossing the middle of the scene.';
    }
    document.getElementById('tf-video-sampling').addEventListener('click', () => { sparse = !sparse; renderSampling(); });
    renderSampling();

    document.getElementById('tf-audio-quantise').addEventListener('click', event => {
      const button = event.currentTarget;
      const shown = button.getAttribute('aria-pressed') !== 'true';
      button.setAttribute('aria-pressed', String(shown));
      button.textContent = shown ? 'Hide codebook IDs' : 'Show codebook IDs';
      document.getElementById('tf-audio-codes').hidden = !shown;
      document.getElementById('tf-audio-status').textContent = shown ? 'Quantisation produces eight discrete IDs here, two for each of four frames.' : 'These decimal-valued vectors are continuous representations.';
    });
  }
})();
