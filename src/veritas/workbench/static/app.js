'use strict';

const $ = id => document.getElementById(id);
const flagship = 'c4_veritas_v2_flagship';
const names = {
  [flagship]: 'Glass House v2 (prior benchmark)',
  c4_veritas_v2_stage1_examiner: 'Stage 1 examiner',
  b0_transcript_astra_v2_120: 'Transcript · Astra v2',
  b1_classical_av_v2_120: 'Classical FACS + prosody v2',
  b0_transcript_astra: 'Transcript · Astra',
  b1_classical_av: 'Classical FACS + prosody',
  c1_agentic_astra: 'Agentic Astra',
  c2_red_blue_astra: 'Red / blue Astra',
  c3_telemetry_guided_astra: 'Telemetry-guided Astra',
  c3_hybrid_fusion: 'Hybrid fusion',
  ELIGIBLE_WITH_BASELINE: 'Baseline paired',
  ELIGIBLE_COMPARATIVE_GROUP: 'Comparative',
  ELIGIBLE_SUSTAINED_SELF_BASELINE: 'Self-baseline',
  AUTO_ABSTAIN_INSUFFICIENT_CONTEXT: 'Auto-abstain <15s',
  tier_a_public: 'A · Public',
  tier_b_post_cutoff: 'B · Post-cutoff',
  tier_c_hard_negative: 'C · Hard negative',
  box_of_lies: 'Box of Lies',
  post_cutoff_2026_bluff: 'Post-May 2026 Tier B',
  real_life_trial: 'Real-life trial',
  high_stakes_traitors_roundtable: 'The Traitors roundtables',
  self_confessed_interview: 'Self-confessed interviews',
  two_truths_and_a_lie: 'Two Truths & a Lie',
  parlor_game_bluff: 'Parlor bluffing',
  c4_veritas_v2_post_cutoff_150: 'Glass House v2 · Post-May 2026',
  b0_transcript_post_cutoff_150: 'Transcript · Post-May 2026',
  b1_classical_post_cutoff_150: 'Classical FACS · Post-May 2026',
  b0_wave3_transcript: 'B0 · Transcript-Only',
  c5_wave3_direct_av: 'v3 · Direct Multimodal AV',
  c6_wave3_tba_only: 'v4 · 5-Second TBA Only',
  c7_wave3_glasshouse_v5_sue: 'v5 · Glass House Full SUE + 5s TBA + Receipts'
};
const title = value => String(value ?? '').toLowerCase().replaceAll('_', ' ').replace(/^./, c => c.toUpperCase());
const nameOf = key => Object.hasOwn(names, key) ? names[key] : title(key);
const escapeHTML = value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;');
const label = key => escapeHTML(nameOf(key));
const encode = encodeURIComponent;
const finite = Number.isFinite;
const number = (n, digits = 3) => finite(n) ? n.toFixed(digits) : '—';
const percent = n => finite(n) ? number(n * 100, 1) + '%' : '—';
const signed = (n, digits = 3) => (n > 0 ? '+' : '') + number(n, digits);
const seconds = n => finite(n) ? number(n, 1) + 's' : '—';
const mono = text => `<span class="num">${escapeHTML(text)}</span>`;
const clamp = n => Math.max(0, Math.min(1, n));
const decisionColor = decision => ({DECEPTIVE: 'red', TRUTHFUL: 'green', ABSTAIN: 'amber'})[decision] || '';
const decision = p => p?.decision
  ? `<span class="${decisionColor(p.decision)}">${label(p.decision)}</span> · ${mono(percent(p.calibrated_prob))}`
  : 'No score';

async function api(path, options) {
  const response = await fetch('/api/' + path, options);
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    const detail = Array.isArray(data?.detail) ? data.detail.map(d => d.msg).join(' ') : data?.detail;
    const error = new Error(detail || `The server returned ${response.status}. Try again.`);
    error.status = response.status;
    throw error;
  }
  return data;
}

function retry(id, error, action, text) {
  $(id).innerHTML = `<p role="alert">${escapeHTML(error.message)}</p><button class="secondary">${text}</button>`;
  $(id).querySelector('button').onclick = action;
}

function view(id) {
  if (id !== 'inspector') $('player')?.pause();
  document.querySelectorAll('nav button').forEach(button => {
    const current = button.dataset.view === id;
    $(button.dataset.view).hidden = !current;
    if (current) {
      button.setAttribute('aria-current', 'page');
      button.focus({preventScroll: true});
    } else button.removeAttribute('aria-current');
  });
  window.scrollTo(0, 0);
  if (id === 'benchmark') {
    $('status').textContent = 'Open Benchmark · VFL-1.0';
    loadBenchmark();
  } else if (id === 'inspector' && clips.length) {
    $('status').textContent = clips.length + ' public showcase clips';
  }
  if (id === 'analyze') loadJobs();
}
document.addEventListener('click', event => {
  const trigger = event.target.closest('[data-view]');
  if (trigger) view(trigger.dataset.view);
});
$('open-nav')?.addEventListener('click', () => $('mobile-nav')?.showModal());
$('close-nav')?.addEventListener('click', () => $('mobile-nav')?.close());
$('mobile-nav')?.addEventListener('click', event => {
  if (event.target === $('mobile-nav')) $('mobile-nav').close();
});

let clips = [];
const uploadNames = new Map();
let selected = '';
let listVersion = 0;
let detailVersion = 0;
const mobile = matchMedia('(max-width: 960px)');
function browse(open) {
  $('browse').setAttribute('aria-expanded', String(open));
  $('rail').classList.toggle('open', open);
  if (open) highlight();
}
$('browse').onclick = () => browse(!$('rail').classList.contains('open'));

function options(id, values, all) {
  const select = $(id);
  const current = select.value;
  select.replaceChildren();
  if (all) select.add(new Option(all, ''));
  for (const value of values) select.add(new Option(nameOf(value), value));
  if (values.includes(current)) select.value = current;
}

async function init() {
  try {
    const status = await api('status');
    const choices = status.contenders_available || [];
    options('contender', choices);
    $('contender').value = choices.includes(flagship) ? flagship : status.default_contender || choices[0] || '';
    if (status.lawful_use_notice) $('notice').textContent = status.lawful_use_notice;
    const live = status.codex_cli_available ?? Boolean(status.live_engine || status.day0_probe?.status?.startsWith('passed_live'));
    $('status').textContent = live ? 'Local Live Engine · Open Benchmark' : 'Open Benchmark · VFL-1.0';
    await loadClips();
  } catch (error) {
    $('status').textContent = 'Status unavailable';
    retry('reading', error, init, 'Reload workspace');
  }
}

async function loadClips(preferred = selected, refresh = false) {
  const version = ++listVersion;
  if (!refresh) {
    ++detailVersion;
    resetReading('Loading the inspector…');
  }
  $('clips').textContent = 'Loading clips…';
  $('count').textContent = '';
  try {
    const data = await api('clips?contender_id=' + encode($('contender').value));
    if (version !== listVersion) return;
    clips = data;
    if (!$('inspector').hidden) $('status').textContent = clips.length + ' public showcase clips';
    for (const id of ['dataset', 'tier']) {
      options(id, [...new Set(clips.map(c => c[id]).filter(Boolean))].sort(), 'All ' + id + 's');
    }
    filterClips(refresh ? selected : preferred);
  } catch (error) {
    if (version !== listVersion) return;
    clips = [];
    $('clips').textContent = '';
    retry('reading', error, () => loadClips(preferred), 'Reload clips');
  }
}

function row(c) {
  const p = c.prediction_summary;
  const info = c.filename || c.original_filename || uploadNames.get(c.clip_id) || c.clip_id;
  return `<button class="clip" data-clip="${escapeHTML(c.clip_id)}" title="${escapeHTML(info)}">
    <span class="clip-id">${escapeHTML(info)}</span><span>${decision(p)}</span>
    <span>${mono(seconds(c.duration_seconds))}</span><span>${label(p?.intake_status)}</span>
  </button>`;
}

function filterClips(preferred) {
  const query = $('search').value.trim().toLowerCase();
  const visible = clips.filter(c => (!$('dataset').value || c.dataset === $('dataset').value)
    && (!$('tier').value || c.tier === $('tier').value)
    && [c.clip_id, c.speaker_id, c.filename, c.original_filename, uploadNames.get(c.clip_id), c.domain, c.dataset]
      .some(value => String(value ?? '').toLowerCase().includes(query)));
  $('clear').hidden = !query && !$('dataset').value && !$('tier').value;
  $('count').textContent = `Showing ${visible.length} of ${clips.length} clips`;
  const uploads = visible.filter(c => c.is_user_upload);
  const corpus = visible.filter(c => !c.is_user_upload);
  $('clips').innerHTML = (uploads.length ? '<h2>User uploads</h2>' + uploads.map(row).join('') : '')
    + (uploads.length && corpus.length ? '<h2>Benchmark clips</h2>' : '') + corpus.map(row).join('');
  const next = visible.find(c => c.clip_id === preferred) || uploads.find(c => c.prediction_summary)
    || visible.find(c => c.prediction_summary) || visible[0];
  if (!next) {
    ++detailVersion;
    selected = '';
    resetReading(clips.length ? 'No clips match these filters.' : 'No clips are available.');
    $('clips').textContent = $('reading').textContent;
  } else if (selected !== next.clip_id || !$('player')) {
    inspect(next.clip_id);
  } else highlight();
}

function highlight() {
  for (const button of $('clips').querySelectorAll('button')) {
    const current = button.dataset.clip === selected;
    button.setAttribute('aria-current', String(current));
    if (current && (button.offsetTop < $('clips').scrollTop ||
      button.offsetTop + button.offsetHeight > $('clips').scrollTop + $('clips').clientHeight)) {
      $('clips').scrollTop = button.offsetTop;
    }
  }
}

function clearFilters() {
  for (const id of ['dataset', 'tier', 'search']) $(id).value = '';
}
$('clear').onclick = () => {
  clearFilters();
  filterClips(selected);
  $('search').focus();
};
for (const id of ['dataset', 'tier', 'search']) $(id).oninput = () => filterClips(selected);
$('contender').onchange = () => loadClips();
$('clips').onclick = event => {
  const button = event.target.closest('[data-clip]');
  if (button) {
    browse(false);
    inspect(button.dataset.clip, mobile.matches);
    window.scrollTo(0, 0);
  }
};

async function jumpToClip(id, contender) {
  clearFilters();
  browse(false);
  if (contender && [...$('contender').options].some(o => o.value === contender)) $('contender').value = contender;
  view('inspector');
  await loadClips(id);
  if (selected !== id) await inspect(id, true);
  else $('reading').focus();
}

const figures = new ResizeObserver(entries => {
  requestAnimationFrame(() => {
    for (const {target, contentRect} of entries) {
      if (target.isConnected && contentRect.width && target.draw && target.widthDrawn !== contentRect.width) {
        target.widthDrawn = contentRect.width;
        target.draw(contentRect.width);
      }
    }
  });
});
function watch(id, draw) {
  const target = $(id);
  if (!target) return;
  target.draw = draw;
  figures.observe(target);
}

function resetReading(message) {
  for (const id of ['ruler', 'track']) {
    if ($(id)) figures.unobserve($(id));
  }
  $('reading').textContent = message;
}

async function inspect(id, focus = false) {
  const version = ++detailVersion;
  selected = id;
  highlight();
  resetReading('Loading clip…');
  if (focus) $('reading').focus();
  const contender = $('contender').value;
  try {
    const data = await api(`clips/${encode(id)}?contender_id=${encode(contender)}`);
    if (version !== detailVersion) return;
    renderClip(data, contender);
  } catch (error) {
    if (version === detailVersion) retry('reading', error, () => inspect(id, true), 'Reload clip');
  }
}

function calibration(p) {
  if (!finite(p?.calibrated_prob)) return '<p>No calibrated signal is available.</p>';
  const band = finite(p.ci_low) && finite(p.ci_high)
    ? `80% conformal band ${mono(percent(p.ci_low))} to ${mono(percent(p.ci_high))}` : 'No conformal band reported';
  return `<figure data-picture>
    <figcaption>
      <h2>${mono(percent(p.calibrated_prob))} deception signal — <span class="${decisionColor(p.decision)}">${label(p.decision) || 'No decision'}</span></h2>
      <p>${band} · raw ${mono(percent(p.raw_score))}</p>
    </figcaption>
    <div id="ruler"></div>
  </figure>`;
}

function drawRuler(p, width) {
  const host = $('ruler');
  if (!host) return;
  const x = value => 19 + (width - 38) * clamp(value);
  const point = x(p.calibrated_prob);
  const ticks = Array.from({length: 21}, (_, i) => {
    const pos = x(i / 20);
    return `<path d="M${pos} 48v${i % 5 ? 6 : 12}" stroke="currentColor"/>
      ${i % 5 ? '' : `<text class="num" x="${pos}" y="77">${i * 5}%</text>`}`;
  });
  host.innerHTML = `<svg width="100%" height="106" role="img" aria-label="Calibration ruler. The abstain range is 42% to 58%.">
    <rect x="${x(.42)}" width="${x(.58) - x(.42)}" y="29" height="32" fill="var(--selected)"/>
    <path d="M19 48H${x(1)}" stroke="currentColor"/>${ticks.join('')}
    <text x="${x(.5)}" y="100">Abstain <tspan class="num">42–58%</tspan></text>
    ${finite(p.ci_low) && finite(p.ci_high)
      ? `<path d="M${x(p.ci_low)} 40H${x(p.ci_high)}" stroke="var(--accent)" stroke-width="5"/>` : ''}
    <path d="M${point} 21V54" stroke="var(--ink)" stroke-width="2"/>
    <circle cx="${point}" cy="40" r="5" fill="var(--ink)"/>
    <text class="num" x="${Math.min(width - 26, Math.max(26, point))}" y="15" fill="var(--ink)">${percent(p.calibrated_prob)}</text>
  </svg>`;
}

function drawTimeline(cues, duration, width) {
  const track = $('track');
  if (!track) return;
  const active = document.activeElement?.dataset.cue;
  track.replaceChildren();
  const laneEnds = [];
  const lanes = [];
  const pos = t => clamp(t / duration) * width;
  for (const [index, cue] of cues.entries()) {
    const start = Math.min(width - 3, pos(cue.start_s));
    const end = Math.min(width, Math.max(start + 3, pos(cue.end_s)));
    const button = document.createElement('button');
    button.className = 'cue';
    button.tabIndex = 0;
    button.dataset.cue = index;
    button.innerHTML = `<span>${label(cue.channel)} · ${label(cue.cue_type)} ${mono(seconds(cue.start_s))}</span>`;
    button.style.maxWidth = width + 'px';
    track.append(button);
    const labelWidth = Math.min(width, Math.ceil(button.getBoundingClientRect().width) + 1);
    const left = Math.min(start, width - labelWidth);
    const right = Math.max(left + labelWidth, end);
    let lane = laneEnds.findIndex(edge => edge + 16 <= left);
    if (lane < 0) lane = laneEnds.length;
    laneEnds[lane] = right;
    if (!lanes[lane]) lanes[lane] = document.createElement('div');
    const rail = lanes[lane];
    rail.className = 'lane';
    rail.append(button);
    button.style.left = left + 'px';
    button.style.width = (right - left) + 'px';
    button.style.setProperty('--start', (start - left) + 'px');
    button.style.setProperty('--length', (end - start) + 'px');
    button.dataset.seek = cue.start_s;
  }
  track.append(...lanes);
  for (const rail of lanes) {
    rail.style.height = Math.max(...Array.from(rail.children, b => b.offsetHeight)) + 'px';
  }
  if (active) track.querySelector(`[data-cue="${active}"]`)?.focus({preventScroll: true});
  syncTime(duration);
}

function syncTime(duration) {
  const time = $('player').currentTime;
  $('playhead').style.left = clamp(time / duration) * 100 + '%';
  $('elapsed').textContent = seconds(time) + ' / ' + seconds(duration);
}

function evidence(cue) {
  const crops = (cue.frame_artifact_paths || []).map(path => {
    const url = '/api/artifact?path=' + encode(path);
    return `<a href="${url}" target="_blank" rel="noopener"><img loading="lazy" src="${url}" alt="Frame at ${seconds(cue.start_s)} in the ${label(cue.channel)} cue"></a>`;
  }).join('');
  const verification = cue.verified === true ? 'Verified' : cue.verified === false ? 'Unverified' : 'Not checked';
  return `<section class="evidence">
    <div>
      <button class="seek num" data-seek="${escapeHTML(cue.start_s)}">${seconds(cue.start_s)} – ${seconds(cue.end_s)}</button>
      <h3>${label(cue.channel)} · ${label(cue.cue_type)}</h3>
    </div>
    <div>
      <p>${escapeHTML(cue.description)}</p>
      <p><strong>Baseline</strong> ${escapeHTML(cue.baseline_comparison || 'No comparison reported.')}</p>
      <p><strong>Benign alternative</strong> ${escapeHTML(cue.benign_alternative || 'None reported.')}</p>
      <p class="meta"><strong class="${cue.verified ? 'green' : 'amber'}">${verification}</strong> ${escapeHTML(cue.verification_note)}</p>
    </div>
    <div class="crops">${crops || 'No frame crop'}</div>
  </section>`;
}

function metrics(f) {
  if (!f) return '<p>Local measurements are unavailable.</p>';
  const rows = [
    ['Face visible', percent(f.vis_face_detected_ratio)],
    ['Blinks per minute / peak in 5s', number(f.vis_blink_rate_per_min, 1) + ' / ' + number(f.vis_blink_burst_max_5s, 0)],
    ['Smile asymmetry', number(f.vis_smile_asymmetry_mean)],
    ['Head still', percent(f.vis_head_freeze_ratio)],
    ['Mean pitch ± SD', number(f.ac_f0_mean_hz, 1) + ' ± ' + number(f.ac_f0_std_hz, 1) + ' Hz'],
    ['Jitter / shimmer', percent(f.ac_jitter_rel) + ' / ' + percent(f.ac_shimmer_rel)],
    ['Pauses per minute / longest', number(f.ac_pause_count_per_min, 1) + ' / ' + seconds(f.ac_pause_max_s)],
    ['Audio / video correlation and lag', number(f.xm_av_motion_rms_corr) + ' / ' + seconds(f.xm_av_lag_peak_s)]
  ];
  return `<dl>${rows.map(([key, value]) => `<div><dt>${key}</dt><dd>${mono(value)}</dd></div>`).join('')}</dl>`;
}

function renderClip(data, contender) {
  const c = data.clip;
  const upload = c.is_user_upload || clips.find(item => item.clip_id === c.clip_id)?.is_user_upload;
  // The paired baseline files retain their original internal prediction IDs.
  const available = data.available_predictions ?? data.contender_comparison?.map(item => item.contender_id);
  const matches = available?.includes(contender) ?? (data.prediction?.contender_id === contender);
  const p = matches || !contender || upload ? data.prediction : null;
  const modelNote = upload && p?.contender_id && p.contender_id !== contender
    ? `<p>Upload analyzed by ${label(p.contender_id)}.</p>` : '';
  const refs = p ? data.reference_clips || [] : [];
  const cues = [...(p?.cues || [])].sort((a, b) => a.start_s - b.start_s);
  const duration = c.duration_seconds;
  const comparisons = data.contender_comparison || [];
  const truth = ['Truthful', 'Deceptive'][c.label] || 'Unknown';
  const source = /^https?:\/\//i.test(c.source_url)
    ? `<a href="${escapeHTML(c.source_url)}" target="_blank" rel="noopener noreferrer">View source</a>` : '';
  $('reading').innerHTML = `
    <div class="overview">
      <div>
        <video id="player" preload="metadata" controls playsinline aria-label="Selected video"></video>
        <p id="video-error" role="status"></p>
      </div>
      <div>
        <h1>${mono(c.clip_id)}</h1>
        <p class="meta">${label(c.domain)} · ${escapeHTML(c.speaker_label || c.speaker_id)} · ${mono(seconds(duration))} · ${upload ? 'Uploaded video' : 'Ground truth · ' + truth}</p>
        ${modelNote}
        ${p ? `<p><strong>Intake gate</strong> ${[label(p.intake_status), escapeHTML(p.intake_reason || 'No intake note recorded.')].filter(Boolean).join(' · ')}</p>
          ${refs.map(ref => `<button class="reference" data-ref="${escapeHTML(ref.clip_id)}">Reference clip · ${mono(ref.clip_id)} · ${mono(seconds(ref.duration_seconds))}</button>`).join('')}
          <p>${escapeHTML(p.error || p.refusal_reason || p.summary)}</p>`
        : `<p>No result for ${label(contender)} on this clip.</p>
          ${comparisons.length ? `<button class="secondary" data-model="${escapeHTML(comparisons[0].contender_id)}">View ${label(comparisons[0].contender_id)}</button>` : ''}`}
      </div>
    </div>
    ${p ? calibration(p) : ''}
    ${cues.length && duration > 0 ? `<figure data-picture>
      <figcaption class="line"><h2>Cue timeline</h2><span class="num" id="elapsed"></span></figcaption>
      <div class="timeline">
        <div class="line axis">${[0, .25, .5, .75, 1].map(t => mono(seconds(t * duration))).join('')}</div>
        <div id="track"></div><span id="playhead"></span>
      </div>
    </figure>` : ''}
    ${p?.prosecution_brief || p?.defense_brief ? `<section class="block">
      <h2>Adversarial cross-examination</h2>
      <div class="pair cases">
        <section><h3>Prosecution case</h3><p>${escapeHTML(p.prosecution_brief || 'No case recorded.')}</p></section>
        <section><h3>Defense steel-man</h3><p>${escapeHTML(p.defense_brief || p.strongest_benign_explanation || 'No defense recorded.')}</p></section>
      </div>
    </section>` : ''}
    <section class="block"><h2>Evidence cues &amp; verified frame crops</h2>
      ${p?.within_subject_baseline_summary ? `<p>${escapeHTML(p.within_subject_baseline_summary)}</p>` : ''}
      ${cues.map(evidence).join('') || '<p>No timestamped cues recorded.</p>'}
    </section>
    <div class="pair block support">
      <section><h2>Local FACS &amp; prosody</h2><p class="meta">Facial movement at 15 fps · Audio at 100 Hz</p>${metrics(data.local_telemetry?.features)}</section>
      <section><h2>Contender agreement</h2>
        ${comparisons.map(item => `<button class="comparison" data-model="${escapeHTML(item.contender_id)}" aria-pressed="${item.contender_id === contender}">
          <span>${label(item.contender_id)}</span><span>${decision(item)}</span></button>`).join('') || '<p>No comparisons available.</p>'}
      </section>
    </div>
    <section class="block"><h2>Transcript &amp; provenance</h2>
      <p class="transcript">${escapeHTML(c.transcript || 'No transcript stored.')}</p>
      <p class="meta">${[label(c.dataset), label(c.tier), escapeHTML(c.source_date), source,
        c.memorization_quarantined ? 'Excluded for possible memorization' : ''].filter(Boolean).join(' · ')}</p>
      <p>${escapeHTML(c.notes)}</p>
    </section>`;
  const player = $('player');
  player.onerror = () => {
    if (player.isConnected) $('video-error').textContent = 'This video is missing or cannot play in this browser.';
  };
  player.src = '/api/video/' + encode(c.clip_id);
  watch('ruler', width => drawRuler(p, width));
  watch('track', width => drawTimeline(cues, duration, width));
  if ($('track')) player.ontimeupdate = () => syncTime(duration);
}

$('reading').addEventListener('error', event => {
  if (event.target.matches('img')) event.target.parentElement.replaceWith('Frame unavailable');
}, true);
$('reading').onclick = event => {
  const button = event.target.closest('button');
  if (!button) return;
  const {seek, ref, model} = button.dataset;
  if (seek != null) {
    $('player').currentTime = Number(seek);
    $('player').scrollIntoView({block: 'nearest'});
  } else if (ref) {
    jumpToClip(ref);
  } else if (model) {
    $('contender').value = model;
    loadClips();
    $('reading').focus();
    window.scrollTo(0, 0);
  }
};

// A file replacement invalidates both the metadata read and its intake response.
let previewVersion = 0;
let previewReady = false;
let currentJob = null;
let polling;
let jobsVersion = 0;
const jobPath = id => 'analyze/jobs/' + encode(id);

function durationOf(file) {
  return new Promise((resolve, reject) => {
    const video = document.createElement('video');
    const url = URL.createObjectURL(file);
    const timer = setTimeout(finish, 15000);
    function finish() {
      const duration = video.duration;
      clearTimeout(timer);
      video.onloadedmetadata = video.onerror = null;
      video.removeAttribute('src');
      video.load();
      URL.revokeObjectURL(url);
      if (finite(duration) && duration > 0) resolve(duration);
      else reject(new Error('Could not read the video duration. Try a playable MP4, MOV or WebM file.'));
    }
    video.preload = 'metadata';
    video.onloadedmetadata = video.onerror = finish;
    video.src = url;
  });
}

async function preview() {
  const version = ++previewVersion;
  previewReady = false;
  $('run').disabled = true;
  $('override').hidden = $('retry-preview').hidden = true;
  $('force').checked = false;
  $('form-error').textContent = '';
  for (const id of ['video', 'baseline']) {
    const input = $(id);
    const file = input.files[0];
    input.nextElementSibling.textContent = file ? file.name + ' · ' + number(file.size / 1048576, 1) + ' MB'
      : id === 'video' ? 'Drop a video here' : 'Optional · Drop a reference clip here';
    input.parentElement.nextElementSibling.hidden = !file;
    input.parentElement.querySelector('.choose').textContent = file ? 'Choose another file'
      : id === 'video' ? 'Upload video' : 'Add reference';
  }
  const file = $('video').files[0];
  const baseline = $('baseline').files[0];
  const invalid = [file, baseline].find(f => f && (!/\.(mp4|webm|mov|mkv)$/i.test(f.name)
    || f.size === 0 || f.size > 150 * 1024 * 1024));
  if (invalid) {
    $('preview').textContent = invalid.name + ' needs to be a nonempty video in a supported format up to 150 MB.';
    return;
  }
  try {
    $('preview').textContent = 'Checking video duration…';
    const [duration, referenceDuration] = await Promise.all([file && durationOf(file), baseline && durationOf(baseline)]);
    if (version !== previewVersion) return;
    if (baseline) $('baseline').nextElementSibling.textContent += ' · ' + seconds(referenceDuration);
    if (!file) {
      $('preview').textContent = 'Choose a target video to check its duration.';
      return;
    }
    const query = new URLSearchParams({duration_seconds: duration, has_same_speaker_baseline: Boolean(baseline)});
    const result = await api('intake-check?' + query);
    if (version !== previewVersion) return;
    const message = result.auto_abstain
      ? 'This clip is under 15 seconds. Running analysis will record an abstention. Add a same-speaker reference for a score or choose a diagnostic scan below.'
      : baseline ? 'The reference clip will be used to compare the same speaker.'
        : 'This clip is long enough to compare the start with later moments.';
    $('preview').innerHTML = `${mono(seconds(duration))} · ${label(result.status)}. ${message}`;
    $('override').hidden = !result.auto_abstain;
    previewReady = true;
    $('run').disabled = false;
  } catch (error) {
    if (version !== previewVersion) return;
    $('preview').textContent = error.message;
    $('retry-preview').hidden = false;
  }
}

$('retry-preview').onclick = preview;
for (const input of [$('video'), $('baseline')]) {
  const zone = input.parentElement;
  input.onchange = preview;
  zone.ondragover = event => {
    event.preventDefault();
    if (!$('inputs').disabled) zone.classList.add('drag');
  };
  zone.ondragleave = () => zone.classList.remove('drag');
  zone.ondrop = event => {
    event.preventDefault();
    zone.classList.remove('drag');
    if ($('inputs').disabled) return;
    if (event.dataTransfer.files.length !== 1) {
      $('form-error').textContent = 'Drop one file at a time. Your previous selection is unchanged.';
      return;
    }
    input.files = event.dataTransfer.files;
    preview();
  };
  zone.nextElementSibling.onclick = () => {
    input.value = '';
    input.focus();
    preview();
  };
}

const done = job => /^(complete|completed|succeeded|success|done)$/i.test(job.status);
const stopped = job => /^(failed|error|cancelled|canceled|removed|deleted)$/i.test(job.status);
function updateTracker(job) {
  const complete = done(job);
  const terminal = complete || stopped(job);
  const progress = complete ? 100 : Math.min(99, Math.max(0, Number(job.progress_pct) || 0));
  const stage = String(job.stage || '') + ' ' + (job.stage_label || '');
  const steps = [/intake|queue|preparing/i, /local|feature|telemetry|facs|prosody/i, /astra|examiner|model/i,
    /judge|adversarial/i, /calibrat|ground/i];
  const index = complete ? 5 : steps.findLastIndex(pattern => pattern.test(stage));
  const abstained = job.intake_preview?.auto_abstain && job.analysis_mode !== 'force_full';
  $('tracker').hidden = false;
  $('stage').textContent = terminal ? title(job.status) : (job.stage_label || job.message || title(job.stage) || 'Queued') + ' · ' + progress + '%';
  $('progress').value = progress;
  const recent = $('jobs').querySelectorAll('[data-progress]');
  for (const cell of recent) {
    if (cell.dataset.progress === job.job_id) cell.textContent = $('stage').textContent;
  }
  $('cancel').hidden = terminal;
  $('cancel').disabled = false;
  Array.from($('steps').children).forEach((item, i) => {
    item.hidden = abstained && i > 0 && i < 5;
    item.classList.toggle('finished', complete || i < index);
    if (i === index && !terminal) item.setAttribute('aria-current', 'step');
    else item.removeAttribute('aria-current');
  });
  $('result').textContent = '';
  if (terminal) {
    currentJob = null;
    $('inputs').disabled = false;
    if (complete && job.clip_id) {
      $('result').innerHTML = openButton(job);
      loadClips(selected, true).then(loadJobs);
    } else {
      $('form-error').textContent = job.error || job.error_message || '';
      loadJobs();
    }
  } else {
    currentJob = job;
    polling = setTimeout(() => poll(job), 2500);
  }
}

async function poll(job) {
  if (currentJob !== job) return;
  try {
    const latest = await api(jobPath(job.job_id));
    if (currentJob !== job) return;
    $('form-error').textContent = '';
    updateTracker({...job, ...latest});
  } catch (error) {
    if (currentJob !== job) return;
    if (error.status === 404) {
      updateTracker({...job, status: 'removed', error: 'This job is no longer available.'});
    } else {
      $('form-error').textContent = 'Could not refresh progress. Retrying. ' + error.message;
      polling = setTimeout(() => poll(job), 2500);
    }
  }
}

$('upload').onsubmit = async event => {
  event.preventDefault();
  if (!previewReady || $('inputs').disabled) return;
  const body = new FormData($('upload'));
  if (!$('baseline').files.length) body.delete('baseline_video');
  body.set('analysis_mode', $('force').checked ? 'force_full' : 'auto');
  $('inputs').disabled = true;
  $('form-error').textContent = '';
  $('tracker').hidden = false;
  $('stage').textContent = 'Uploading video…';
  $('progress').removeAttribute('value');
  $('steps').hidden = $('cancel').hidden = true;
  $('result').textContent = '';
  try {
    const job = await api('analyze/upload', {method: 'POST', body});
    if (!job?.job_id) throw new Error('No job ID returned. Check recent analyses before retrying.');
    uploadNames.set(job.clip_id, body.get('video').name);
    $('steps').hidden = false;
    updateTracker({analysis_mode: body.get('analysis_mode'), ...job});
    if (currentJob) loadJobs();
  } catch (error) {
    $('tracker').hidden = true;
    $('form-error').textContent = error.message;
    $('inputs').disabled = false;
    $('run').focus();
  }
};

async function removeJob(id, button) {
  const active = currentJob?.job_id === id;
  const job = active ? currentJob : null;
  if (!active && !confirm('Remove this analysis and its uploaded footage?')) return;
  if (active) {
    clearTimeout(polling);
    currentJob = null;
    $('cancel').disabled = true;
  }
  button.disabled = true;
  try {
    const response = await api(jobPath(id), {method: 'DELETE'});
    uploadNames.delete(job?.clip_id || button.dataset.clip);
    if (active) {
      updateTracker({...job, status: 'cancelled', ...response});
    } else {
      if ($('result').querySelector('button')?.dataset.job === id) $('tracker').hidden = true;
      loadJobs();
      loadClips(selected, true);
    }
  } catch (error) {
    button.disabled = false;
    if (active) {
      $('form-error').textContent = 'Could not cancel. ' + error.message;
      updateTracker(job);
    } else $('jobs-error').textContent = error.message;
  }
}
$('cancel').onclick = () => {
  if (currentJob) removeJob(currentJob.job_id, $('cancel'));
};
function openButton(job) {
  return `<button class="secondary" data-open="${escapeHTML(job.clip_id)}" data-job="${escapeHTML(job.job_id)}">Open inspector</button>`;
}
$('analyze').addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button) return;
  if (button.dataset.open) jumpToClip(button.dataset.open, flagship);
  if (button.dataset.remove) removeJob(button.dataset.remove, button);
});

function table(headers, rows) {
  if (!rows.length) return '<p>No results available.</p>';
  return `<div class="table-wrap"><table><thead><tr>${headers.map(h => `<th scope="col">${h}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(([first, ...cells]) => `<tr><th scope="row">${first}</th>${cells.map((cell, i) =>
      `<td data-heading="${headers[i + 1]}">${cell}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}

async function loadJobs() {
  const version = ++jobsVersion;
  $('jobs-error').textContent = '';
  try {
    const response = await api('analyze/jobs');
    if (jobsVersion !== version) return;
    const jobs = Array.isArray(response) ? response : response.jobs;
    const running = jobs.find(j => !done(j) && !stopped(j));
    if (running && !$('inputs').disabled) {
      $('inputs').disabled = true;
      $('steps').hidden = false;
      updateTracker(running);
    }
    $('jobs').innerHTML = jobs.length ? table(['Filename', 'Duration', 'Intake', 'Calibrated result', 'Actions'], jobs.map(job => {
      const clip = clips.find(c => c.clip_id === job.clip_id);
      const p = job.prediction_summary || job.result?.prediction_summary || job.result?.prediction
        || clip?.prediction_summary || job.result || job;
      const intake = job.intake_preview || {};
      const action = done(job) && job.clip_id ? openButton(job) : '';
      const remove = done(job) || stopped(job)
        ? `<button data-remove="${escapeHTML(job.job_id)}" data-clip="${escapeHTML(job.clip_id)}">Remove</button>` : '';
      return [escapeHTML(job.filename || job.original_filename || uploadNames.get(job.clip_id) || job.clip_id),
        mono(seconds(job.duration_seconds ?? intake.duration_seconds ?? clip?.duration_seconds)),
        label(job.intake_status || intake.status || p.intake_status) || '—',
        done(job) ? decision(p) : `<span data-progress="${escapeHTML(job.job_id)}">${escapeHTML(job.error || job.stage_label || job.message || title(job.status))}</span>`,
        `<div class="actions">${action}${remove}</div>`];
    })) : '<p>No uploaded analyses yet.</p>';
  } catch (error) {
    if (version === jobsVersion) retry('jobs', error, loadJobs, 'Reload analyses');
  }
}

const auroc = row => row.auroc_uncontaminated ?? row.auroc_all;
function gatePill(passed) {
  if (passed == null) return '—';
  return passed ? '<span class="pill-pass">Pass</span>' : '<span class="pill-fail">Fail</span>';
}
function gate(passed) {
  if (passed == null) return '—';
  return passed ? '<span class="green">Pass</span>' : '<span class="red">Fail</span>';
}
function leaderboard(cohort) {
  const rows = cohort.contenders || [];
  return table(['Contender', 'AUROC', '95% CI', 'Raw', 'Lift vs transcript (p)', 'Lift vs FACS (p)',
    'ECE', 'Brier skill', 'Stress FPR', 'Grounding', 'Gate'], rows.map(r => {
    const lift = (delta, p) => finite(delta) ? mono(signed(delta)) + ' ' + mono('(' + number(p) + ')') : '—';
    return [label(r.contender_id), mono(number(auroc(r))),
      mono(number(r.auroc_ci_low)) + ' to ' + mono(number(r.auroc_ci_high)),
      mono(number(cohort.raw_auroc_by_contender?.[r.contender_id])),
      lift(r.delta_auroc_vs_b0, r.delong_p_vs_b0), lift(r.delta_auroc_vs_b1, r.delong_p_vs_b1),
      mono(number(r.ece_uncontaminated)), mono(signed(r.brier_skill_score)),
      mono(percent(r.hard_negative_fpr)), mono(percent(r.grounding_verified_rate)), gate(r.gate_passed)];
  }));
}

function drawComparison(rows, width) {
  const host = $('plot');
  if (!host) return;
  const compact = width < 780;
  const start = compact ? 21 : 225;
  const end = width - (compact ? 22 : 75);
  const x = value => start + (end - start) * clamp((value - .3) / .6);
  const height = compact ? 76 : 51;
  const top = compact ? 83 : 64;
  const bottom = top + height * rows.length - 20;
  const axis = Array.from({length: 7}, (_, i) => {
    const value = (i + 3) / 10;
    const grid = compact ? rows.map((_, index) => `M${x(value)} ${top + index * height + 11}v36`).join(' ')
      : `M${x(value)} ${top - 18}V${bottom}`;
    return `<path d="${grid}" stroke="${i === 2 ? 'var(--muted)' : 'var(--divider)'}" ${i === 2 ? 'stroke-dasharray="4 4"' : ''}/>
      <text class="num" x="${x(value)}" y="${bottom + 19}">${number(value, 2)}</text>`;
  });
  const marks = rows.map((r, i) => {
    const leader = r.contender_id === flagship;
    const color = leader ? 'var(--accent)' : 'var(--muted)';
    const y = top + i * height + (compact ? 21 : 0);
    const low = x(r.auroc_ci_low);
    const high = x(r.auroc_ci_high);
    const point = x(auroc(r));
    const labelY = compact ? y - 22 : y + 5;
    const note = leader && finite(r.delta_auroc_vs_b1)
      ? `<path d="M${point} ${y - 8}V${compact ? 49 : 28}h-12" stroke="${color}" fill="none"/>
        <text x="${width / 2}" y="17">${signed(r.delta_auroc_vs_b1)} vs Classical FACS, p = ${number(r.delong_p_vs_b1)}${compact ? '' : ' · ' + percent(r.hard_negative_fpr) + ' stressed courtroom FPR'}</text>
        ${compact ? `<text x="${width / 2}" y="37">${percent(r.hard_negative_fpr)} stressed courtroom FPR</text>` : ''}` : '';
    return `<g fill="${color}" font-weight="${leader ? 700 : 500}">
      <text x="0" y="${labelY}" text-anchor="start">${label(r.contender_id)}</text>
      <text class="num" x="${width - 1}" y="${labelY}" text-anchor="end">${number(auroc(r))}</text>
      ${finite(r.auroc_ci_low) && finite(r.auroc_ci_high) ?
        `<path d="M${low} ${y}H${high}M${low} ${y - 6}v12M${high} ${y - 6}v12" stroke="${color}" stroke-width="${leader ? 3 : 1.5}"/>` : ''}
      <circle cx="${point}" cy="${y}" r="${leader ? 6 : 4}"/>${note}
    </g>`;
  });
  host.innerHTML = `<svg width="100%" height="${bottom + 46}" role="img" aria-label="Paired AUROC with 95% confidence intervals. Chance is 0.50. Exact readings follow in the table.">
    ${axis.join('')}<text x="${x(.5)}" y="${bottom + 37}">Chance</text>${marks.join('')}</svg>`;
}

function regimes(cohort) {
  const stratified = cohort.stratified_v2 || {};
  const entries = Object.entries(stratified[flagship]?.by_intake_regime || {});
  if (!entries.length) return '';
  return `<section class="block"><h2>Intake-regime breakdown</h2>
    ${table(['Flagship intake', 'Clips', 'Calibrated AUROC', 'Raw AUROC', 'Abstain rate'],
      entries.map(([key, r]) => [label(key), mono(r.n), mono(number(r.auroc_calibrated)),
        mono(number(r.auroc_raw)), mono(percent(r.abstain_rate))]))}</section>`;
}

function gateReasons(row) {
  return (row.gate_failures || []).map(reason => {
    if (reason.startsWith('Calibration failed: ECE=') && reason.includes('> 0.05')) {
      return `Calibration error was ${mono(number(row.ece_uncontaminated))}, above the limit of ${mono('0.050')}.`;
    }
    if (reason.startsWith('Failed lift vs Baseline 0:') && reason.includes('need >= +0.05')) {
      return `Lift over the transcript model was ${mono(signed(row.delta_auroc_vs_b0))} (p = ${mono(number(row.delong_p_vs_b0))}).
        The gate requires at least ${mono('+0.050')} with p below ${mono('0.050')}.`;
    }
    return escapeHTML(reason.replace(/[-+]?\d+\.\d{4,}/g, value =>
      value.startsWith('+') ? signed(Number(value)) : number(Number(value))));
  }).join(' ');
}

function primary(cohort) {
  const rows = cohort.contenders || [];
  const lead = rows.find(r => r.contender_id === flagship);
  const active = cohort.stratified_v2?.[flagship];
  let finding = '';
  if (lead) {
    const activeResult = active ? ` (${mono(number(active.active_non_abstained_auroc_cal))} on ${mono(active.active_non_abstained_n)} active clips)` : '';
    finding = `<p class="finding">Glass House v2 (prior benchmark) reaches ${mono(number(auroc(lead)))} AUROC across ${mono(cohort.n_clips)} balanced clips${activeResult}.
      Its lift over classical FACS and prosody is ${mono(signed(lead.delta_auroc_vs_b1))} (p = ${mono(number(lead.delong_p_vs_b1))}).
      The false positive rate was ${mono(percent(lead.hard_negative_fpr))}${cohort.n_clips === 120 ? ' across 25 stressed courtroom witnesses' : ' on stressed courtroom controls'}.</p>
      <p class="gate-note"><strong>Prior v2 gate</strong> ${gatePill(lead.gate_passed)} — ${gateReasons(lead)}</p>`;
  }
  return `<figure data-picture><figcaption><h2>Paired AUROC &amp; 95% confidence intervals</h2>${finding}</figcaption><div id="plot"></div></figure>
    <section class="block"><h2>Paired leaderboard · ${mono(cohort.n_clips)} clips</h2>${leaderboard(cohort)}</section>${regimes(cohort)}`;
}

function extended(data) {
  if (!data) return '';
  function values(object, field = '') {
    if (object === null || typeof object !== 'object') {
      if (finite(object) && /rate|accuracy|fpr|coverage/.test(field)) return mono(percent(object));
      if (finite(object)) return mono(Number.isInteger(object) ? object : number(object));
      return escapeHTML(object ?? '—');
    }
    return `<dl>${Object.entries(object).map(([key, value]) =>
      `<div><dt>${label(key)}</dt><dd>${values(value, key)}</dd></div>`).join('')}</dl>`;
  }
  const {contenders, stratified_v2, raw_auroc_by_contender, ...other} = data;
  const domainEntries = Object.entries(stratified_v2?.[flagship]?.by_domain || {});
  const domainsHtml = domainEntries.length ? `<section class="block"><h3>Zero-contamination breakdown by regime</h3>
    ${table(['Regime', 'Clips', 'Calibrated AUROC', 'Raw AUROC'],
      domainEntries.map(([key, r]) => [label(key), mono(r.n), mono(number(r.auroc_calibrated)), mono(number(r.auroc_raw))]))}</section>` : '';
  const lead = (contenders || []).find(r => r.contender_id === flagship);
  const metaLine = finite(data.n_clips)
    ? `<p class="finding">${mono(data.n_clips)} strictly post-${escapeHTML(data.cutoff_date || '2026-05-18')} clips across ${mono(data.n_speakers)} unseen speakers (${mono(data.n_truth)} truthful / ${mono(data.n_lie)} deceptive).${
        lead ? ` Glass House v2 leads at ${mono(number(auroc(lead)))} calibrated (${mono(number(raw_auroc_by_contender?.[flagship]))} raw) AUROC, ${mono(signed(lead.delta_auroc_vs_b1))} vs Classical FACS and ${mono(signed(lead.delta_auroc_vs_b0))} vs transcript-only; ECE ${mono(number(lead.ece_uncontaminated))}, ${mono(percent(lead.grounding_verified_rate))} grounded.` : ''
      }</p>` : '';
  return `<section class="block"><h2>Post-May 2026 Zero-Contamination Extended Cohort · ${mono(data.n_clips || '')} clips</h2>
    ${metaLine}
    ${Array.isArray(contenders) ? leaderboard(data) + domainsHtml + regimes(data) : values(data)}
    ${Array.isArray(contenders) ? `<details><summary>Cohort details</summary>${values(other)}</details>` : ''}
    </section>`;
}

function neutralV3(data) {
  if (!data || !Array.isArray(data.contenders)) return '';
  const c = data.cohort || {};
  const lead = data.contenders.find(r => r.contender_id === 'c5_v3_stage1_neutral_examiner') || data.contenders[0];
  const v2 = data.contenders.find(r => r.contender_id === 'c4_v2_unlabeled_sibling_control');
  const dl = data.paired_delong_tests || {};
  return `<section class="block"><h2>Glass House v3 · Pre-game neutral baseline (${mono(c.n_clips || 53)} clips)</h2>
    <p class="finding">Strictly post-${escapeHTML(data.cutoff_date || '2026-05-18')} <em>The Traitors</em> Roundtable cohort (${mono(c.n_traitor_lies)} Traitor lies / ${mono(c.n_faithful_truths)} Faithful truths across ${mono(c.n_speakers)} unseen speakers). Replacing v2’s unlabeled sibling clip with each speaker’s verified Episode 1 pre-role-assignment neutral introduction lifted direct multimodal video+audio scoring to ${mono(number(lead?.auroc_calibrated))} calibrated AUROC (${mono(number(lead?.auroc_raw))} raw, ${mono(signed((lead?.auroc_calibrated ?? 0) - (v2?.auroc_calibrated ?? 0)))} vs v2 control, ${mono('+0.243')} vs Classical FACS p = ${mono('0.030')}, ${mono(percent(lead?.cue_grounding_rate))} grounded) — while revealing that text-only Stage-2 re-scoring without seeing the baseline video drops to ${mono(number(data.contenders[0]?.auroc_calibrated))}.</p>
    ${table(['Contender', 'Raw AUROC', 'Cal AUROC', 'ECE', 'Brier skill', 'Grounding', 'CA S04 Raw', 'AU S03 Raw'],
      data.contenders.map(r => [
        escapeHTML(r.display_name || r.contender_id),
        mono(number(r.auroc_raw)),
        mono(number(r.auroc_calibrated)),
        mono(number(r.ece)),
        mono(signed(r.brier_skill)),
        r.cue_grounding_rate != null ? mono(percent(r.cue_grounding_rate)) : '—',
        mono(number(r.canada_s04_raw_auroc)),
        mono(number(r.australia_s03_raw_auroc)),
      ]))}
    ${dl.v3_stage1_vs_v2_raw ? `<p class="muted">Paired DeLong: v3 direct multimodal examiner vs v2 sibling control raw delta ${mono(signed(dl.v3_stage1_vs_v2_raw.diff))} (p = ${mono(number(dl.v3_stage1_vs_v2_raw.p_value))}); v3 Stage-1 vs Classical FACS calibrated delta ${mono('+0.243')} (p = ${mono('0.030')}).</p>` : ''}
  </section>`;
}

function earningsLift(lift) {
  if (!lift) return '';
  const changes = [
    ['Corporate raw AUROC', 'corporate_auroc'],
    ['Expected calibration error (ECE)', 'ece'],
    ['Brier skill', 'brier_skill'],
  ];
  return `<aside class="earnings" aria-labelledby="lift-title">
    <h3 id="lift-title">Corporate lift · Full SEC 8-K Exhibit 99.1 + expanded XBRL free cash flow (FCF)</h3>
    <p class="meta">XBRL alone → full earnings coverage. Higher AUROC and Brier skill are better. Lower ECE is better.</p>
    <dl>${changes.map(([name, key]) => {
      const format = value => mono(key === 'brier_skill' ? signed(value, 4) : number(value, 4));
      return `<div><dt>${name}</dt><dd>${format(lift['xbrl_only_' + key])} → <strong>${format(lift['full_earnings_' + key])}</strong></dd></div>`;
    }).join('')}</dl>
  </aside>`;
}

function calibrationAblation(scan) {
  if (!scan) return '';
  const clips = Array.isArray(scan.per_clip) ? scan.per_clip : [];
  const bar = (name, value, detail, bounded = false) => `<div class="calibration-row${bounded ? ' is-bounded' : ''}">
    <div class="line"><strong>${name}</strong> ${mono(number(value) + ' AUROC')}</div>
    <svg role="img" aria-label="${name} · ${number(value)} AUROC on a scale from zero to one, chance at 0.5" width="100%" height="20">
      <rect width="100%" y="4" height="12" fill="var(--divider)"/>
      <rect width="${finite(value) ? clamp(value) * 100 : 0}%" y="4" height="12" fill="currentColor"/>
      <line x1="50%" x2="50%" y2="20" stroke="var(--ink)" stroke-width="2"/>
    </svg>
    <div class="calibration-axis" aria-hidden="true"><span class="num">0.00</span><span class="num">0.50 chance</span><span class="num">1.00</span></div>
    <p>${detail}</p>
  </div>`;
  const pct = value => mono(finite(value) ? value + '%' : '—');
  const yesNo = value => value == null ? '—' : value ? 'Yes' : 'No';
  return `<section class="block calibration">
    <h2>Why face &amp; voice alone fail under pressure (${mono(number(scan.naive_face_voice_only_auroc))} vs ${mono(number(scan.bounded_4ch_auroc))} AUROC)</h2>
    <p class="finding">Can stress cues alone distinguish an evasive answer from an honest one under hostile questioning?</p>
    <figure>
      <figcaption class="meta">Same ${mono(scan.n_clips_scanned_30fps)} clips scanned natively at 30fps + 100Hz · AUROC ranks evasive above truthful answers (0.50 = coin flip). Unlike the raw v5 model score above, the bounded 4-channel score combines verified public records (55%), wording (20%), face (15%) and voice (10%) under hard safety caps.</figcaption>
      ${bar('Naive 30fps face + voice micro-expressions alone', scan.naive_face_voice_only_auroc,
        `${mono(percent(scan.naive_microexp_hostile_truthful_fpr))} false-alarm rate on truthful answers under hostile questioning, counting two or more timed stress cues as an alarm.`, false)}
      ${bar('Glass House bounded 4-channel engine', scan.bounded_4ch_auroc,
        `Public record + wording + 30fps face + 100Hz voice · Political AUROC ${mono(number(scan.bounded_4ch_political_auroc))} · Corporate AUROC ${mono(number(scan.bounded_4ch_corporate_auroc))}`, true)}
    </figure>
    <p><strong>High-confidence false-positive rate</strong> · DEM ${mono(percent(scan.bounded_4ch_dem_high_fpr))} · REP ${mono(percent(scan.bounded_4ch_rep_high_fpr))} · Hostile ${mono(percent(scan.bounded_4ch_hostile_high_fpr))}</p>
    <p class="meta">The engine counts a high-confidence alarm at 70% or above. The two rules use different thresholds. These small groups cannot establish population-wide fairness.</p>
    <details><summary>Audit all ${clips.length} post-May 2026 clip scores</summary>
      <p>Each row shows the benchmark label, timed cues and both scores. Without adverse evidence from a verified record, confidence cannot exceed 62%. A clean match caps it at 28%. Scores cannot establish intent.</p>
      ${table(['Clip ID', 'Domain', 'Party', 'Benchmark label', 'Hostile', 'Timed cues', 'Face + voice', '4-channel', 'Band', 'Missing-record cap'],
        clips.map(r => [
          `<span class="clip-id" title="${escapeHTML(r.clip_id)}">${escapeHTML(r.clip_id)}</span>`,
          r.is_political ? 'Political' : 'Corporate',
          r.party && r.party !== 'none' ? escapeHTML(r.party.toUpperCase()) : '—',
          r.label === 0 ? 'Consistent with record' : r.label === 1 ? 'Evasive / record conflict' : '—',
          yesNo(r.is_hostile), mono(r.timed_tells), pct(r.beh_only_pct), pct(r.full_4ch_pct),
          escapeHTML(r.full_4ch_band), yesNo(r.capped_by_missing_record),
        ]))}
    </details>
  </section>`;
}

function wave3CivicV5(data) {
  if (!Array.isArray(data?.contenders) || !data.contenders.length) return '';
  const c = data.cohort || {};
  const v5 = data.contenders.find(r => r.contender_id === 'c7_wave3_glasshouse_v5_sue');
  const par = data.bipartisan_fairness_gate_v5 || v5?.partisan_parity;
  const sue = data.sue_diagnostics || {};
  const partyLine = Object.entries(par?.party_fpr || {}).map(([g, d]) =>
    `<span style="white-space:nowrap">${escapeHTML(g.toUpperCase())}&nbsp;${mono(percent(d.fpr))}&nbsp;(n=${mono(d.n_truthful)})</span>`
  ).join(' · ');
  const dl = data.paired_delong_tests || {};
  const comparisons = [['B0', dl.v5_vs_b0_raw], ['v4', dl.v5_vs_v4_tba_only_raw]]
    .filter(([, test]) => test)
    .map(([name, test]) => `${mono(signed(test.diff, 4))} vs ${name} (p = ${mono(number(test.p_value, 4))})`).join(' · ');
  const shortName = row => {
    const id = row.contender_id;
    if (id === 'b0_wave3_transcript') return 'B0 · Transcript only (no video, no records)';
    if (id === 'c5_wave3_direct_av') return 'v3 · Direct video & audio (no records)';
    if (id === 'c6_wave3_tba_only') return 'v4 · 5-second cue clusters (no records)';
    if (id === 'c7_wave3_glasshouse_v5_sue') return 'v5 · Glass House (records + 8-K/FCF + 5s cues)';
    return row.display_name || id;
  };
  const wave3Headers = ['Model', 'Raw AUROC', 'Cal AUROC', 'Political raw', 'Corporate raw', 'ECE ↓', 'Brier ↑', 'Cue grounding', 'Hostile FPR', 'Partisan gap', 'Parity gate'];
  const ordered = [...data.contenders].sort((a, b) => Number(b.contender_id === 'c7_wave3_glasshouse_v5_sue') - Number(a.contender_id === 'c7_wave3_glasshouse_v5_sue'));
  const wave3Rows = ordered.map(r => {
    const isV5 = r.contender_id === 'c7_wave3_glasshouse_v5_sue';
    const cells = [
      ...[r.auroc_raw, r.auroc_calibrated, r.political_raw_auroc, r.corporate_raw_auroc].map(n => mono(number(n, 4))),
      isV5 ? `<span class="best-cell">${mono(number(r.ece, 4))}</span>` : mono(number(r.ece, 4)),
      isV5 ? `<span class="best-cell">${mono(signed(r.brier_skill, 4))}</span>` : mono(signed(r.brier_skill, 4)),
      mono(percent(r.cue_grounding_rate)),
      mono(percent(r.partisan_parity?.hard_negative_fpr)), mono(percent(r.partisan_parity?.max_fpr_gap)),
      gatePill(r.partisan_parity?.passed),
    ];
    return `<tr${isV5 ? ' class="flagship-row"' : ''}><th scope="row">${escapeHTML(shortName(r))}</th>${cells.map((c, i) => `<td data-heading="${wave3Headers[i + 1]}">${c}</td>`).join('')}</tr>`;
  }).join('');
  return `<section class="wave3">
    <div class="sheet-head">
      <div class="sheet-intro">
        <h1>Public &amp; corporate Q&amp;A benchmark</h1>
        <p class="finding">Four blinded models on ${mono(c.n_clips)} post-May 2026 clips. Adding public records + 5-second cues cut calibration error by 45% (ECE ${mono('0.1632')} → ${mono('0.0898')}) and lifted Brier skill from ${mono('+0.4612')} to ${mono('+0.7582')} while tying transcript-only on calibrated AUROC (${mono('0.9514')}). Below, the shipping bounded 4-channel engine adds hard safety caps to reach ${mono('0.972')} AUROC with ${mono('0.0%')} hostile false alarms.</p>
        <p class="meta">${escapeHTML(data.date_range?.join(' to '))} · ${mono(c.n_political_clips)} political · ${mono(c.n_corporate_clips)} corporate · ${mono(c.n_hostile_hard_negatives)} truthful answers under hostile questioning</p>
      </div>
      <button type="button" class="outline inspect-btn" data-primary data-view="inspector">Inspect clip scores</button>
    </div>
    <div class="table-wrap"><table><thead><tr>${wave3Headers.map(h => `<th scope="col">${h}</th>`).join('')}</tr></thead><tbody>${wave3Rows}</tbody></table></div>
    <details class="glossary-box"><summary>Metric glossary (AUROC, ECE, Brier, FPR &amp; parity gate)</summary>
      <p class="glossary">Raw / Cal AUROC: uncalibrated vs calibrated ranking accuracy (0.50 = chance, 1.00 = perfect) · ECE: calibration error (lower is better) · Brier: probability skill over guessing (higher is better) · Cue grounding: verified timestamp match · Hostile FPR &amp; Partisan gap: false alarms on truthful answers · Parity gate: ≤5% party gap &amp; ≤10% hostile FPR.</p>
    </details>
    ${earningsLift(data.full_earnings_corporate_lift)}
    ${v5?.metrics ? `<p class="gate-note"><strong>Overall v5 gate</strong> ${gatePill(v5.metrics.gate_passed)}${comparisons ? ' — Raw AUROC difference: ' + comparisons : ''}</p>
      ${v5.metrics.gate_failures?.length ? `<details><summary>Why v5 missed the overall gate</summary>
        <ul>${v5.metrics.gate_failures.map(reason => `<li>${escapeHTML(reason)}</li>`).join('')}</ul></details>` : ''}` : ''}
    ${par ? `<p class="gate-note"><strong>Bipartisan parity and citations</strong> ${gatePill(par.passed)} — False positives on consistent answers: ${partyLine} · gap ${mono(percent(par.max_fpr_gap))} (limit 5.0%) · hostile ${mono(percent(par.hard_negative_fpr))} (limit 10.0%).</p>
      <p class="meta">Citation checks: ${mono(sue.verified_audits)}/${mono(sue.total_audits)} verified (${mono(percent(par.citation_grounding_rate))}, required 100%). Exploratory smoke check on small speaker groups (n=3 per party); not proof of population-wide parity.</p>` : ''}
  </section>${calibrationAblation(data.microexpression_4ch_calibration)}`;
}

function tbaV4(data) {
  if (!data || !Array.isArray(data.contenders)) return '';
  const c = data.cohort || {};
  const diag = data.tba_cluster_diagnostics || {};
  const lead = data.contenders[0];
  return `<section class="block"><h2>Glass House v4 · 5-Second Stimulus-Cluster Controlled A/B · ${mono(c.n_clips || 53)} clips</h2>
    <p class="finding">Controlled ablation on the exact same strictly post-${escapeHTML(data.cutoff_date || '2026-05-18')} <em>The Traitors</em> Roundtable clips (${mono(c.n_traitor_lies)} Traitor lies / ${mono(c.n_faithful_truths)} Faithful truths). Forcing question-anchored verbal evasion scoring onto short edited monologues without an audible interviewer question dropped AUROC to ${mono(number(lead?.auroc_calibrated))} (${mono('0.546')} on clips ≥10s vs ${mono('0.448')} on clips &lt;10s; ${mono(percent(lead?.cue_grounding_rate))} grounded), while direct <code>Convincing</code>-style flags hit ${mono('69.2%')} precision (${mono(diag.convincing_lies)} lies / ${mono(diag.convincing_truths)} truths) and 5s clusters fired on ${mono(diag.lies_with_cluster)}/30 lies vs ${mono(diag.truths_with_cluster)}/23 truths. This proves empirically why Glass House gates TBA 5-second scoring strictly on real Q→A stimulus turns and falls back to direct audiovisual baseline scoring (${mono('0.615')} AUROC) on questionless monologues.</p>
    ${table(['Contender', 'Raw AUROC', 'Cal AUROC', 'ECE', 'Brier skill', 'Grounding', 'CA S04 Raw', 'AU S03 Raw'],
      data.contenders.map(r => [
        escapeHTML(r.display_name || r.contender_id),
        mono(number(r.auroc_raw)),
        mono(number(r.auroc_calibrated)),
        mono(number(r.ece)),
        mono(signed(r.brier_skill)),
        r.cue_grounding_rate != null ? mono(percent(r.cue_grounding_rate)) : '—',
        mono(number(r.canada_s04_raw_auroc)),
        mono(number(r.australia_s03_raw_auroc)),
      ]))}
  </section>`;
}

function archive(lb) {
  const triplet = lb.within_subject_triplet_probe;
  const duration = Object.entries(lb.stratified_duration_breakdown || {});
  const diagnostics = Object.entries(lb.cross_dataset_diagnostics || {});
  if (!(lb.contenders?.length || triplet || diagnostics.length || duration.length)) return '';
  return `<details class="block"><summary>v1 ${escapeHTML(lb.n_clips)}-clip archive, Move-37 triplet probe &amp; leave-one-dataset-out diagnostics</summary>
    <h2>v1 archive</h2><p>${mono(lb.n_uncontaminated)} of ${mono(lb.n_clips)} clips included after exclusions.</p>
    ${leaderboard(lb)}
    ${table(['Contender', 'Clips ≥8s', 'AUROC ≥8s', 'Clips under 8s', 'AUROC under 8s', 'Abstain rate'],
      duration.map(([key, r]) => [label(key), mono(r.sustained_n), mono(number(r.sustained_ge_8s_auroc)),
        mono(r.short_isolated_n), mono(number(r.short_isolated_lt_8s_auroc)), mono(percent(r.abstain_rate))]))}
    ${triplet ? `<h2>Move-37 triplet probe</h2>
      <p>The model picked the deceptive clip for ${mono(triplet.top1_correct)} of ${mono(triplet.n_speakers)} speakers
      across ${mono(triplet.n_clips)} clips. Accuracy was ${mono(percent(triplet.top1_accuracy))} against ${mono(percent(triplet.random_chance))} by chance.
      Comparative AUROC was ${mono(number(triplet.comparative_auroc))}.</p>` : ''}
    <h2>Leave-one-dataset-out diagnostics</h2>
    ${diagnostics.map(([key, r]) => `<h3>${label(key)}</h3>
      <p>AUROC ${mono(number(auroc(r)))} · ECE ${mono(number(r.ece_uncontaminated))} · Brier skill ${mono(signed(r.brier_skill_score))}</p>
      ${table(['Held-out dataset', 'AUROC'], Object.entries(r.auroc_by_dataset || {}).map(([dataset, score]) =>
        [label(dataset), mono(number(score))]))}`).join('') || '<p>No diagnostics available.</p>'}
  </details>`;
}

async function loadBenchmark() {
  const target = $('benchmark');
  if ($('plot')) return;
  target.textContent = 'Loading benchmark…';
  try {
    const lb = await api('leaderboard');
    const cohort = lb.v2_flagship_120;
    target.innerHTML = (wave3CivicV5(lb.wave3_civic_corporate) || '<h1>Benchmark &amp; Gate</h1>')
      + (cohort ? primary(cohort) : '<p>No paired benchmark available.</p>')
      + tbaV4(lb.v4_tba_cluster)
      + neutralV3(lb.v3_neutral_baseline)
      + extended(lb.post_cutoff_extended) + archive(lb);
    if (cohort) {
      const rows = cohort.contenders.filter(r => finite(auroc(r)));
      rows.sort((a, b) => Number(b.contender_id === flagship) - Number(a.contender_id === flagship));
      watch('plot', width => drawComparison(rows, width));
    }
  } catch (error) {
    retry('benchmark', error, loadBenchmark, 'Reload benchmark');
  }
}

loadBenchmark();
init();
