(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const all = selector => [...document.querySelectorAll(selector)];
  const tape = $("tape");
  const prior = $("prior");
  const deck = $("deck");
  const scrub = $("scrub");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const form = $("upload-form");
  const fields = form.elements;
  const jobsPath = "/api/analyze/jobs";
  const authPath = "/api/auth/";
  const tabVideos = new WeakMap();
  // Opening questions and caption changes timed to the four archive recordings.
  const editorial = new Map([
    ["James Clapper", {
      headline: "Does the NSA collect our data?",
      question: "Does the NSA collect any type of data at all on millions or hundreds of millions of Americans?",
      venue: "Senate Intelligence Committee", format: "Senate hearing",
      captions: [
        [0, "Sen. Wyden: …what a dossier is in this context."],
        [3.2, "Sen. Wyden: So what I wanted to see is if you could give me a yes or no answer"],
        [7.2, "Sen. Wyden: to the question, does the NSA collect any type of data at all"],
        [13.1, "Sen. Wyden: on millions or hundreds of millions of Americans?"],
        [17.82, "Clapper: No, sir."], [19.69, "Sen. Wyden: It does not?"], [22.13, "Clapper: Not wittingly."],
        [24, "Clapper: There are cases where they could inadvertently, perhaps, collect,"],
        [29.5, "Clapper: but not, not wittingly."], [31.54, "Sen. Wyden: All right."]
      ]
    }],
    ["Tobacco company executives", {
      headline: "Is nicotine not addictive?",
      question: "Do you believe nicotine is not addictive?",
      venue: "House Subcommittee on Health and the Environment", format: "House hearing",
      captions: [
        [0, "Rep. Wyden: …ask you first, and I’d like to just go down the row,"],
        [3.1, "Rep. Wyden: whether each of you believes that nicotine is not addictive."],
        [7.2, "Rep. Wyden: I heard virtually all of you touch on it. And just yes or no,"],
        [10.7, "Rep. Wyden: do you believe nicotine is not addictive?"],
        [13.22, "Campbell (Philip Morris): I believe nicotine is not addictive, yes."], [15.19, "Rep. Wyden: Mr. Johnston."],
        [16.76, "Johnston (R.J. Reynolds): Congressman, cigarettes and nicotine clearly do not meet"],
        [21.6, "Johnston: the classic definitions of addiction. There is no intoxication…"],
        [24.85, "Rep. Wyden: All right. We’ll take that as a no. And again, time is short."],
        [28.3, "Rep. Wyden: If you could just… I think each of you believe nicotine is not addictive."],
        [31.6, "Rep. Wyden: We just would like to have this for the record."],
        [34.47, "Taddeo (U.S. Tobacco): I don’t believe that nicotine or our products are addictive."],
        [37.3, "Rep. Wyden: All right."], [38.79, "Tisch (Lorillard): I believe nicotine is not addictive."],
        [42.18, "Horrigan (Liggett): I believe nicotine is not addictive."],
        [45.8, "Sandefur (Brown & Williamson): I believe that nicotine is not addictive."],
        [49.29, "Donald Johnston (American Tobacco): And I too believe that nicotine is not addictive."], [51.94, "Rep. Wyden: All right."]
      ]
    }],
    ["Elizabeth Holmes", {
      headline: "How many tests can Edison run?",
      question: "How many tests can your device Edison do? The Wall Street Journal says it can only do 15 out of 240.",
      venue: "Theranos CEO on CNBC’s Mad Money", format: "CEO interview", still: 9.8,
      captions: [
        [0, "Jim Cramer: Well, how many tests can your device Edison do?"],
        [3, "Jim Cramer: The Wall Street Journal says it can only do 15 out of 240."],
        [8.84, "Holmes: Yeah, so we had communicated to The Wall Street Journal that"],
        [11.38, "Holmes: we have submitted over 130 pre-submissions to FDA"],
        [14.8, "Holmes: with tests running on our proprietary devices,"],
        [17.8, "Holmes: and have been taking those through the FDA submission process."],
        [21.93, "Holmes: Every test that we offer in our laboratory can run on our proprietary devices."],
        [27.2, "Holmes: We bring tests up on our proprietary devices based on the frequency with which they’re run."],
        [32.6, "Holmes: So at any given point in time, we’re running the tests that are most commonly ordered."],
        [37.7, "Holmes: And we’ve also done a lot of…"]
      ]
    }],
    ["Sam Bankman-Fried", {
      headline: "Were FTX funds sent to Alameda?",
      question: "Caroline Ellison says you knew that FTX funds were being funneled to Alameda. Did you know that?",
      venue: "Former FTX CEO on Good Morning America", format: "CEO interview",
      captions: [
        [0, "Stephanopoulos: I do want to move on, but just, just finally on this. — Yep."],
        [2.4, "Stephanopoulos: This is really a yes or no question. — Yep."],
        [5.55, "Stephanopoulos: Caroline Ellison says you knew that FTX funds were being funneled to Alameda."],
        [10.9, "Stephanopoulos: Did you know that?"],
        [12.22, "Bankman-Fried: I knew that there is an open margin position there, and that involved a dollar borrow."],
        [15.12, "Stephanopoulos: I know, but that’s not what I’m asking."],
        [17.1, "Stephanopoulos: If she’s in court and you’re in court and she’s under oath… — Yep."],
        [21.2, "Stephanopoulos: And you’re asked, did you know that these funds were being funneled to Alameda?"],
        [26.4, "Stephanopoulos: What is your answer?"], [28.4, "[Silence]"],
        [32.89, "Bankman-Fried: I did not know that there is any improper, uh, use of customer funds."],
        [38.44, "Stephanopoulos: You also took out a one billion…"]
      ]
    }]
  ]);

  let samples = [];
  let selected, featured, read, card, auth;
  let replayEnd = null;
  let clipRequest, authBusy = false;
  let markers = [];

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function button(text, action, className) {
    const node = el("button", text, className);
    node.type = "button";
    node.addEventListener("click", action);
    return node;
  }

  function url(value, local = false) {
    if (typeof value !== "string" || !value.trim()) return null;
    try {
      const parsed = new URL(value, location.origin);
      if (parsed.username || parsed.password) return null;
      if (parsed.origin === location.origin && /^https?:$/.test(parsed.protocol)) return parsed;
      if (!local && parsed.protocol === "https:") return parsed;
    } catch {
      return null;
    }
    return null;
  }

  const mediaPaths = {
    video: /^\/(?:api\/video\/[^/]+|media\/.+\.mp4)$/i,
    image: /^\/(?:api\/artifact|media\/.+\.(?:jpe?g|png|webp))$/i,
    card: /^\/(?:api\/clips\/[^/]+\/receipt-card\.png|media\/.+\.png)$/i
  };

  function mediaUrl(value, kind) {
    const source = url(value, true);
    return source && mediaPaths[kind].test(source.pathname) ? source.href : null;
  }

  function citation(text, href) {
    const link = url(href);
    if (!link) return el("span", text);
    const node = el("a", text);
    node.href = link.href;
    node.rel = "noopener noreferrer";
    node.target = "_blank";
    return node;
  }

  function initial(name) {
    try {
      return JSON.parse($("initial-" + name)?.textContent || "null");
    } catch {
      return null;
    }
  }

  async function api(path, options = {}) {
    const response = await fetch(path, { cache: "no-store", ...options });
    const data = await response.json().catch(() => null);
    if (!response.ok || data == null) {
      const error = new Error("Request failed");
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function post(path, body) {
    return api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });
  }

  function time(seconds, precise = false) {
    const n = Math.max(0, Math.round((Number(seconds) || 0) * 100));
    const label = Math.floor(n / 6000) + ":" + String(Math.floor(n / 100) % 60).padStart(2, "0");
    return precise ? label + "." + String(n % 100).padStart(2, "0") : label;
  }

  function show(id, visible) {
    $(id).hidden = !visible;
  }

  function moveTo(id) {
    const target = $(id);
    target.scrollIntoView({ block: "start" });
    target.focus({ preventScroll: true });
  }

  let transition;
  function crossfade(region, change) {
    transition?.skipTransition();
    if (reduced.matches || !document.startViewTransition) {
      transition = null;
      delete document.documentElement.dataset.swap;
      change();
      if (!reduced.matches) $(region).animate?.([{ opacity: .4 }, { opacity: 1 }],
        { duration: 240, easing: "cubic-bezier(0.22, 1, 0.36, 1)" });
      return;
    }
    document.documentElement.dataset.swap = region;
    const swap = document.startViewTransition(() => {
      if (transition === swap) change();
    });
    transition = swap;
    // Superseding an in-flight transition can reject ready before the next paint.
    swap.ready.then(() => swap.finished, () => swap.updateCallbackDone).then(() => {
      if (transition !== swap) return;
      transition = null;
      delete document.documentElement.dataset.swap;
    });
  }

  function dialogOpen(id) {
    const dialog = $(id);
    if (!dialog.open) {
      stopPreview(true);
      tape.pause();
      prior.pause();
      dialog.showModal();
      dialog.scrollTop = 0;
    }
    if (id === "library") loadJobs();
    if (id === "receipt") previewCard();
  }

  for (const dialog of all("dialog")) {
    const close = button("×", () => dialog.close(), "dismiss");
    close.setAttribute("aria-label", "Close");
    dialog.prepend(close);
    dialog.addEventListener("click", event => {
      if (event.target !== dialog) return;
      const r = dialog.getBoundingClientRect();
      if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
    });
  }
  for (const opener of all("[data-open]")) {
    opener.onclick = () => {
      $("navigation").close();
      $("about").close();
      dialogOpen(opener.dataset.open);
    };
  }
  $("navigation").querySelector("a").onclick = () => $("navigation").close();

  function claimTime(story) {
    return story.receipt_audits?.[0]?.video_start_s ?? story.five_second_clusters?.[0]?.stimulus_t0 ?? 0;
  }

  // Only one silent preview owns a decoder. Keep the still in place under it.
  let preview, releaseTimer;
  function releasePreview() {
    clearTimeout(releaseTimer);
    if (!preview) return;
    preview.removeAttribute("src");
    preview.load();
    preview.remove();
    preview = null;
  }

  function stopPreview(immediate = false) {
    if (!preview) return;
    preview.onloadedmetadata = preview.onplaying = preview.onseeked = null;
    preview.ontimeupdate = preview.onended = preview.onerror = null;
    preview.pause();
    const visible = preview.classList.contains("live");
    preview.classList.remove("live");
    if (immediate || reduced.matches || !visible) releasePreview();
    else releaseTimer = setTimeout(releasePreview, 260);
  }

  function previewOn(target, sample, large = false) {
    function start(event) {
      if (event.pointerType === "touch" || reduced.matches || document.hidden || document.querySelector("dialog[open]")) return;
      if (event.type === "focus" && !focusTarget.matches(":focus-visible")) return;
      const item = large ? featured : sample;
      const frame = target.querySelector(".frame");
      if (!item || !frame || (frame.contains(preview) && !preview.paused)) return;
      stopPreview(true);
      const video = el("video", null, "preview");
      preview = video;
      video.preload = "none";
      video.defaultMuted = video.muted = true;
      video.playsInline = true;
      video.tabIndex = -1;
      video.disablePictureInPicture = true;
      const at = claimTime(item.consumer_read);
      const failed = () => {
        if (preview === video) stopPreview(true);
      };
      video.onerror = failed;
      video.onloadedmetadata = () => {
        if (video.currentTime < at) video.currentTime = at;
      };
      video.onplaying = video.onseeked = video.ontimeupdate = video.onended = () => {
        if (!video.paused && !video.seeking && video.currentTime >= at - .01) video.classList.add("live");
        if (video.ended || video.currentTime >= at + 5) {
          video.currentTime = at;
          if (video.paused) video.play().catch(failed);
        }
      };
      frame.append(video);
      video.src = videoPath(item);
      video.currentTime = at;
      video.defaultPlaybackRate = video.playbackRate = large ? 0.85 : 1;
      video.play().catch(failed);
    }
    function stop() {
      if (target.contains(preview)) stopPreview();
    }
    const focusTarget = large ? $("watch") : target;
    target.addEventListener("pointerenter", start);
    if (large) focusTarget.addEventListener("pointerenter", start);
    target.addEventListener("pointerleave", stop);
    target.addEventListener("pointercancel", stop);
    focusTarget.addEventListener("focus", start);
    focusTarget.addEventListener("blur", stop);
  }
  previewOn($("cover"), null, true);
  reduced.addEventListener("change", () => {
    if (reduced.matches) {
      transition?.skipTransition();
      stopPreview(true);
    }
  });
  window.addEventListener("pagehide", () => stopPreview(true));
  window.addEventListener("blur", () => stopPreview(true));

  function artwork(sample, large = false) {
    const story = sample.consumer_read;
    const source = mediaUrl(story.moments?.find(m => m.crop_url)?.crop_url
      || story.five_second_clusters?.find(c => c.crop_url)?.crop_url, "image");
    const frame = el("div", null, "frame");
    frame.setAttribute("aria-hidden", "true");
    function fromVideo() {
      const still = el("video");
      still.muted = true;
      still.playsInline = true;
      still.preload = "metadata";
      still.tabIndex = -1;
      const at = editorial.get(story.speaker)?.still ?? story.receipt_audits?.[0]?.video_start_s ?? 0.1;
      still.src = videoPath(sample) + "#t=" + Number(at);
      still.onerror = () => still.remove();
      frame.querySelector("img")?.remove();
      frame.prepend(still);
    }
    if (source) {
      const image = el("img");
      image.alt = "";
      image.fetchPriority = large ? "high" : "auto";
      image.onerror = fromVideo;
      image.src = source;
      frame.append(image);
    } else fromVideo();
    return frame;
  }

  function videoPath(sample) {
    return tabVideos.get(sample) || mediaUrl(sample.video_url, "video") || "/api/video/" + encodeURIComponent(sample.clip_id);
  }

  function archive(items) {
    samples = items.filter(item => item?.consumer_read && item.clip_id);
    $("cases").replaceChildren();
    show("archive", samples.length);
    if (!samples.length) {
      unavailable("No public cases are available on this server.");
      return;
    }
    $("collection").textContent = samples.every(item => item.is_historical_showcase)
      ? "Historical Public Record" : "Example videos";
    for (const [index, item] of samples.entries()) {
      const name = item.speaker || item.title;
      const meta = editorial.get(name);
      const pick = button(null, () => switchCase(item, true), "case");
      pick.dataset.id = item.clip_id;
      if (index < 4) pick.setAttribute("aria-keyshortcuts", String(index + 1));
      const label = el("span");
      label.append(el("strong", name), el("span", [meta?.format, item.event_date?.slice(0, 4)].filter(Boolean).join(" · ")));
      pick.append(artwork(item), label);
      previewOn(pick, item);
      $("cases").append(pick);
    }
    if (!selected?.job_id) select(samples[0]);
  }

  function unavailable(message) {
    show("archive", false);
    show("intro", false);
    show("availability", true);
    $("availability").replaceChildren(el("h1", "Check a video against the public record."),
      el("p", message), button("Try again", loadSamples, "outline"));
  }

  async function loadSamples() {
    $("availability").textContent = "Loading cases…";
    try {
      archive(await api("/api/samples"));
    } catch {
      unavailable("Cases couldn’t load. Check your connection and try again.");
    }
  }

  function switchCase(item, toCover) {
    stopPreview(true);
    if (toCover) moveTo("top");
    else if (!document.fullscreenElement) moveTo("case-title");
    if (selected !== item || transition) crossfade("cover", () => select(item));
  }

  function storyFor(item) {
    return item.is_historical_showcase && editorial.get(item.speaker || item.consumer_read.speaker);
  }

  function verifiedCount() {
    const verified = (read.receipt_audits || []).filter(a => a.citation_verified && a.citation);
    return new Set(verified.map(a => a.url || a.citation)).size;
  }

  const findings = new Map([
    ["CONFLICTS WITH RECORD", "Conflicts with record"],
    ["DODGED QUESTION", "Dodged question"],
    ["MATCHES RECORD", "Matches record"],
    ["NEEDS RECEIPT", "Needs receipt"]
  ]);

  let copyTimer;
  function ledger() {
    const count = verifiedCount();
    $("verdict").textContent = card?.verdict_stamp || "NEEDS RECEIPT";
    $("record-count").textContent = count + " verified record" + (count === 1 ? "" : "s");
    $("asked").textContent = storyFor(selected)?.question || selected.question_context || "";
    show("asked", $("asked").textContent);
    const hash = card?.repro_hash;
    clearTimeout(copyTimer);
    $("copy-state").textContent = "";
    $("digest").textContent = hash ? "Receipt SHA-256 " + hash.slice(0, 8) + "…" + hash.slice(-4) : "";
    show("fingerprint", /^[a-f0-9]{64}$/i.test(hash));
    $("fingerprint").title = "Copy receipt SHA-256 · " + (hash || "");
  }

  $("fingerprint").onclick = async () => {
    const hash = card?.repro_hash;
    const { signal } = clipRequest;
    const status = $("copy-state");
    try {
      await navigator.clipboard.writeText(hash);
      if (signal.aborted) return;
      clearTimeout(copyTimer);
      status.textContent = "SHA-256 copied";
      copyTimer = setTimeout(() => { status.textContent = ""; }, 2000);
    } catch {
      if (signal.aborted) return;
      status.replaceChildren("Select and copy the SHA-256 ", el("code", hash));
    }
  };

  function cover(item) {
    featured = item;
    const name = item.speaker || item.title || read.speaker;
    const meta = storyFor(item);
    const headline = meta?.headline || item.question_context || item.title || item.filename;
    const q = $("question");
    q.textContent = headline;
    if (headline.endsWith("?")) {
      q.textContent = headline.slice(0, -1);
      q.append(el("span", "?"));
    }
    $("speaker").textContent = name || item.filename;
    $("where").textContent = [meta?.venue || item.event_title, item.event_date?.slice(0, 4)].filter(Boolean).join(", ");
    $("length").textContent = time(item.duration_seconds);
    const result = findings.get(card?.verdict_stamp);
    const count = verifiedCount();
    $("cover-verdict").textContent = result ? result + " · " + count + " verified record" + (count === 1 ? "" : "s") : "";
    show("cover-verdict", result);
    $("portrait").replaceChildren(artwork(item, true));
    $("portrait").dataset.subject = name;
    show("intro", true);
    show("availability", false);
    for (const b of $("cases").children) b.setAttribute("aria-pressed", String(b.dataset.id === item.clip_id));
  }

  function clipPath() {
    return "/api/clips/" + encodeURIComponent(selected.clip_id);
  }

  function select(item) {
    stopPreview(true);
    clipRequest?.abort();
    clipRequest = new AbortController();
    const { signal } = clipRequest;
    selected = item;
    read = item.consumer_read;
    card = read.receipt_card;
    replayEnd = null;
    tape.pause();
    prior.pause();
    tape.removeAttribute("poster");
    const poster = mediaUrl(read.moments?.find(m => m.crop_url)?.crop_url, "image");
    if (poster) tape.poster = poster;
    tape.preload = tabVideos.has(item) ? "metadata" : "none";
    tape.src = videoPath(item);
    tape.playbackRate = 1;
    setTransport();
    updateControls();
    ledger();
    show("media-error", false);
    const previous = mediaUrl(item.prior_video_url, "video");
    if (previous) prior.src = previous;
    else if (item.prior_filename) prior.src = videoPath(item) + "_prior";
    else {
      prior.removeAttribute("src");
      prior.load();
    }
    show("earlier", false);
    document.querySelector('[data-view="compare"]').hidden = !prior.hasAttribute("src") && !read.then_vs_now_pairs?.length;
    $("case-title").textContent = item.speaker || item.filename || item.title;
    $("context").textContent = item.job_id
      ? read.speaker || ""
      : [read.event_title, read.event_date].filter(Boolean).join(" · ");
    $("caution").textContent = [read.holdback_reason, item.diagnostic].filter(Boolean).join(" ");
    show("caution", $("caution").textContent);
    $("source-status").textContent = "";
    $("original").removeAttribute("href");
    show("original", false);
    const png = tabVideos.has(item) ? item.receipt_card_png
      : mediaUrl(item.receipt_card_png_url, "card") || clipPath() + "/receipt-card.png";
    for (const id of ["save", "save-preview"]) {
      $(id).href = png;
      $(id).download = "glass-house-" + item.clip_id + ".png";
    }
    $("preview").replaceChildren();
    show("work", true);
    setDuration(item.duration_seconds);
    if (!item.job_id) cover(item);
    else for (const b of $("cases").children) b.setAttribute("aria-pressed", "false");
    display("records");
    if (tabVideos.has(item)) return;
    api(clipPath(), { signal }).then(detail => {
      if (signal.aborted) return;
      const source = url(detail.clip?.source_url);
      if (source && !item.job_id) {
        $("original").href = source.href;
        show("original", true);
      }
      if (!item.duration_seconds && detail.clip?.duration_seconds) {
        item.duration_seconds = detail.clip.duration_seconds;
        if (!duration) setDuration(item.duration_seconds);
      }
    }).catch(() => {
      if (!signal.aborted) $("source-status").textContent = "Extra video details couldn’t load.";
    });
  }

  function enterWork(play) {
    stopPreview(true);
    if (selected !== featured) select(featured);
    else if (!play) display("records");
    moveTo("case-title");
    if (play) {
      tape.muted = false;
      if (!tape.volume) tape.volume = 1;
      jump(0);
    }
  }
  $("watch").onclick = () => enterWork(true);
  $("examine").onclick = () => enterWork(false);

  let duration = 0;
  // Widen nearby touch targets away from each other, leaving the ink on the exact frame.
  function positionTargets(lane) {
    const size = lane.clientHeight;
    if (!size) return;
    const marks = [...lane.children].map(mark => ({
      button: mark.firstElementChild, start: mark.offsetLeft, center: mark.offsetLeft + mark.offsetWidth / 2,
      width: Math.max(size, mark.offsetWidth)
    })).sort((a, b) => a.center - b.center);
    const limit = lane.clientWidth;
    let edge = 0;
    marks.forEach(({ button, start, center, width }, i) => {
      const next = marks[i + 1];
      const right = next ? Math.min(next.start, (center + next.center) / 2) : limit;
      const left = Math.min(limit - width, Math.max(edge, Math.min(center - width / 2, right - width)));
      button.style.left = left - start + width / 2 + "px";
      edge = left + width;
    });
  }
  const railSize = new ResizeObserver(entries => {
    for (const entry of entries) positionTargets(entry.target);
  });
  railSize.observe($("windows"));
  railSize.observe($("claims"));

  function annotate(lane, start, end, label, kind) {
    if (!Number.isFinite(start) || start < 0 || start >= duration) return;
    const mark = el("span", null, "mark " + kind);
    mark.style.left = 100 * start / duration + "%";
    if (end != null) mark.style.width = 100 * (Math.min(end, duration) - start) / duration + "%";
    const tip = $("marker-tip");
    const text = time(start, true) + " · " + label;
    const link = button(null, () => {
      tip.hidden = true;
      jump(start, end);
    });
    link.setAttribute("aria-label", "Play " + text);
    link.onpointerenter = link.onfocus = () => {
      const mid = end != null ? (start + Math.min(end, duration)) / 2 : start;
      tip.style.left = Math.min(78, Math.max(22, 100 * mid / duration)) + "%";
      tip.textContent = text;
      tip.hidden = false;
    };
    link.onpointerleave = link.onblur = () => { tip.hidden = true; };
    mark.append(link);
    $(lane).append(mark);
  }

  function setDuration(seconds) {
    duration = Number.isFinite(seconds) && seconds > 0 ? Math.round(seconds * 100) / 100 : 0;
    scrub.disabled = !duration;
    scrub.max = duration;
    $("duration").textContent = duration ? time(duration, true) : "–:––";
    $("windows").replaceChildren();
    $("claims").replaceChildren();
    show("marker-tip", false);
    if (!duration) return;
    for (const window of read.five_second_clusters || []) {
      annotate("windows", window.stimulus_t0, window.window_end, "First 5 seconds · " + window.trigger_summary, "bracket");
    }
    for (const audit of read.receipt_audits || []) {
      const label = audit.verdict_label + " · “" + audit.claim_text + "”";
      annotate("claims", audit.video_start_s, null, label, audit.verdict === "contradicts" ? "conflict" : "claim");
    }
    positionTargets($("windows"));
    positionTargets($("claims"));
  }

  function seek(seconds) {
    replayEnd = null;
    if (!tape.readyState) tape.preload = "metadata";
    tape.currentTime = Math.min(duration || Infinity, Math.max(0, seconds));
    sync();
  }

  function play(player) {
    const { signal } = clipRequest;
    player.play().catch(error => {
      if (signal.aborted || error.name === "AbortError") return;
      if (player === tape) setTransport(false);
      $("source-status").textContent = "Try the play button on the video.";
    });
    const area = player === tape ? deck : player;
    const rect = area.getBoundingClientRect();
    if (!document.fullscreenElement && (rect.top < 0 || rect.bottom > innerHeight)) {
      area.scrollIntoView({ block: "center" });
    }
  }

  function jump(start, end = null, player = tape) {
    if (!player.hasAttribute("src")) return;
    if (player === tape) {
      prior.pause();
      replayEnd = end;
    } else tape.pause();
    player.currentTime = Math.max(0, Number(start) || 0);
    play(player);
  }

  function togglePlayback() {
    if (tape.paused) play(tape);
    else tape.pause();
  }

  function timed(label, start, end, player = tape) {
    const link = button("", () => jump(start, null, player), "timed");
    link.append(el("span", time(start, true), "stamp"), el("span", label));
    markers.push({ link, start, end, player });
    return link;
  }

  function sync() {
    if (!selected) return;
    if (replayEnd != null && tape.currentTime >= replayEnd) {
      tape.pause();
      tape.currentTime = replayEnd;
      replayEnd = null;
    }
    for (const m of markers) {
      const now = m.player.currentTime;
      m.link.classList.toggle("current", now >= m.start && now < (m.end ?? m.start + 2));
    }
    const t = tape.currentTime;
    const clock = time(t, true);
    if ($("elapsed").textContent !== clock) $("elapsed").textContent = clock;
    scrub.value = t;
    scrub.setAttribute("aria-valuetext", clock + " of " + $("duration").textContent);
    $("played").style.width = (duration ? Math.min(100, 100 * t / duration) : 0) + "%";
    const caption = storyFor(selected)?.captions?.findLast(([start]) => t >= start)?.[1]
      || read.moments?.find(m => t >= m.start_sec && t < m.end_sec)?.detail
      || read.qa_turns?.findLast(turn => t >= turn.start_s && t < turn.end_s)?.text_summary || "";
    if ($("sync").textContent !== caption) {
      $("sync").textContent = caption;
      $("sync").scrollTop = 0;
    }
    if ($("window-range")) $("window-range").value = t;
  }
  // Native timeupdate can skip an entire brief expression between ticks.
  let animation;
  function track() {
    sync();
    if (!tape.paused || !prior.paused) animation = requestAnimationFrame(track);
  }
  for (const player of [tape, prior]) {
    player.ontimeupdate = player.onseeked = sync;
    player.onplay = () => {
      stopPreview(true);
      (player === tape ? prior : tape).pause();
      updateControls();
      cancelAnimationFrame(animation);
      track();
    };
  }
  function icon(id, symbol, label) {
    const control = $(id);
    control.querySelector("use").setAttribute("href", "#" + symbol);
    control.setAttribute("aria-label", label);
    control.title = label;
  }

  function updateControls() {
    const muted = tape.muted || !tape.volume;
    const full = document.fullscreenElement === deck;
    icon("toggle", tape.paused ? "play" : "pause", tape.paused ? "Play" : "Pause");
    icon("mute", muted ? "silent" : "sound", muted ? "Unmute" : "Mute");
    icon("fullscreen", full ? "shrink" : "expand", full ? "Exit fullscreen" : "Enter fullscreen");
    $("speed").textContent = tape.playbackRate + "×";
    $("speed").title = "Change playback speed";
    $("speed").setAttribute("aria-label", "Change playback speed, currently " + tape.playbackRate + "×");
  }

  function setTransport(enhance = true) {
    const custom = enhance && Boolean(tape.canPlayType("video/mp4")) && scrub.type === "range";
    tape.controls = !custom;
    tape.onclick = custom ? togglePlayback : null;
    show("transport", custom);
    show("sync", !custom || $("captions").getAttribute("aria-pressed") === "true");
  }

  tape.ondurationchange = () => {
    if (selected && Number.isFinite(tape.duration) && tape.duration > 0 && Math.round(tape.duration * 100) / 100 !== duration) {
      setDuration(tape.duration);
      sync();
    }
  };
  tape.onpause = tape.onended = tape.onvolumechange = tape.onratechange = updateControls;
  tape.onerror = () => show("media-error", tape.hasAttribute("src"));
  prior.onerror = () => {
    if (prior.hasAttribute("src")) $("source-status").textContent = "The earlier video couldn’t load.";
  };
  $("toggle").onclick = togglePlayback;
  scrub.oninput = () => seek(scrub.valueAsNumber);
  $("replay").onclick = () => jump(claimTime(read));
  $("speed").onclick = () => {
    const rates = [0.5, 0.75, 1, 1.25];
    tape.playbackRate = rates[(rates.indexOf(tape.playbackRate) + 1) % rates.length];
  };
  $("mute").onclick = () => {
    tape.muted = !tape.muted && tape.volume > 0;
    if (!tape.volume) tape.volume = 1;
  };
  $("captions").onclick = () => {
    $("sync").hidden = !$("sync").hidden;
    $("captions").setAttribute("aria-pressed", String(!$("sync").hidden));
  };
  document.addEventListener("fullscreenchange", updateControls);
  $("fullscreen").onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else if (deck.requestFullscreen) await deck.requestFullscreen();
      else tape.webkitEnterFullscreen();
    } catch {
      $("source-status").textContent = "Fullscreen isn’t available here.";
    }
  };
  show("fullscreen", deck.requestFullscreen || tape.webkitEnterFullscreen);

  document.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.isComposing || event.ctrlKey || event.altKey || event.metaKey
      || document.querySelector("dialog[open]") || event.target.isContentEditable
      || event.target.closest?.("input, textarea, select, dialog, video[controls]")) return;
    const key = event.key.toLowerCase();
    if (key === "escape") show("marker-tip", false);
    if (key === " " && event.target.closest?.("button, summary, a[href]")) return;
    if (/^[1-4]$/.test(key)) {
      const item = samples[Number(key) - 1];
      if (item && !event.repeat) switchCase(item, $("work").getBoundingClientRect().top > innerHeight / 2);
      return;
    }
    if (!selected || ![" ", "k", "j", "l", "r"].includes(key)) return;
    event.preventDefault();
    if (key === "j" || key === "l") seek(tape.currentTime + (key === "l" ? 5 : -5));
    else if (!event.repeat) {
      if (key === "r") jump(claimTime(read));
      else togglePlayback();
    }
  });

  function paragraph(parent, title, text) {
    if (text) parent.append(el("h4", title), el("p", text));
  }

  function another(parent, reading = card?.benign_counter_read || read.could_be_nerves?.[0]) {
    const note = el("div", null, "alternative");
    paragraph(note, "Another reading", reading
      || "The surrounding conversation may clarify what the speaker meant.");
    parent.append(note);
  }

  function disclosure(title, expanded = false) {
    const box = el("details");
    box.open = expanded;
    box.append(el("summary", title));
    return box;
  }

  function records(panel) {
    const audits = read.receipt_audits || [];
    if (!audits.length) {
      panel.append(el("h3", "No claims matched to records"),
        el("p", read.directness_read?.detail || "Try adding a filing or a dated statement to check this answer."));
      another(panel);
    }
    for (const a of audits) {
      const section = el("article");
      const quote = "“" + a.claim_text + "”";
      section.append(Number.isFinite(a.video_start_s) ? timed(quote, a.video_start_s, a.video_end_s) : el("p", quote),
        el("h4", a.verdict_label, a.verdict === "contradicts" ? "finding conflict-label" : ""), el("p", a.explanation));
      if (a.citation_verified && a.citation) {
        const source = el("div", null, "source");
        source.append(citation(a.citation, a.url));
        section.append(source);
      }
      another(section, a.benign_reading || (a === audits[0] && card?.benign_counter_read) || "");
      panel.append(section);
    }
    if (read.known_receipts?.length) {
      const sources = disclosure("All records (" + read.known_receipts.length + ")");
      for (const r of read.known_receipts) {
        const entry = el("article");
        entry.append(citation(r.title || r.citation, r.url), el("p", r.citation, "hint"), el("p", r.excerpt));
        sources.append(entry);
      }
      panel.append(sources);
    }
    const follow = read.follow_up_questions?.[0]?.question;
    if (follow) {
      paragraph(panel, "What to ask next", follow);
      panel.append(button("Explore follow-ups", () => {
        moveTo("views");
        crossfade("findings", () => display("follow"));
      }, "text-link"));
    }
  }

  function moments(panel, index = 0) {
    const windows = read.five_second_clusters || [];
    const window = windows[index];
    const cues = read.moments || [];
    if (windows.length > 1) {
      const picker = el("div", null, "row");
      windows.forEach((w, i) => {
        const pick = button(time(w.stimulus_t0, true) + " – " + time(w.window_end, true), () => {
          display("moments", i);
          $("findings").querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
          jump(w.stimulus_t0, w.window_end);
        }, "pick");
        pick.setAttribute("aria-pressed", String(i === index));
        picker.append(pick);
      });
      panel.append(picker);
    }
    if (window) {
      panel.append(el("h3", window.trigger_summary));
      const slider = el("input");
      slider.type = "range";
      slider.id = "window-range";
      slider.min = window.stimulus_t0;
      slider.max = window.window_end;
      slider.step = "0.01";
      slider.setAttribute("aria-label", "Scrub the response in seconds");
      slider.oninput = () => {
        tape.pause();
        seek(slider.valueAsNumber);
      };
      const play = button("Play " + time(window.stimulus_t0, true) + " – " + time(window.window_end, true),
        () => jump(window.stimulus_t0, window.window_end), "outline");
      panel.append(slider, play);
      another(panel, window.benign_alternative || "");
    } else {
      panel.append(el("h3", "No five-second sequence was marked."));
      another(panel);
    }
    panel.append(el("p", "Timing and expression alone can’t tell you what someone intended.", "hint"));
    const extras = disclosure("Other moments");
    let inside = 0;
    for (const cue of cues) {
      const row = timed("", cue.start_sec, cue.end_sec);
      row.lastChild.append(el("strong", cue.channel_label), el("span", cue.detail));
      const crop = mediaUrl(cue.crop_url, "image");
      if (crop) {
        const photo = el("img");
        photo.loading = "lazy";
        photo.alt = "";
        photo.onerror = () => photo.remove();
        photo.src = crop;
        row.append(photo);
      }
      if (!window || (cue.start_sec >= window.stimulus_t0 && cue.start_sec < window.window_end)) {
        panel.append(row);
        inside++;
      } else extras.append(row);
    }
    if (window && !inside) panel.append(el("p", window.summary));
    if (extras.childElementCount > 1) panel.append(extras);
    if (read.qa_turns?.length) {
      const turns = disclosure("Full exchange by timestamp");
      for (const turn of read.qa_turns) turns.append(timed(turn.text_summary, turn.start_s, turn.end_s));
      panel.append(turns);
    }
  }

  function compare(panel) {
    if (!read.then_vs_now_pairs?.length) panel.append(el("p", "No paired statements were identified. You can play both recordings here."));
    for (const pair of read.then_vs_now_pairs || []) {
      const item = el("article");
      item.append(el("h3", pair.topic), el("h4", "Then"),
        prior.hasAttribute("src") ? timed(pair.prior_quote, pair.prior_timestamp_s, null, prior) : el("p", pair.prior_quote),
        el("h4", "Now"), timed(pair.current_quote, pair.current_timestamp_s), el("p", pair.explanation));
      another(item, pair.benign_reading || "");
      panel.append(item);
    }
  }

  function follow(panel) {
    for (const [i, q] of (read.follow_up_questions || []).entries()) {
      const details = disclosure(q.question, i === 0);
      details.append(el("p", q.why_it_works));
      paragraph(details, "A direct answer", q.straight_answer_looks_like);
      paragraph(details, "What would still leave a gap", q.evasive_answer_looks_like);
      panel.append(details);
    }
    another(panel, read.receipt_audits?.[0]?.benign_reading);
  }

  function display(next, index = 0) {
    markers = [];
    replayEnd = null;
    if (next !== "compare") prior.pause();
    show("earlier", next === "compare" && prior.hasAttribute("src"));
    $("work").classList.toggle("comparing", next === "compare");
    for (const b of all("[data-view]")) b.setAttribute("aria-pressed", String(b.dataset.view === next));
    const panel = $("findings");
    panel.replaceChildren();
    panel.className = next;
    ({ records, moments, compare, follow })[next](panel, index);
    sync();
  }
  for (const b of all("[data-view]")) {
    b.onclick = () => crossfade("findings", () => display(b.dataset.view));
  }

  async function previewCard() {
    const target = selected;
    const state = $("card-state");
    const panel = $("preview");
    panel.replaceChildren();
    state.textContent = "Loading receipt…";
    try {
      const { signal } = clipRequest;
      const data = tabVideos.has(target) ? target.consumer_read.receipt_card
        : await api(clipPath() + "/receipt-card", { signal });
      if (signal.aborted || target !== selected || !$("receipt").open) return;
      card = data;
      ledger();
      state.textContent = "1200 × 675 PNG";
      const image = el("img");
      image.src = $("save-preview").href;
      image.alt = "Receipt card for " + card.speaker;
      image.onerror = () => {
        image.remove();
        state.textContent = "The image couldn’t load. Try opening the card again.";
      };
      panel.replaceChildren(image);
      const summary = disclosure("Read the card as text");
      paragraph(summary, "On tape", card.quote_on_tape);
      paragraph(summary, "Finding", card.verdict_stamp);
      summary.append(citation(card.primary_citation, card.primary_url));
      paragraph(summary, "Another reading", card.benign_counter_read);
      paragraph(summary, "Follow-up", card.sharpest_follow_up);
      panel.append(summary, el("p", "SHA-256 of the evidence", "hint"), el("code", card.repro_hash));
    } catch (error) {
      if (error.name !== "AbortError") state.textContent = "The receipt couldn’t load. Close it and try again.";
    }
  }


  const methodNames = { api_key: "OpenAI API key", chatgpt_oauth: "ChatGPT", local_codex: "Local desktop" };
  const cloudMode = () => auth?.codex_available === false;
  const accountChanges = "BroadcastChannel" in window ? new BroadcastChannel("glass-house-account") : null;
  accountChanges?.addEventListener("message", () => {
    if (!cloudMode()) return;
    resetJobs();
    resetForm();
    refreshAuth("Your account changed in another tab. Check it before submitting again.");
  });

  function connected() {
    return auth?.mode === "api_key" || auth?.mode === "local_codex"
      || (auth?.mode === "chatgpt_oauth" && auth.plan_sharing_enabled && !auth.first_sign_in_confirmation_needed);
  }

  function accountChanged(next) {
    return ["mode", "api_key_masked", "email", "plan_sharing_enabled", "codex_available"].some(key => next?.[key] !== auth?.[key]);
  }

  function updateAuth(next, message = "", reset = false) {
    if (reset || (auth && accountChanged(next))) {
      resetJobs();
      if (next?.mode === "none") resetForm();
    }
    auth = next;
    const cloud = cloudMode();
    for (const node of all("[data-cloud]")) node.hidden = !cloud;
    for (const node of all("[data-local]")) node.hidden = cloud;
    for (const option of all("#source option[data-local]")) option.disabled = cloud;
    if ($("source").selectedOptions[0]?.disabled) {
      $("source").selectedIndex = 0;
      clearSearch();
    }
    fields.video.accept = cloud ? ".mp4,.webm" : fields.baseline_video.accept;
    for (const name of ["prior_video", "baseline_video", "analysis_mode"]) fields[name].disabled = cloud;
    if (cloud) {
      fields.speaker_label.maxLength = 160;
      fields.question_context.maxLength = fields.notes.maxLength = 4000;
      fields.public_record_query.maxLength = $("query").maxLength = 200;
    }
    const method = methodNames[auth?.mode];
    const welcome = auth?.first_sign_in_confirmation_needed;
    const limited = auth?.mode === "chatgpt_oauth" && !auth.plan_sharing_enabled;
    for (const name of all(".account-name")) name.textContent = method ? "Account" : "Sign in";
    $("identity").textContent = [method || "No account connected", auth?.email || auth?.api_key_masked].filter(Boolean).join(" · ");
    $("auth-note").textContent = welcome ? "Your ChatGPT plan will cover new video reviews. Each review counts toward your plan limits."
      : limited ? "You’re signed in, but your plan isn’t connected. Allow plan access in ChatGPT or use an API key." : message;
    $("account-method").textContent = connected() ? method : "Connect account";
    $("submit").textContent = connected() ? "Analyze video" : "Connect to analyze";
    show("confirm", welcome);
    show("methods", auth && !welcome);
    show("local", !cloud && auth?.local_codex_available && auth.mode !== "local_codex");
    show("oauth", !cloud && auth?.openai_oauth_available && (!method || limited || auth.mode !== "chatgpt_oauth"));
    show("oauth-note", !cloud && !auth?.openai_oauth_available && auth?.mode !== "chatgpt_oauth");
    show("key-form", auth?.mode !== "api_key");
    show("logout", method);
    const usage = url(auth?.manage_usage_url);
    show("usage", auth?.mode === "chatgpt_oauth" && usage);
    if (usage) $("usage").href = usage.href;
    show("refresh-auth", !auth);
  }

  let statusVersion = 0;
  async function refreshAuth(message) {
    if (authBusy) return;
    const version = ++statusVersion;
    try {
      const result = await api(authPath + "status");
      if (version !== statusVersion) return;
      const changed = accountChanged(result);
      updateAuth(result, message);
      if (changed && (connected() || $("library").open)) loadJobs();
    } catch {
      if (version === statusVersion) {
        // A connection error shouldn't discard unsaved reviews in this tab.
        updateAuth(cloudMode() ? auth : null, "We couldn’t check your account. Check your connection and try again.");
        show("refresh-auth", true);
      }
    }
  }

  async function authenticate(action, data) {
    if (authBusy) return;
    authBusy = true;
    statusVersion++;
    const controls = all("#account button:not(.dismiss)");
    controls.forEach(b => b.disabled = true);
    $("auth-note").textContent = "Connecting…";
    try {
      const result = await post(authPath + action, data);
      if (action === "openai/start") {
        const destination = url(result.authorize_url);
        if (destination?.origin !== "https://auth.openai.com" || destination.pathname !== "/api/accounts/authorize") {
          throw new Error("Invalid sign-in destination");
        }
        if ($("studio").open) {
          window.open(destination.href, "_blank", "noopener,noreferrer");
          $("auth-note").textContent = "Finish signing in in the new tab, then check your account here. Allow pop-ups if the tab didn’t open.";
          show("refresh-auth", true);
        } else location.assign(destination.href);
        return;
      }
      updateAuth(result, result.warning ? "Signed out here. Check the connection in your OpenAI account." :
        action === "logout" ? "You’re signed out." : "Your account is ready.", action !== "confirm-welcome");
      if (cloudMode()) accountChanges?.postMessage("changed");
      if ($("studio").open && connected()) $("account").close();
      if ($("library").open || connected()) loadJobs();
    } catch {
      $("auth-note").textContent = action === "api-key" ? "Check that you entered a complete OpenAI API key and try again."
        : "The account change couldn’t be confirmed. Check your connection and try again.";
      show("refresh-auth", true);
    } finally {
      controls.forEach(b => b.disabled = false);
      authBusy = false;
    }
  }

  $("account").addEventListener("close", () => $("key-form").reset());
  $("key-form").onsubmit = event => {
    event.preventDefault();
    const api_key = $("key").value.trim();
    $("key").value = "";
    authenticate("api-key", { api_key });
  };
  $("local").onclick = () => authenticate("use-local-codex");
  $("oauth").onclick = () => authenticate("openai/start");
  $("confirm").onclick = () => authenticate("confirm-welcome");
  $("logout").onclick = () => authenticate("logout");
  $("refresh-auth").onclick = async () => {
    await refreshAuth();
    if (connected() && $("studio").open) $("account").close();
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopPreview(true);
    if (!document.hidden && !$("inputs").disabled) refreshAuth();
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted) refreshAuth();
  });

  let lookupRequest;
  const queryLabels = {
    sec_edgar: "Company, ticker or CIK", usaspending_awards: "Award keyword",
    usaspending_agency: "Agency code (3 or 4 digits)", congress: "Bill title or number", fec: "Committee name"
  };
  function clearSearch() {
    lookupRequest?.abort();
    $("results").replaceChildren();
    $("lookup-state").textContent = "";
    $("lookup").disabled = false;
    $("query-label").textContent = queryLabels[$("source").value];
  }
  $("source").onchange = () => {
    $("query").value = "";
    clearSearch();
  };
  $("query").oninput = clearSearch;
  $("query").onkeydown = event => {
    if (event.key === "Enter") {
      event.preventDefault();
      $("lookup").click();
    }
  };
  const receipts = fields.receipts_text;
  function receiptError(value) {
    const lines = value.split(/\r?\n/).filter(line => line.trim());
    if (lines.length > 25) return "Keep up to 25 records, one per line.";
    if (lines.some(line => [...line].length > 1200)) return "Shorten each record to 1,200 characters or fewer.";
    return "";
  }

  function lookupResult(record) {
    const result = el("article");
    const source = url(record.url);
    const reference = [record.citation, source?.href].filter(Boolean).join(" ").replace(/\s+/g, " ").trim();
    const excerpt = String(record.excerpt || "").replace(/\s+/g, " ").trim();
    const space = 1200 - [...reference].length - 1;
    const shortened = [...excerpt].length > space;
    const included = shortened ? [...excerpt].slice(0, Math.max(0, space - 1)).join("").replace(/\s+\S*$/, "") + "…" : excerpt;
    const entry = [reference, included].join(" ").trim();
    const attach = button("Attach record", () => {
      const text = receipts.value.trim();
      if (text.split("\n").some(line => line.trim() === entry)) {
        $("lookup-state").textContent = "That record is already attached.";
        return;
      }
      const joined = [text, entry].filter(Boolean).join("\n\n");
      const error = receiptError(joined);
      if (error) {
        $("lookup-state").textContent = error + " You can paste a shorter excerpt below.";
        return;
      }
      receipts.value = joined;
      $("lookup-state").textContent = shortened ? "Record attached with a shortened excerpt. Review it below." : "Record attached. You can edit it below.";
      receipts.dispatchEvent(new Event("input"));
    }, "text-link");
    attach.dataset.entry = entry;
    result.append(citation(record.title || record.citation, record.url), el("p", excerpt));
    if (shortened) result.append(el("p", "The attached excerpt will be shortened to fit the record limit.", "hint"));
    result.append(attach);
    $("results").append(result);
  }
  function attached() {
    const lines = new Set(receipts.value.split("\n").map(s => s.trim()));
    for (const b of all("#results button")) {
      b.disabled = lines.has(b.dataset.entry);
      b.textContent = b.disabled ? "Attached" : "Attach record";
    }
  }
  receipts.oninput = attached;

  $("lookup").onclick = async () => {
    clearSearch();
    const source = $("source").value;
    const query = $("query").value.trim();
    const status = $("lookup-state");
    if (!query || (source === "usaspending_agency" && !/^\d{3,4}$/.test(query))) {
      status.textContent = query ? "Enter a three- or four-digit agency code." : "Enter a search term.";
      $("query").focus();
      return;
    }
    lookupRequest = new AbortController();
    const { signal } = lookupRequest;
    status.textContent = "Searching public records…";
    $("lookup").disabled = true;
    try {
      const result = await api("/api/receipts/lookup", {
        method: "POST", signal, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source, query, limit: 6 })
      });
      if (signal.aborted) return;
      for (const record of result.receipts) lookupResult(record);
      attached();
      status.textContent = result.diagnostic ? "This source is unavailable on this server. Try another source or paste the record below."
        : result.receipts.length ? "Choose a record to attach." : "No records found. Try a different search.";
    } catch {
      if (!signal.aborted) status.textContent = "Search failed. Try again or paste the record below.";
    } finally {
      if (!signal.aborted) $("lookup").disabled = false;
    }
  };
  fields.enable_public_records.onchange = () => show("automatic", fields.enable_public_records.checked);
  function resetForm() {
    form.reset();
    clearSearch();
    fields.enable_public_records.onchange();
    $("file-name").textContent = "Choose a video or drop it here";
    $("upload-state").textContent = "";
    for (const box of all("#studio details")) box.open = false;
  }
  fields.video.onchange = () => {
    $("file-name").textContent = fields.video.files[0]?.name || "Choose a video or drop it here";
  };

  // A browser that can't decode the clip can still send it for transcription.
  async function captureFrames(file) {
    const video = el("video");
    video.muted = video.playsInline = true;
    const source = URL.createObjectURL(file);
    let timer;
    const unavailable = new Promise(resolve => {
      video.onerror = () => resolve(false);
      timer = setTimeout(() => resolve(false), 5000);
    });
    const ready = event => Promise.race([unavailable, new Promise(resolve => {
      video.addEventListener(event, () => resolve(true), { once: true });
    })]);
    const frames = [];
    try {
      video.src = source;
      if (!await ready("loadedmetadata") || !Number.isFinite(video.duration) || video.duration <= 0
        || !video.videoWidth || !video.videoHeight) return frames;
      const canvas = el("canvas");
      const scale = Math.min(1, 384 / Math.max(video.videoWidth, video.videoHeight));
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      const context = canvas.getContext("2d");
      if (!context) return frames;
      for (const fraction of [1 / 6, 1 / 2, 5 / 6]) {
        video.currentTime = video.duration * fraction;
        if (!await ready("seeked")) break;
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        const frame = canvas.toDataURL("image/jpeg", 0.65);
        if (frame.startsWith("data:image/jpeg;base64,") && frame.length <= 32 * 1024) frames.push(frame);
      }
      return frames;
    } finally {
      clearTimeout(timer);
      video.removeAttribute("src");
      video.load();
      URL.revokeObjectURL(source);
    }
  }

  const trimVideo = "Trim your clip to 4 MB or less, or run the free app on your computer for larger videos.";

  form.onsubmit = async event => {
    event.preventDefault();
    if ($("inputs").disabled || authBusy) return;
    const status = $("upload-state");
    if (!connected()) {
      dialogOpen("account");
      return;
    }
    const data = new FormData(form);
    const cloud = cloudMode();
    const limit = (cloud ? 4 : 150) * 1024 * 1024;
    const format = cloud ? /\.(mp4|webm)$/i : /\.(mp4|mov|mkv|webm)$/i;
    for (const name of cloud ? ["video"] : ["video", "prior_video", "baseline_video"]) {
      const file = fields[name].files[0];
      if (!file && name !== "video") data.delete(name);
      else if (!file?.size || file.size > limit || !format.test(file.name)) {
        status.textContent = cloud ? (file?.size > limit ? trimVideo : "Choose an MP4 or WebM video with speech.")
          : (file?.name || "Video") + " must be a nonempty MP4, MOV, MKV or WebM file up to 150 MiB.";
        return;
      }
    }
    const error = receiptError(receipts.value);
    const automatic = fields.enable_public_records.checked;
    if (error || (automatic && !fields.public_record_query.value.trim())) {
      receipts.closest("details").open = true;
      status.textContent = error || "Enter a company or keyword for the automatic search.";
      (error ? receipts : fields.public_record_query).focus();
      return;
    }
    if (!fields.speaker_label.value.trim()) data.delete("speaker_label");
    data.set("enable_public_records", String(automatic));
    if (!automatic) data.delete("public_record_query");
    $("inputs").disabled = true;
    const generation = owner;
    try {
      if (cloud) {
        status.textContent = "Preparing video…";
        const frames = await captureFrames(data.get("video")).catch(() => []);
        if (generation !== owner || !$("studio").open) return;
        for (const frame of frames) data.append("frame", frame);
      }
      status.textContent = "Checking account…";
      const method = await api(authPath + "status");
      if (generation !== owner || !$("studio").open) return;
      if (accountChanged(method) || method.first_sign_in_confirmation_needed) {
        updateAuth(method);
        status.textContent = "Your account changed. Check the account before submitting again.";
        dialogOpen("account");
        return;
      }
      status.textContent = cloud ? "Reviewing your video and checking the records…" : "Uploading video…";
      const job = await api("/api/analyze/upload", { method: "POST", body: data });
      if (generation !== owner) return;
      if (cloud) {
        if (!job.consumer_read?.receipt_card || !/^data:image\/png;base64,[A-Za-z0-9+/]+=*$/.test(job.receipt_card_png)) {
          status.textContent = "We couldn’t open this review. Check your OpenAI usage before trying again.";
          return;
        }
        tabVideos.set(job, URL.createObjectURL(data.get("video")));
      }
      resetForm();
      const visible = $("studio").open;
      $("studio").close();
      if (cloud) {
        remember(job);
        if (visible) {
          $("library").close();
          select(job);
          moveTo("case-title");
        }
        return;
      }
      if (visible) dialogOpen("library");
      else loadJobs();
      remember(job);
    } catch (failure) {
      if (generation !== owner) return;
      if (failure.status === 401 || failure.status === 403) {
        status.textContent = "Check your account, then submit the video again.";
        await refreshAuth(cloud ? "Check your OpenAI key and its permissions. Sign out to replace the key."
          : "Reconnect your account or use an API key.");
        if ($("studio").open) dialogOpen("account");
      } else if (cloud) {
        status.textContent = failure.status === 413 ? trimVideo
          : failure.status === 400 || failure.status === 422 ? "Check that your MP4 or WebM has clear speech and meets the file limit."
          : failure.status === 429 ? "OpenAI’s usage limit was reached. Check your API balance or try again later."
          : "The review didn’t finish. Check your OpenAI usage before trying again.";
      } else {
        status.textContent = failure.status === 400 || failure.status === 422
          ? "Check that each video plays, has a simple filename and meets the file limits."
          : "The upload couldn’t be confirmed. Check My videos before trying again.";
      }
    } finally {
      $("inputs").disabled = false;
    }
  };


  const jobs = new Map();
  const polling = new Map();
  let owner = 0;
  let listVersion = 0;
  const active = job => ["running", "queued"].includes(job.status);
  const jobPath = id => jobsPath + "/" + encodeURIComponent(id);

  function clearResult() {
    if (samples.length) select(samples[0]);
    else {
      clipRequest?.abort();
      selected = read = card = null;
      markers = [];
      setDuration(0);
      clearTimeout(copyTimer);
      $("fingerprint").removeAttribute("title");
      for (const media of [tape, prior]) {
        media.pause();
        media.removeAttribute("src");
        media.removeAttribute("poster");
        media.load();
      }
      for (const id of ["case-title", "context", "caution", "sync", "findings", "preview",
        "verdict", "record-count", "asked", "digest", "copy-state"]) $(id).replaceChildren();
      for (const id of ["save", "save-preview"]) $(id).removeAttribute("href");
      show("work", false);
    }
  }

  function releaseVideo(job) {
    const source = tabVideos.get(job);
    if (source) {
      URL.revokeObjectURL(source);
      tabVideos.delete(job);
    }
  }

  function resetJobs() {
    owner++;
    listVersion++;
    for (const timer of polling.values()) clearTimeout(timer);
    polling.clear();
    for (const job of jobs.values()) releaseVideo(job);
    jobs.clear();
    $("jobs").replaceChildren();
    show("activity", false);
    if (selected?.job_id) clearResult();
  }

  function forget(id) {
    clearTimeout(polling.get(id));
    polling.delete(id);
    releaseVideo(jobs.get(id));
    jobs.delete(id);
    $(idFor(id))?.remove();
    if (selected?.job_id === id) clearResult();
    jobCount();
  }

  function jobCount() {
    const count = [...jobs.values()].filter(active).length;
    show("activity", count);
    $("activity").textContent = count ? " (" + count + ")" : "";
    $("job-state").textContent = jobs.size ? "" : "Your uploads will appear here.";
  }

  const idFor = id => "job-" + id;
  async function removeJob(job, action) {
    if (tabVideos.has(job)) {
      if (confirm("Remove the review of “" + job.filename + "” from this tab?")) forget(job.job_id);
      return;
    }
    const verb = active(job) ? "Cancel the review and delete" : "Delete";
    if (!confirm(verb + " “" + job.filename + "” and its files?")) return;
    const generation = owner;
    action.disabled = true;
    try {
      await api(jobPath(job.job_id), { method: "DELETE" });
      if (generation === owner) {
        listVersion++;
        forget(job.job_id);
      }
    } catch (error) {
      if (generation !== owner) return;
      if (error.status === 404) forget(job.job_id);
      else {
        action.disabled = false;
        $("job-state").textContent = "Couldn’t confirm deletion. Refresh to check the video.";
      }
    }
  }

  const stages = {
    queued: "Queued", preparing_video: "Preparing video", intake_check: "Checking duration",
    astra_stage1_video: "Examining video and audio", grounding: "Checking each moment",
    astra_stage2_judge: "Considering other explanations",
    feature_extraction: "Checking movement and voice", records: "Checking records",
    completed: "Ready", failed: "Review failed"
  };

  function remember(job) {
    const id = job.job_id;
    jobs.set(id, job);
    let row = $(idFor(id));
    if (!row) {
      row = el("article");
      row.id = idFor(id);
      const remove = button("", () => removeJob(jobs.get(id), remove), "text-link");
      const open = button("Open review", () => {
        select(jobs.get(id));
        $("library").close();
        moveTo("case-title");
      }, "outline");
      row.append(el("h3", job.filename), el("p"), el("progress"), open, remove);
      $("jobs").append(row);
    }
    const [name, info, progress, open, remove] = row.children;
    const pct = Math.min(100, Math.max(0, Number(job.progress_pct) || 0));
    info.textContent = stages[job.stage] || "Reviewing video";
    open.hidden = job.status !== "completed" || !job.consumer_read;
    remove.textContent = active(job) ? "Cancel" : tabVideos.has(job) ? "Remove" : "Delete";
    remove.setAttribute("aria-label", remove.textContent + " " + name.textContent);
    progress.hidden = !active(job);
    if (job.status === "failed") {
      info.textContent = job.error_code === "usage_limit_reached" ? "Account usage limit reached. Check your plan or API balance."
        : "The review failed. Check your video and account before uploading again.";
    }
    clearTimeout(polling.get(id));
    polling.delete(id);
    if (active(job)) {
      progress.max = 100;
      progress.value = pct;
      progress.setAttribute("aria-label", "Video review progress");
      info.textContent += " · " + pct + "%";
      polling.set(id, setTimeout(() => poll(job), 2500));
    }
    jobCount();
  }

  async function poll(job) {
    const id = job.job_id;
    try {
      const latest = await api(jobPath(id));
      if (jobs.get(id) === job) remember(latest);
    } catch (error) {
      if (jobs.get(id) !== job) return;
      if (error.status === 404) forget(id);
      else {
        $(idFor(id)).querySelector("p").textContent = "Waiting for a connection. Retrying…";
        polling.set(id, setTimeout(() => poll(job), 8000));
      }
    }
  }

  async function loadJobs() {
    const version = ++listVersion;
    if (cloudMode()) {
      jobCount();
      return;
    }
    $("job-state").textContent = "Checking videos…";
    try {
      const list = await api(jobsPath);
      if (version !== listVersion) return;
      for (const id of jobs.keys()) if (!list.some(j => j.job_id === id)) forget(id);
      list.forEach(remember);
      jobCount();
    } catch {
      if (version === listVersion) $("job-state").textContent = "Couldn’t load your videos. Refresh to try again.";
    }
  }

  async function startAuth() {
    const locationUrl = new URL(location.href);
    const params = locationUrl.searchParams;
    const result = params.get("auth");
    const denied = params.get("error") === "access_denied";
    const message = denied ? "You cancelled sign-in. You can still watch public cases."
      : result === "identity_only" ? "Plan access wasn’t granted. Reconnect or use an API key."
      : "";
    const returned = message || result === "connected";
    if (returned) {
      params.delete("auth");
      params.delete("error");
      history.replaceState(null, "", locationUrl);
    }
    const status = initial("auth");
    if (status?.mode) {
      updateAuth(status, message);
      if (connected()) loadJobs();
    } else await refreshAuth(message);
    if (!message && result === "connected" && auth && !auth.first_sign_in_confirmation_needed) {
      $("auth-note").textContent = auth.mode === "chatgpt_oauth" && connected()
        ? "ChatGPT sign-in complete." : "We couldn’t confirm access to your ChatGPT plan.";
    }
    if (returned || auth?.first_sign_in_confirmation_needed) dialogOpen("account");
    else if (location.hash === "#upload") dialogOpen("studio");
  }

  const data = initial("samples");
  if (Array.isArray(data)) archive(data);
  else loadSamples();
  startAuth();
})();
