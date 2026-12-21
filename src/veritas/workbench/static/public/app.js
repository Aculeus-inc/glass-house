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
  // Opening questions and caption changes timed to the archive recordings.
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
      portrait: "portraits/elizabeth-holmes.webp",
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
    }],
    ["Dennis Muilenburg", {
      headline: "Did Boeing’s CEO read the warning?",
      question: "How did you just read this a couple of weeks ago?",
      venue: "Senate Commerce Committee", format: "Senate hearing", still: 28,
      captions: [
        [0, "Sen. Cruz: …a senior leader, after these crashes occurred,"],
        [3.8, "Sen. Cruz: saying they lied to the regulators."],
        [6.12, "Sen. Cruz: Mr. Muilenburg, how in the hell"],
        [10.04, "Sen. Cruz: did nobody bring this to your attention"],
        [12.71, "Sen. Cruz: in February when you produced this to the Department of Justice?"],
        [15.39, "Sen. Cruz: How did you just read this a couple of weeks ago?"],
        [19.6, "Muilenburg: Senator, uh, again, to clarify my earlier comments,"],
        [23.48, "Muilenburg: um, I was made aware of the existence of"],
        [26.145, "Muilenburg: this kind of document, this issue,"],
        [28.12, "Muilenburg: as part of that discovery process"],
        [30.3, "Muilenburg: in the, uh, investigation early in the year,"],
        [32.52, "Muilenburg: as you pointed out."],
        [33.92, "Muilenburg: Uh, at that point, I counted on my counsel"],
        [36.09, "Muilenburg: to handle that appropriately,"],
        [38.7, "Muilenburg: and, uh—"],
        [39.79, "Sen. Cruz: Did you read this exchange?"],
        [41.11, "Sen. Cruz: Look, I was made aware documents were being produced."],
        [44.46, "Sen. Cruz: That, that, that is passive voice"],
        [46.61, "Sen. Cruz: and, and disclaiming responsibility."],
        [49.49, "Sen. Cruz: You're the CEO. The buck stops with you."],
        [52.04, "Sen. Cruz: Did you read this document?"],
        [54.4, "Sen. Cruz: And how—"]
      ]
    }],
    ["Warren Buffett", {
      headline: "Did Buffett hedge Berkshire’s swaps?",
      question: "You do not hedge that?",
      venue: "Financial Crisis Inquiry Commission", format: "Commission hearing", still: 16,
      portrait: "portraits/warren-buffett.webp",
      captions: [
        [0, "Buffett: …wide problems, and, and I've said—"],
        [0.945, "Commissioner Wallison: What do you—"],
        [1.805, "Commissioner Wallison: What do you use them for?"],
        [3.29, "Buffett: Uh, I use them to make money."],
        [4.655, "Buffett: Uh, if, if I think they're mispriced, I buy them."],
        [8.205, "Commissioner Wallison: Uh, but you are—"],
        [9.63, "Commissioner Wallison: These are credit default swaps or other kinds of—"],
        [11.44, "Buffett: No, we've, we've never bought a credit default swap."],
        [13.265, "Buffett: We've sold credit default swaps."],
        [14.535, "Commissioner Wallison: Yes."],
        [14.685, "Buffett: We sell—"],
        [15.665, "Commissioner Wallison: You sell protection."],
        [15.855, "Buffett: We sell insurance."],
        [16.845, "Commissioner Wallison: You sell protection."],
        [17.435, "Buffett: We sell insurance."],
        [18.18, "Commissioner Wallison: The protection side."],
        [19.04, "Buffett: Yeah, we sell it on municipal bonds."],
        [20.47, "Buffett: We sell it, yeah, on corporate—"],
        [21.37, "Commissioner Wallison: And then do you, do you lay that off?"],
        [23.595, "Buffett: No."],
        [23.81, "Commissioner Wallison: You, you do not hedge that?"],
        [24.755, "Buffett: No."],
        [25.33, "Buffett: No, I never lay it off."],
        [26.385, "Commissioner Wallison: So you do, uh—"],
        [27.82, "Buffett: We sell insurance."],
        [29.68, "Commissioner Wallison: This is much like what AIG did, right?"],
        [31.87, "Commissioner Wallison: They didn't lay off—"],
        [32.005, "Buffett: Well, I don't think it's much like it, but—"],
        [35.01, "Buffett: But, but we sell, you know, we sell credit insurance."],
        [37.24, "Buffett: Now we sell, we sell auto insurance,"],
        [39, "Buffett: and AIG sold auto insurance too. I mean—"],
        [42.035, "Commissioner Wallison: Okay."],
        [44.575, "Commissioner Wallison: All right, I have no further questions."],
        [45.49, "Buffett: I, I—"]
      ]
    }]
  ]);

  let samples = [];
  let selected, featured, read, card, auth;
  let replayEnd = null;
  let pendingSeek = null;
  let tabJsonUrl = null;
  let clipRequest, authBusy = false;
  let markers = [];
  const verifiedLookups = new Map();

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

  const assetBase = (document.querySelector('link[rel="icon"]')?.getAttribute("href") || "/").replace(/[^/]+$/, "");
  const mediaPaths = {
    video: /^\/(?:api\/video\/[^/]+|media\/.+\.mp4)$/i,
    image: /^\/(?:api\/artifact|media\/.+\.(?:jpe?g|png|webp)|(?:static\/public\/)?portraits\/[a-z0-9-]+\.(?:jpe?g|png|webp))$/i,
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
      const error = new Error(typeof data?.detail === "string" ? data.detail : "Request failed");
      error.status = response.status;
      error.detail = typeof data?.detail === "string" ? data.detail : "";
      throw error;
    }
    return data;
  }

  function post(path, body) {
    return api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body ?? {})
    });
  }

  function time(seconds, precise = false) {
    const n = Math.max(0, Math.round((Number(seconds) || 0) * 100));
    const label = Math.floor(n / 6000) + ":" + String(Math.floor(n / 100) % 60).padStart(2, "0");
    return precise ? label + "." + String(n % 100).padStart(2, "0") : label;
  }

  const SEP = " \u00b7 ";
  function formatDate(value) {
    if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return value || "";
    const [y, m, d] = value.split("-").map(Number);
    return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString("en-US", {
      month: "long", day: "numeric", year: "numeric", timeZone: "UTC"
    }).replace(/ /g, "\u00a0");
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
        { duration: 120, easing: "ease-out" });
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
      $("shared-card")?.close();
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
    else releaseTimer = setTimeout(releasePreview, 120);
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
    const portraitFile = sample.is_historical_showcase && editorial.get(story.speaker)?.portrait;
    const portrait = portraitFile ? mediaUrl(assetBase + portraitFile, "image") : null;
    const source = portrait || mediaUrl(story.moments?.find(m => m.crop_url)?.crop_url
      || story.five_second_clusters?.find(c => c.crop_url)?.crop_url, "image");
    const frame = el("div", null, "frame");
    if (portrait) frame.classList.add("has-portrait");
    frame.setAttribute("aria-hidden", "true");
    function fromVideo() {
      frame.classList.remove("has-portrait");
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
      if (index < 6) pick.setAttribute("aria-keyshortcuts", String(index + 1));
      const label = el("span");
      const metaLine = el("span", null, "case-meta");
      if (meta?.format) metaLine.append(meta.format);
      if (item.event_date?.slice(0, 4)) {
        const yr = el("span", (meta?.format ? " \u00b7 " : "") + item.event_date.slice(0, 4), "nowrap");
        metaLine.append(yr);
      }
      label.append(el("strong", name), metaLine);
      const { stamp, score, matches, dodged } = assessment(item.consumer_read);
      const status = stamp === "CONFLICTS WITH RECORD" ? "Conflicts"
        : stamp === "DODGED QUESTION" ? "Dodged"
        : stamp === "MATCHES RECORD" ? "Matches" : findings.get(stamp);
      pick.classList.toggle("is-match", matches);
      pick.classList.toggle("is-dodged", dodged);
      const badgeText = [status, score && score + " risk"].filter(Boolean).join(SEP);
      label.append(el("span", badgeText, "case-status"));
      pick.append(artwork(item), label);
      previewOn(pick, item);
      $("cases").append(pick);
    }
    if (!openLinkedCase() && !selected?.job_id) select(samples[0]);
  }

  function openLinkedCase() {
    const hashParams = new URLSearchParams(location.hash.slice(1));
    const searchParams = new URLSearchParams(location.search);
    const pathSlug = location.pathname.match(/^\/case\/([a-z0-9-]+)\/?$/i)?.[1] || initial("case");
    const targetKey = hashParams.get("case") || searchParams.get("case") || pathSlug;
    if (!targetKey) return false;
    const item = samples.find(sample => sample.slug === targetKey || sample.clip_id === targetKey);
    if (!item) return false;
    transition?.skipTransition();
    transition = null;
    delete document.documentElement.dataset.swap;
    select(item);
    const seconds = Number(hashParams.get("t") || searchParams.get("t"));
    const shouldScroll = Boolean(hashParams.get("case") || (Number.isFinite(seconds) && seconds > 0));
    if (Number.isFinite(seconds) && seconds > 0) seek(seconds);
    if (shouldScroll) {
      $("work").scrollIntoView({ behavior: reduced.matches ? "instant" : "smooth", block: "start" });
      $("case-title").focus({ preventScroll: true });
    }
    return true;
  }
  window.addEventListener("hashchange", openLinkedCase);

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

  function verifiedRecords() {
    const pasted = new Set((read.known_receipts || []).filter(r => r.source_type === "user_text").map(r => r.citation));
    const verified = (read.receipt_audits || []).filter(a => a.citation_verified && a.citation && !pasted.has(a.citation));
    const count = new Set(verified.map(a => a.url || a.citation)).size;
    return count + " verified record" + (count === 1 ? "" : "s");
  }

  const findings = new Map([
    ["CONFLICTS WITH RECORD", "Conflicts with record"],
    ["DODGED QUESTION", "Dodged question"],
    ["MATCHES RECORD", "Matches record"],
    ["NEEDS RECEIPT", "Needs receipt"]
  ]);

  function assessment(story) {
    const confidence = story.deception_confidence;
    const stamp = story.receipt_card?.verdict_stamp;
    const score = Number.isFinite(confidence?.score_pct) ? confidence.score_pct + "%" : "";
    return { confidence, stamp, score, matches: stamp === "MATCHES RECORD", dodged: stamp === "DODGED QUESTION" };
  }

  function meter(label, value, summary) {
    const row = el("span", null, "meter");
    const track = el("span", null, "track");
    track.setAttribute("aria-hidden", "true");
    const fill = el("span");
    fill.style.width = Math.max(0, Math.min(100, value)) + "%";
    track.append(fill);
    row.append(el("span", label), track, el("strong", value + "%"));
    if (summary) row.title = summary;
    return row;
  }

  let copyTimer, linkTimer;
  function ledger() {
    const { confidence, stamp, score, matches, dodged } = assessment(read);
    $("score").textContent = score;
    $("band").textContent = confidence?.band || "";
    show("confidence", score);
    $("verdict").textContent = stamp || "NEEDS RECEIPT";
    $("verdict").classList.toggle("is-match", matches);
    $("verdict").classList.toggle("is-dodged", dodged);
    $("work").classList.toggle("is-match-case", matches);
    $("work").classList.toggle("is-dodged-case", dodged);
    $("record-count").textContent = verifiedRecords();
    $("why").textContent = confidence?.plain_why || "";
    show("why", $("why").textContent);
    const channels = $("channels");
    const notes = $("channel-notes");
    $("breakdown").open = false;
    channels.replaceChildren();
    notes.replaceChildren();
    for (const channel of confidence?.channels || []) {
      const isMatchedRecord = channel.id === "record" && channel.status === "matches";
      const displayPct = isMatchedRecord ? 0 : channel.score_pct;
      const row = meter(channel.label, displayPct, channel.summary);
      if (isMatchedRecord) {
        row.querySelector("strong").textContent = "✓ Matched";
        row.querySelector("strong").className = "match-badge";
      }
      row.classList.toggle("is-match", channel.status === "matches");
      row.classList.toggle("is-dodged", channel.status === "dodged");
      row.classList.toggle("unavailable", channel.status === "unavailable");
      channels.append(row);
      const note = el("p");
      let summaryText = channel.summary;
      if (channel.id === "voice" && channel.score_pct === 0 && channel.status === "detected") {
        summaryText += " (Outside first 5s — 0% weight.)";
      } else if (channel.id === "wording" && channel.score_pct > 0 && /outside first 5s|without a five-second link/i.test(summaryText)) {
        summaryText += " (Reduced weight.)";
      }
      note.append(el("strong", channel.label + ": "), summaryText);
      notes.append(note);
    }
    if (channels.childElementCount) {
      notes.append(el("p", "Weights: Public record 55% · Wording 20% · Face 15% · Voice 10%. Without a record, cues cap at 62%; matched records cap under 28%.", "hint"));
    }
    show("breakdown", channels.childElementCount);
    // An editable attachment can match the words without qualifying as a primary source.
    const publicMatch = matches && !confidence?.channels?.some(c => c.id === "record" && c.status === "unavailable");
    $("cap").textContent = publicMatch
      ? "Records match — stress cues stay capped under 28%."
      : confidence?.capped_by_missing_record
        ? "No public record attached — body & voice cues cap at 62%." : "";
    $("cap").classList.toggle("is-match", publicMatch);
    show("cap", $("cap").textContent);
    $("guardrail").textContent = "Evidence score only — cannot prove intent.";
    $("asked").textContent = storyFor(selected)?.question || selected.question_context || "";
    show("asked", $("asked").textContent);
    const hash = card?.repro_hash;
    clearTimeout(copyTimer);
    $("copy-state").textContent = "";
    $("digest").textContent = hash ? "Receipt ID " + hash.slice(0, 8) + "…" + hash.slice(-4) : "";
    show("fingerprint", /^[a-f0-9]{64}$/i.test(hash));
    $("fingerprint").title = "Copy full SHA-256 verification hash · " + (hash || "");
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
    const { score, stamp, matches, dodged } = assessment(read);
    const result = findings.get(stamp);
    const verdictEl = $("cover-verdict");
    verdictEl.replaceChildren();
    if (result) {
      verdictEl.append(el("span", result, "verdict-label"));
      const rest = [score && score + " misleading risk", verifiedRecords()].filter(Boolean).join(" \u00b7 ");
      if (rest) verdictEl.append(el("span", rest, "verdict-meta"));
    }
    verdictEl.classList.toggle("is-match", matches);
    verdictEl.classList.toggle("is-dodged", dodged);
    $("cover").dataset.tone = matches ? "match" : dodged ? "dodged" : "conflict";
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

  $("copy-link").onclick = async () => {
    if (!samples.includes(selected)) return;
    const t = tape.currentTime > 0.5 ? "?t=" + tape.currentTime.toFixed(2) : "";
    const link = selected.slug
      ? location.origin + "/case/" + encodeURIComponent(selected.slug) + t
      : location.origin + "/#case=" + encodeURIComponent(selected.clip_id) + "&t=" + tape.currentTime.toFixed(2);
    const { signal } = clipRequest;
    const status = $("link-state");
    clearTimeout(linkTimer);
    try {
      await navigator.clipboard.writeText(link);
      if (signal.aborted) return;
      status.textContent = "Link copied";
      linkTimer = setTimeout(() => { status.textContent = ""; }, 2000);
    } catch {
      if (!signal.aborted) status.replaceChildren("Select and copy this link ", el("span", link));
    }
  };

  function select(item) {
    stopPreview(true);
    $("crop-viewer").close();
    if (/^\/case\/[a-z0-9-]+\/?$/i.test(location.pathname) && item.slug && selected && selected !== item) {
      history.replaceState(null, "", "/case/" + encodeURIComponent(item.slug));
    } else {
      const linked = new URLSearchParams(location.hash.slice(1)).get("case");
      if (linked && linked === selected?.clip_id && linked !== item.clip_id) {
        const next = samples.includes(item) ? "#case=" + encodeURIComponent(item.clip_id) + "&t=0.00" : "";
        history.replaceState(null, "", location.pathname + location.search + next);
      }
    }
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
    tape.preload = tabVideos.has(item) || !poster ? "metadata" : "none";
    const noStream = tabVideos.has(item) && !tabVideos.get(item);
    if (noStream) {
      tape.removeAttribute("src");
      tape.load();
      setTransport(false);
      $("media-error").textContent = "YouTube video analyzed directly with Google Gemini. Open Original post below to watch.";
      show("media-error", true);
    } else {
      tape.src = videoPath(item);
      tape.playbackRate = 1;
      setTransport();
      updateControls();
      $("media-error").textContent = "This video can’t play here. You can still read the evidence.";
      show("media-error", false);
    }
    ledger();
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
      : [read.event_title, formatDate(read.event_date)].filter(Boolean).join(SEP);
    $("caution").textContent = [read.holdback_reason, item.diagnostic].filter(Boolean).join(" ");
    show("caution", $("caution").textContent);
    $("source-status").textContent = "";
    const linkedSource = url(item.source_url);
    if (linkedSource) {
      $("original").href = linkedSource.href;
      $("original").textContent = "Original post";
      show("original", true);
    } else {
      $("original").removeAttribute("href");
      $("original").textContent = "Original video";
      show("original", false);
    }
    tape.referrerPolicy = "no-referrer";
    const png = tabVideos.has(item) ? item.receipt_card_png
      : mediaUrl(item.receipt_card_png_url, "card") || clipPath() + "/receipt-card.png";
    for (const id of ["save", "save-preview"]) {
      $(id).href = png;
      $(id).download = "glass-house-" + item.clip_id + ".png";
    }
    clearTimeout(linkTimer);
    $("link-state").textContent = "";
    show("copy-link", samples.includes(item));
    if (tabJsonUrl) {
      URL.revokeObjectURL(tabJsonUrl);
      tabJsonUrl = null;
    }
    show("save-json", true);
    if (tabVideos.has(item)) {
      const bundle = {
        schema_version: "glass-house-evidence-v1",
        license: "VFL-1.0",
        clip_id: item.clip_id,
        speaker: read.speaker,
        event_title: "Uploaded video",
        is_historical_showcase: false,
        receipt_audits: read.receipt_audits,
        known_receipts: read.known_receipts,
        receipt_card: read.receipt_card,
        deception_confidence: read.deception_confidence,
        tells_scan: read.tells_scan,
      };
      tabJsonUrl = URL.createObjectURL(new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" }));
      $("save-json").href = tabJsonUrl;
      $("save-json").download = "glass-house-" + item.clip_id + "-evidence.json";
    } else {
      $("save-json").href = clipPath() + "/evidence.json";
      $("save-json").download = "glass-house-" + item.clip_id + ".json";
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
      tip.textContent = text;
      tip.hidden = false;
    };
    link.onpointerleave = link.onblur = () => { tip.hidden = true; };
    mark.append(link);
    $(lane).append(mark);
  }

  function answerWindows(story) {
    if (story.five_second_clusters?.length) return story.five_second_clusters;
    const inWin = (story.tells_scan || []).filter(t => t.status === "detected" && t.in_five_sec_window && Number.isFinite(t.start_s));
    if (!inWin.length || !story.qa_turns?.length) return [];
    const derived = [];
    for (const q of story.qa_turns) {
      if (q.speaker_role !== "questioner" || !Number.isFinite(q.end_s)) continue;
      const start = q.end_s;
      const end = start + 5;
      if (inWin.some(t => t.start_s >= start - 0.5 && t.start_s <= end + 0.5)) {
        derived.push({
          stimulus_t0: start, window_end: end,
          trigger_summary: (q.text_summary || "First five seconds after the follow-up question.") + " (Follow-up exchange window scanned for stress cues.)"
        });
      }
    }
    return derived;
  }

  function setDuration(seconds) {
    duration = Number.isFinite(seconds) && seconds > 0 ? Math.round(seconds * 100) / 100 : 0;
    scrub.disabled = !duration;
    scrub.max = duration;
    $("duration").textContent = duration ? time(duration, true) : "–:––";
    $("windows").replaceChildren();
    $("claims").replaceChildren();
    show("marker-tip", false);
    show("window-key", false);
    show("claim-key", false);
    if (!duration) return;
    for (const window of answerWindows(read)) {
      annotate("windows", window.stimulus_t0, window.window_end, "First 5 seconds · " + window.trigger_summary, "bracket");
    }
    for (const audit of read.receipt_audits || []) {
      const label = audit.verdict_label + " · “" + audit.claim_text + "”";
      const kind = audit.verdict === "matches" ? "is-match" : audit.verdict === "contradicts" ? "conflict" : "claim";
      annotate("claims", audit.video_start_s, null, label, kind);
    }
    show("window-key", $("windows").childElementCount);
    show("claim-key", $("claims").childElementCount);
    const matches = Boolean($("claims").querySelector(".is-match"));
    const conflict = Boolean($("claims").querySelector(".conflict"));
    $("claim-key").textContent = conflict ? "Record conflict" : matches ? "Matches record" : "Statement";
    $("claim-key").classList.toggle("is-match", matches && !conflict);
    $("claim-key").classList.toggle("key-conflict", conflict);
    positionTargets($("windows"));
    positionTargets($("claims"));
  }

  function seek(seconds) {
    replayEnd = null;
    const target = Math.min(duration || Infinity, Math.max(0, seconds));
    if (!tape.readyState) {
      pendingSeek = target;
      tape.preload = "metadata";
      return;
    }
    pendingSeek = null;
    tape.currentTime = target;
    sync();
  }
  tape.addEventListener("loadedmetadata", () => {
    if (pendingSeek != null) {
      const target = Math.min(tape.duration || Infinity, Math.max(0, pendingSeek));
      pendingSeek = null;
      tape.currentTime = target;
      sync();
    }
  });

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
    const range = $("window-range");
    if (range) {
      range.value = t;
      range.setAttribute("aria-valuetext", time(range.valueAsNumber, true));
    }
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
    if (/^[1-6]$/.test(key)) {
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
    paragraph(note, "Fair counter-reading", reading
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
        el("h4", a.verdict_label, a.verdict === "matches" ? "finding is-match"
          : a.verdict === "contradicts" ? "finding conflict-label" : ""), el("p", a.explanation));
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

  let cropList = [];
  let cropIndex = 0;
  function showCrop(index) {
    const entry = cropList[index];
    if (!entry) return;
    cropIndex = index;
    const { tell, crop } = entry;
    const stamp = tell.start_s != null ? time(tell.start_s, true) : "";
    $("crop-title").textContent = tell.plain_label;
    $("crop-time").textContent = stamp ? stamp + " \u00b7 Video frame" : "Video frame";
    $("crop-photo").src = crop;
    $("crop-photo").alt = "Close-up of " + (read.speaker || "the speaker");
    $("crop-detail").textContent = tell.plain_detail;
    $("crop-alternative").textContent = tell.benign_alternative ? "Could also be: " + tell.benign_alternative : "";
    const hasStart = Number.isFinite(tell.start_s);
    show("crop-play", hasStart);
    if (hasStart) $("crop-play-label").textContent = "Play at " + stamp;
    show("crop-nav", cropList.length > 1);
    if (cropList.length > 1) {
      $("crop-pos").textContent = (index + 1) + " of " + cropList.length;
      $("crop-prev").disabled = index === 0;
      $("crop-next").disabled = index === cropList.length - 1;
    }
  }
  $("crop-play").onclick = () => {
    const entry = cropList[cropIndex];
    $("crop-viewer").close();
    if (entry && Number.isFinite(entry.tell.start_s)) jump(entry.tell.start_s);
  };
  $("crop-prev").onclick = () => { if (cropIndex > 0) showCrop(cropIndex - 1); };
  $("crop-next").onclick = () => { if (cropIndex < cropList.length - 1) showCrop(cropIndex + 1); };

  function cropButton(tell, crop) {
    const idx = cropList.push({ tell, crop }) - 1;
    const title = [tell.plain_label, tell.start_s != null && time(tell.start_s, true)].filter(Boolean).join(SEP);
    const zoom = button(null, () => {
      showCrop(idx);
      dialogOpen("crop-viewer");
    }, "crop");
    zoom.setAttribute("aria-label", "Enlarge frame · " + title);
    zoom.setAttribute("aria-haspopup", "dialog");
    const image = el("img");
    image.loading = "lazy";
    image.alt = "";
    image.onerror = () => zoom.remove();
    image.src = crop;
    zoom.append(image);
    return zoom;
  }
  $("crop-viewer").addEventListener("close", () => {
    if ($("crop-viewer").open) return;
    $("crop-photo").removeAttribute("src");
    $("crop-photo").alt = "";
    for (const id of ["crop-title", "crop-time", "crop-detail", "crop-alternative"]) $(id).textContent = "";
  });

  function observation(tell) {
    const row = el("article", null, "observation");
    const body = el("div");
    const head = el("div", null, "observation-head");
    if (Number.isFinite(tell.start_s)) {
      const link = button(time(tell.start_s, true), () => jump(tell.start_s), "stamp");
      link.setAttribute("aria-label", "Play " + tell.plain_label + " at " + link.textContent);
      markers.push({ link, start: tell.start_s, end: tell.end_s, player: tape });
      head.append(link);
    }
    head.append(el("strong", tell.plain_label));
    if (tell.in_five_sec_window) head.append(el("span", "First 5s", "badge"));
    const tier = tell.intensity >= 0.75 ? "Strong shift" : tell.intensity >= 0.4 ? "Moderate shift" : "Slight shift";
    body.append(head, el("p", tier, "shift-tier"), el("p", tell.plain_detail));
    if (tell.benign_alternative) body.append(el("p", "Could also be: " + tell.benign_alternative, "hint"));
    const crop = mediaUrl(tell.crop_path, "image");
    if (crop) row.append(cropButton(tell, crop));
    row.append(body);
    return row;
  }

  function scorecard(panel) {
    const { confidence } = assessment(read);
    const summary = confidence?.tells_summary;
    const items = read.tells_scan || summary?.items || [];
    const detected = items.filter(t => t.status === "detected");
    const normal = items.filter(t => t.status === "normal");
    const unavailable = items.filter(t => t.status === "unavailable");
    const inWindow = summary?.in_window_count ?? detected.filter(t => t.in_five_sec_window).length;
    if (!items.length) {
      panel.append(el("p", "No checks are available for this recording."));
      return;
    }
    const totalDetected = summary?.detected_count ?? detected.length;
    const counts = el("div", null, "scan-counts");
    const untimed = tabVideos.has(selected) || (detected.length && detected.every(t => t.start_s == null));
    if (untimed) counts.append(el("strong", totalDetected + " spotted"), el("span", "No timestamps"));
    else {
      counts.append(el("strong", inWindow + " in first 5s"));
      const other = totalDetected - inWindow;
      if (other > 0) counts.append(el("span", other + " later"));
    }
    counts.append(el("span", (summary?.normal_count ?? normal.length) + " normal"),
      el("span", (summary?.unavailable_count ?? unavailable.length) + " not visible"));
    panel.append(counts);
    if (detected.length) {
      cropList = [];
      panel.append(el("h3", "What stood out (" + totalDetected + ")"));
      for (const family of ["Face", "Voice", "Wording"]) {
        const group = detected
          .filter(t => t.family === family.toLowerCase())
          .sort((a, b) => Number(b.in_five_sec_window) - Number(a.in_five_sec_window)
            || (a.start_s ?? Infinity) - (b.start_s ?? Infinity));
        if (!group.length) continue;
        panel.append(el("h4", family, "family"), ...group.map(observation));
      }
    } else panel.append(el("h3", "Nothing unusual spotted"));
    if (normal.length || unavailable.length) {
      const checks = disclosure("Other checks (" + (normal.length + unavailable.length) + " normal or not visible)");
      for (const tell of [...normal, ...unavailable]) {
        const row = el("div", null, "check-row");
        row.append(el("strong", tell.plain_label),
          el("span", tell.status === "normal" ? "✓ Normal" : "Not visible", "hint"));
        if (tell.plain_detail) row.append(el("p", tell.plain_detail));
        checks.append(row);
      }
      panel.append(checks);
    }
  }

  function defaultWindowIndex(windows) {
    if (windows.length <= 1) return 0;
    const timedTells = (read.tells_scan || []).filter(t => t.status === "detected" && t.in_five_sec_window && Number.isFinite(t.start_s));
    let bestIdx = 0, bestHits = -1;
    windows.forEach((w, i) => {
      const hits = timedTells.filter(t => t.start_s >= w.stimulus_t0 - 0.5 && t.start_s <= w.window_end + 0.5).length;
      if (hits > bestHits) { bestHits = hits; bestIdx = i; }
    });
    return bestIdx;
  }

  function moments(panel, index = null) {
    const windows = answerWindows(read);
    const activeIdx = index == null ? defaultWindowIndex(windows) : index;
    const window = windows[activeIdx];
    if (windows.length > 1) {
      const picker = el("div", null, "row");
      windows.forEach((w, i) => {
        const auditHit = (read.receipt_audits || []).find(a => Number.isFinite(a.video_start_s) && a.video_start_s >= w.stimulus_t0 - 0.5 && a.video_start_s <= w.window_end + 0.5);
        const snippet = auditHit?.claim_text ? " · “" + auditHit.claim_text.slice(0, 22) + (auditHit.claim_text.length > 22 ? "…" : "") + "”" : "";
        const pick = button(time(w.stimulus_t0, true) + " – " + time(w.window_end, true) + snippet, () => {
          display("moments", i);
          $("findings").querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
          jump(w.stimulus_t0, w.window_end);
        }, "pick");
        pick.setAttribute("aria-pressed", String(i === activeIdx));
        picker.append(pick);
      });
      panel.append(picker);
    }
    if (window) {
      panel.append(el("h3", window.trigger_summary));
      const play = button(windows.length > 1 ? "Replay these 5 seconds" : "Play " + time(window.stimulus_t0, true) + " – " + time(window.window_end, true),
        () => jump(window.stimulus_t0, window.window_end), "outline");
      panel.append(play);
    }
    scorecard(panel);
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

  function display(next, index = null) {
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


  const methodNames = { api_key: "OpenAI API key", gemini_api_key: "Google Gemini", chatgpt_oauth: "ChatGPT plan", local_codex: "Local desktop" };
  let keyProvider = "gemini";
  let loadedModelsKey = "";
  async function loadOAuthModels() {
    const select = $("oauth-model");
    if (!select) return;
    if (auth?.mode !== "chatgpt_oauth" || !auth?.plan_sharing_enabled) {
      loadedModelsKey = "";
      select.replaceChildren(new Option("Automatic (recommended)", "auto"));
      return;
    }
    const key = [auth.mode, auth.email || "", auth.plan_sharing_enabled].join(":");
    if (key === loadedModelsKey) return;
    loadedModelsKey = key;
    try {
      const data = await api(authPath + "models");
      const list = Array.isArray(data?.models) ? data.models : [];
      select.replaceChildren(new Option("Automatic (recommended)", "auto"));
      for (const item of list) {
        if (item?.slug) select.append(new Option(item.display_name || item.slug, item.slug));
      }
    } catch {
      loadedModelsKey = "";
    }
  }
  function setKeyProvider(next) {
    keyProvider = next === "openai" ? "openai" : "gemini";
    const isGemini = keyProvider === "gemini" && cloudMode();
    $("prov-gemini").setAttribute("aria-selected", String(isGemini));
    $("prov-openai").setAttribute("aria-selected", String(!isGemini));
    $("key-label").textContent = isGemini ? "Google Gemini API key" : "OpenAI API key";
    $("key").placeholder = isGemini ? "AIza…" : "sk-…";
    show("key-hint-gemini", isGemini);
    show("key-hint-openai", !isGemini);
    $("key-submit").textContent = isGemini ? "Use Gemini key" : "Use OpenAI key";
  }
  $("prov-gemini").onclick = () => setKeyProvider("gemini");
  $("prov-openai").onclick = () => setKeyProvider("openai");
  $("key").oninput = () => {
    const v = $("key").value.trim();
    if (cloudMode() && v.startsWith("AIza")) setKeyProvider("gemini");
    else if (cloudMode() && v.startsWith("sk-")) setKeyProvider("openai");
  };
  const cloudMode = () => auth?.codex_available === false;
  const accountChanges = "BroadcastChannel" in window ? new BroadcastChannel("glass-house-account") : null;
  accountChanges?.addEventListener("message", () => {
    if (!cloudMode()) return;
    resetJobs();
    resetForm();
    refreshAuth("Your account changed in another tab. Check it before submitting again.");
  });

  function connected() {
    return auth?.mode === "api_key" || auth?.mode === "gemini_api_key" || auth?.mode === "local_codex"
      || (auth?.mode === "chatgpt_oauth" && auth.plan_sharing_enabled && !auth.first_sign_in_confirmation_needed);
  }

  function accountChanged(next) {
    return ["mode", "provider", "api_key_masked", "email", "plan_sharing_enabled", "codex_available"].some(key => next?.[key] !== auth?.[key]);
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
    const welcome = Boolean(auth?.first_sign_in_confirmation_needed);
    const limited = auth?.mode === "chatgpt_oauth" && !auth.plan_sharing_enabled;
    const oauthReady = Boolean(auth?.openai_oauth_available);
    const usingChatGPT = auth?.mode === "chatgpt_oauth" && connected();
    for (const name of all(".account-name")) name.textContent = method ? "Account" : "Sign in";
    $("identity").textContent = [method || "No account connected", auth?.email || auth?.api_key_masked].filter(Boolean).join(" · ");
    $("auth-note").textContent = welcome ? ""
      : limited ? "You’re signed in, but your ChatGPT plan isn’t connected. Click Continue with ChatGPT to allow plan usage, or use an API key." : message;
    $("account-method").textContent = connected() ? "Using " + method : "";
    show("account-method", connected());
    $("submit").textContent = connected() ? "Analyze video"
      : oauthReady ? "Sign in with ChatGPT or API key"
      : (cloud ? "Connect Gemini or OpenAI key" : "Sign in to analyze");
    setKeyProvider(cloud ? (keyProvider || "gemini") : "openai");
    show("confirm-card", welcome);
    show("methods", auth && !welcome);
    show("local", !cloud && auth?.local_codex_available && auth.mode !== "local_codex");
    const showOAuth = oauthReady && (!method || limited || auth.mode !== "chatgpt_oauth");
    show("oauth-wrap", showOAuth);
    if (auth?.oauth_client_id) $("oauth").setAttribute("data-oai-siwc-button-client", auth.oauth_client_id);
    else $("oauth").removeAttribute("data-oai-siwc-button-client");
    show("oauth-note", !cloud && !oauthReady && auth?.mode !== "chatgpt_oauth");
    show("chatgpt-local-card", cloud && !oauthReady && auth?.mode !== "chatgpt_oauth");
    show("key-form", auth?.mode !== "api_key" && auth?.mode !== "gemini_api_key");
    show("logout", method);
    const usage = url(auth?.manage_usage_url);
    show("usage", auth?.mode === "chatgpt_oauth" && usage);
    if (usage) {
      $("usage").href = usage.href;
      if ($("studio-usage")) $("studio-usage").href = usage.href;
    }
    show("plan-bar", usingChatGPT);
    show("oauth-transcript-box", cloud && usingChatGPT);
    if ($("oauth-model")) $("oauth-model").disabled = !usingChatGPT;
    if (usingChatGPT) loadOAuthModels();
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
      $("auth-note").textContent = action === "api-key"
        ? (cloudMode() && keyProvider === "gemini"
            ? "Check that you entered a complete Google Gemini API key (starts with AIza)."
            : "Check that you entered a complete OpenAI API key (starts with sk-).")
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
    const provider = cloudMode()
      ? (api_key.startsWith("AIza") ? "gemini" : api_key.startsWith("sk-") ? "openai" : keyProvider)
      : "openai";
    authenticate("api-key", { api_key, provider });
  };
  $("local").onclick = () => authenticate("use-local-codex");
  $("oauth").onclick = () => authenticate("openai/start", auth?.mode === "chatgpt_oauth" && !auth.plan_sharing_enabled ? { reconsent: true } : undefined);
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

  const queryLabels = {
    sec_edgar: "Company, ticker or CIK", usaspending_awards: "Award keyword",
    federal_register: "Agency, rule or topic",
    treasury_fiscal: "Topic or year (e.g. national debt, deficit 2026)",
    bls_economy: "Indicator or year (e.g. inflation, jobs, wages 2026)",
    fda_enforcement: "Company, drug, device or food (e.g. Medtronic, Pfizer)",
    usaspending_agency: "Agency code (3 or 4 digits)", congress: "Bill title or number", fec: "Committee name"
  };
  const receipts = fields.receipts_text;
  function receiptError(value) {
    const lines = value.split(/\r?\n/).filter(line => line.trim());
    if (lines.length > 25) return "Keep up to 25 records, one per line.";
    if (lines.some(line => [...line].length > 1200)) return "Shorten each record to 1,200 characters or fewer.";
    return "";
  }

  function lookupResult(record, status, explore, sourceKey, queryText) {
    const result = el("article");
    const source = url(record.url);
    const reference = [record.citation, source?.href].filter(Boolean).join(" ").replace(/\s+/g, " ").trim();
    const excerpt = String(record.excerpt || "").replace(/\s+/g, " ").trim();
    const space = 1200 - [...reference].length - 1;
    const shortened = [...excerpt].length > space;
    const included = shortened ? [...excerpt].slice(0, Math.max(0, space - 1)).join("").replace(/\s+\S*$/, "") + "…" : excerpt;
    const entry = [reference, included].join(" ").trim();
    const attach = button(explore ? "Check a video with this record →" : "Attach record", () => {
      if ($("inputs").disabled) {
        status.textContent = "Wait for the current video review to finish before attaching another record.";
        return;
      }
      const text = receipts.value.trim();
      const duplicate = text.split("\n").some(line => line.trim() === entry);
      const joined = duplicate ? text : [text, entry].filter(Boolean).join("\n\n");
      const error = receiptError(joined);
      if (error) {
        status.textContent = error + (explore ? " Edit your records in Upload video." : " You can edit your records below.");
        status.scrollIntoView({ block: "nearest" });
        return;
      }
      if (!duplicate) {
        receipts.value = joined;
        receipts.dispatchEvent(new Event("input"));
      }
      if (sourceKey && queryText && record.receipt_id) {
        verifiedLookups.set(entry, { source: sourceKey, query: queryText, receipt_id: record.receipt_id });
      }
      if (explore) {
        clearSearch();
        $("explorer").close();
        receipts.closest("details").open = true;
        dialogOpen("studio");
        receipts.focus();
        receipts.scrollIntoView({ block: "center" });
      }
      $("lookup-state").textContent = duplicate ? "That record is already attached."
        : shortened ? "Official public record attached (shortened preview). Verified server-side during review."
        : "Official public record attached and verified for review.";
    }, "text-link");
    attach.dataset.entry = entry;
    result.append(citation(record.title || record.citation, record.url));
    if (record.title && record.citation !== record.title) result.append(el("p", String(record.citation).replace(/\s*·\s*/g, " \u00b7 "), "hint"));
    result.append(el("p", excerpt, "excerpt"));
    const actionRow = el("div", null, "result-actions");
    if (record.metadata?.exhibit_url) actionRow.append(citation("Open Exhibit 99.1", record.metadata.exhibit_url));
    if (record.metadata?.pdf_url) actionRow.append(citation("Official PDF", record.metadata.pdf_url));
    attach.className = explore ? "outline result-cta" : "text-link";
    actionRow.append(attach);
    result.append(actionRow);
    return result;
  }
  function attached() {
    const lines = new Set(receipts.value.split("\n").map(s => s.trim()));
    for (const b of all("#results button")) {
      b.disabled = lines.has(b.dataset.entry);
      b.textContent = b.disabled ? "Attached" : "Attach record";
    }
  }
  receipts.oninput = attached;

  function recordSearch(prefix) {
    const explore = prefix === "explorer-";
    const sourceField = $(prefix + "source");
    const input = $(prefix + "query");
    const submit = $(prefix + "lookup");
    const status = $(prefix + "lookup-state");
    const results = $(prefix + "results");
    let request;
    function clear() {
      request?.abort();
      results.replaceChildren();
      if (explore) {
        $("explorer").classList.remove("has-results");
        show("explorer-scroll-hint", false);
        for (const btn of all("#explorer [data-query]")) btn.removeAttribute("aria-pressed");
      }
      status.textContent = "";
      submit.disabled = false;
      $(prefix + "query-label").textContent = queryLabels[sourceField.value];
    }
    async function search() {
      clear();
      const source = sourceField.value;
      const query = input.value.trim();
      if (!query || (source === "usaspending_agency" && !/^\d{3,4}$/.test(query))) {
        status.textContent = query ? "Enter a three- or four-digit agency code." : "Enter a search term.";
        input.focus();
        return;
      }
      request = new AbortController();
      const { signal } = request;
      status.textContent = "Searching public records…";
      submit.disabled = true;
      try {
        const result = await api("/api/receipts/lookup", {
          method: "POST", signal, headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source, query, limit: 6 })
        });
        if (signal.aborted) return;
        for (const record of result.receipts) results.append(lookupResult(record, status, explore, source, query));
        if (!explore) attached();
        if (explore) {
          $("explorer").classList.toggle("has-results", result.receipts.length > 0);
          show("explorer-scroll-hint", result.receipts.length > 2);
          for (const btn of all("#explorer [data-query]")) {
            btn.setAttribute("aria-pressed", String(
              btn.dataset.source === source && btn.dataset.query.toLowerCase() === query.toLowerCase()
            ));
          }
        }
        const foundCount = result.receipts.length + " record" + (result.receipts.length === 1 ? "" : "s") + " found";
        status.textContent = result.diagnostic ? "This source is unavailable. Try another source."
          : !result.receipts.length ? "No records found. Try a different search."
          : !explore ? foundCount + " — choose a record to attach."
          : source === "sec_edgar" ? foundCount + " — EDGAR searches by company. Open a filing to check a specific topic."
          : foundCount + " — open a source to read the original.";
      } catch {
        if (!signal.aborted) status.textContent = "Search failed. Please try again.";
      } finally {
        if (!signal.aborted) submit.disabled = false;
      }
    }
    sourceField.onchange = () => {
      input.value = "";
      clear();
    };
    input.oninput = clear;
    input.onkeydown = event => {
      if (event.key === "Enter" && !event.isComposing) {
        event.preventDefault();
        submit.click();
      }
    };
    submit.onclick = search;
    if (explore) {
      for (const example of all("#explorer [data-query]")) {
        example.onclick = () => {
          for (const btn of all("#explorer [data-query]")) btn.setAttribute("aria-pressed", String(btn === example));
          sourceField.value = example.dataset.source;
          input.value = example.dataset.query;
          search();
        };
      }
      $("explorer").addEventListener("close", () => {
        if (submit.disabled) clear();
      });
    }
    return clear;
  }
  const clearSearch = recordSearch("");
  recordSearch("explorer-");
  fields.enable_public_records.onchange = () => show("automatic", fields.enable_public_records.checked);
  let inputMode = "link";
  let resolveReq, resolveTimer;
  function clearLinkPreview() {
    resolveReq?.abort();
    clearTimeout(resolveTimer);
    show("link-preview", false);
    $("link-preview-state").textContent = "";
    $("link-thumb").removeAttribute("src");
    show("link-thumb", false);
  }
  function setInputMode(mode) {
    inputMode = mode === "file" ? "file" : "link";
    const isLink = inputMode === "link";
    $("tab-link").setAttribute("aria-selected", String(isLink));
    $("tab-file").setAttribute("aria-selected", String(!isLink));
    show("panel-link", isLink);
    show("panel-file", !isLink);
    $("upload-state").textContent = "";
  }
  $("tab-link").onclick = () => setInputMode("link");
  $("tab-file").onclick = () => setInputMode("file");

  async function previewVideoLink() {
    const raw = fields.video_url.value.trim();
    const state = $("link-preview-state");
    clearLinkPreview();
    if (!raw) {
      state.textContent = "Paste an X, Bluesky, or direct MP4/WebM link first.";
      fields.video_url.focus();
      return;
    }
    resolveReq = new AbortController();
    const { signal } = resolveReq;
    state.textContent = "Checking link…";
    $("preview-link").disabled = true;
    try {
      const info = await api("/api/media/resolve", {
        method: "POST", signal, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: raw })
      });
      if (signal.aborted) return;
      state.textContent = info.requires_gemini && cloudMode() && !["gemini_api_key", "chatgpt_oauth"].includes(auth?.mode)
        ? "YouTube links analyze directly with a free Google Gemini key (or ChatGPT plan + pasted transcript)."
        : (info.requires_gemini && cloudMode() && auth?.mode === "chatgpt_oauth"
          ? "Paste the video’s transcript or captions below to analyze this YouTube link on your ChatGPT plan."
          : "");
      if ($("transcript-text") && !$("transcript-text").value.trim()) {
        if (info.transcript_text) $("transcript-text").value = info.transcript_text;
        else if (info.caption_text && info.provider !== "youtube") $("transcript-text").value = info.caption_text;
      }
      $("link-provider").textContent = info.provider_label || "Video";
      $("link-duration").textContent = info.duration_seconds ? time(info.duration_seconds) : "";
      $("link-speaker").textContent = info.speaker || info.title || "Video ready";
      $("link-caption").textContent = info.title && info.title !== info.speaker ? info.title : "";
      if (info.thumbnail_data_url && info.thumbnail_data_url.startsWith("data:image/jpeg;base64,")) {
        $("link-thumb").src = info.thumbnail_data_url;
        show("link-thumb", true);
      }
      if (!fields.speaker_label.value.trim() && info.speaker) fields.speaker_label.value = info.speaker;
      show("link-preview", true);
    } catch (error) {
      if (!signal.aborted) state.textContent = error.detail || "Couldn’t preview that link. Check the URL and try again.";
    } finally {
      if (!signal.aborted) $("preview-link").disabled = false;
    }
  }
  $("preview-link").onclick = previewVideoLink;
  fields.video_url.oninput = () => {
    clearLinkPreview();
    const val = fields.video_url.value.trim();
    if (/^(?:https:\/\/)?(?:www\.|mobile\.|m\.)?(?:x\.com|twitter\.com|bsky\.app|youtube\.com|youtu\.be)\//i.test(val) && val.length > 20) {
      resolveTimer = setTimeout(previewVideoLink, 450);
    }
  };
  fields.video_url.onkeydown = event => {
    if (event.key === "Enter" && !event.isComposing) {
      event.preventDefault();
      previewVideoLink();
    }
  };

  function resetForm() {
    form.reset();
    verifiedLookups.clear();
    clearSearch();
    clearLinkPreview();
    setInputMode("link");
    fields.enable_public_records.onchange();
    $("file-name").textContent = "Choose a video or drop it here";
    $("upload-state").textContent = "";
    for (const box of all("#studio details")) box.open = false;
  }
  fields.video.onchange = () => {
    if (fields.video.files[0]) setInputMode("file");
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
    const usingLink = inputMode === "link";
    const linkValue = fields.video_url.value.trim();
    if (usingLink) {
      if (!linkValue) {
        status.textContent = "Paste an X, Bluesky, or direct video link — or switch to Upload file.";
        fields.video_url.focus();
        return;
      }
      data.delete("video");
      data.set("video_url", linkValue);
      if (!cloud) {
        for (const name of ["prior_video", "baseline_video"]) {
          const file = fields[name].files[0];
          if (!file) data.delete(name);
          else if (!file.size || file.size > 150 * 1024 * 1024 || !/\.(mp4|mov|mkv|webm)$/i.test(file.name)) {
            status.textContent = file.name + " must be a nonempty MP4, MOV, MKV or WebM file up to 150 MB.";
            return;
          }
        }
      }
    } else {
      data.delete("video_url");
      const limit = (cloud ? 4 : 150) * 1024 * 1024;
      const format = cloud ? /\.(mp4|webm)$/i : /\.(mp4|mov|mkv|webm)$/i;
      for (const name of cloud ? ["video"] : ["video", "prior_video", "baseline_video"]) {
        const file = fields[name].files[0];
        if (!file && name !== "video") data.delete(name);
        else if (!file?.size || file.size > limit || !format.test(file.name)) {
          status.textContent = cloud ? (file?.size > limit ? trimVideo : "Choose an MP4 or WebM video with speech.")
            : (file?.name || "Video") + " must be a nonempty MP4, MOV, MKV or WebM file up to 150 MB.";
          return;
        }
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
    if (cloud && fields.auto_find_records) data.set("auto_find_records", String(Boolean(fields.auto_find_records.checked)));
    if (!automatic) data.delete("public_record_query");
    const activeLines = new Set(receipts.value.split(/\r?\n/).map(s => s.trim()).filter(Boolean));
    const chosenVerified = [...verifiedLookups.entries()]
      .filter(([entry]) => activeLines.has(entry))
      .map(([, meta]) => meta)
      .slice(0, 6);
    if (chosenVerified.length) data.set("verified_lookups", JSON.stringify(chosenVerified));
    $("inputs").disabled = true;
    const generation = owner;
    try {
      if (cloud && !usingLink) {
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
      status.textContent = usingLink
        ? (cloud ? "Fetching video link & reviewing against records…" : "Fetching video link…")
        : (cloud ? "Reviewing your video and checking the records…" : "Uploading video…");
      const job = await api("/api/analyze/upload", { method: "POST", body: data });
      if (generation !== owner) return;
      if (cloud) {
        if (!job.consumer_read?.receipt_card || !/^data:image\/png;base64,[A-Za-z0-9+/]+=*$/.test(job.receipt_card_png)) {
          status.textContent = "We couldn’t open this review. Check your OpenAI usage before trying again.";
          return;
        }
        if (usingLink) {
          const remote = url(job.video_url);
          tabVideos.set(job, remote ? remote.href : "");
        } else {
          tabVideos.set(job, URL.createObjectURL(data.get("video")));
        }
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
        const msg = failure.detail || (failure.status === 413 ? trimVideo
          : failure.status === 400 || failure.status === 422 ? "Check that your clip or link is public, playable, and within the size limit."
          : failure.status === 429 ? (auth?.mode === "chatgpt_oauth"
            ? "Your ChatGPT plan usage limit was reached. Check ChatGPT settings → Usage before trying again."
            : "OpenAI’s usage limit was reached. Check your API balance or try again later.")
          : "The review didn’t finish. Check your account usage before trying again.");
        status.replaceChildren(msg);
        if (failure.status === 429 && auth?.mode === "chatgpt_oauth") {
          const manage = url(auth?.manage_usage_url);
          if (manage) {
            const link = el("a", "Manage usage ↗", "text-link");
            link.href = manage.href;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            status.append(" ", link);
          }
        }
      } else {
        status.textContent = failure.detail || (failure.status === 400 || failure.status === 422
          ? "Check that each video or link plays and meets the size limits."
          : "The upload couldn’t be confirmed. Check My videos before trying again.");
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
      $("crop-viewer").close();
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
        "verdict", "record-count", "asked", "digest", "copy-state", "score", "band", "why", "channels", "cap",
        "channel-notes", "link-state"]) $(id).replaceChildren();
      for (const id of ["save", "save-preview", "save-json"]) $(id).removeAttribute("href");
      show("work", false);
    }
  }

  function releaseVideo(job) {
    const source = tabVideos.get(job);
    if (source) {
      if (source.startsWith("blob:")) URL.revokeObjectURL(source);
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
    transcribing: "Transcribing speech",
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
      info.replaceChildren(job.error_code === "usage_limit_reached"
        ? "Account usage limit reached. Check your plan or API balance."
        : job.error_code === "plan_not_eligible"
        ? "ChatGPT plan usage isn’t available for this account or workspace. Switch accounts or use an API key."
        : job.error_code === "plan_usage_unavailable"
        ? "ChatGPT plan usage is temporarily unavailable. Your sign-in is saved; try again shortly."
        : "The review failed. Check your video and account before uploading again.");
      if (job.error_code === "usage_limit_reached" && auth?.mode === "chatgpt_oauth") {
        const manage = url(auth?.manage_usage_url);
        if (manage) {
          const link = el("a", "Manage usage ↗", "text-link");
          link.href = manage.href;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          info.append(" ", link);
        }
      }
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
    else if (location.hash === "#explorer") dialogOpen("explorer");
    else if (location.hash === "#about") dialogOpen("about");
    else if (location.hash === "#library") dialogOpen("library");
    else if (location.hash === "#account") dialogOpen("account");
  }

  const mcpCommands = {
    url: "https://glass-house.app/api/mcp",
    codex: "codex mcp add glass-house --url https://glass-house.app/api/mcp",
    local: "uvx --from git+https://github.com/Aculeus-inc/glass-house glass-house-mcp",
  };
  for (const picker of all("[data-mcp-picker]")) {
    const code = picker.querySelector("[data-mcp-code]");
    const copyBtn = picker.querySelector("[data-copy]");
    const tabs = [...picker.querySelectorAll("[data-client]")];
    for (const tab of tabs) {
      tab.addEventListener("click", () => {
        const val = mcpCommands[tab.dataset.client] || mcpCommands.url;
        for (const t of tabs) t.setAttribute("aria-selected", String(t === tab));
        if (code) code.textContent = val;
        if (copyBtn) copyBtn.dataset.copy = val;
      });
    }
  }

  for (const btn of all("[data-copy]")) {
    btn.addEventListener("click", async () => {
      const value = btn.dataset.copy || "";
      if (!value) return;
      const original = btn.textContent;
      try {
        await navigator.clipboard.writeText(value);
        btn.textContent = "Copied";
      } catch {
        btn.textContent = "Select to copy";
      }
      setTimeout(() => { btn.textContent = original; }, 1800);
    });
  }

  function openSharedCard() {
    const match = location.hash.match(/^#card=([A-Za-z0-9_-]{8,4096})$/);
    if (!match) return false;
    try {
      const b64 = match[1].replace(/-/g, "+").replace(/_/g, "/");
      const bin = atob(b64 + "=".repeat((4 - (b64.length % 4)) % 4));
      const bytes = Uint8Array.from(bin, ch => ch.charCodeAt(0));
      const payload = JSON.parse(new TextDecoder().decode(bytes));
      if (!payload || typeof payload !== "object" || !payload.s || !payload.q) return false;
      const box = $("shared-card-body");
      box.replaceChildren();
      const head = el("div", null, "shared-head");
      const verdictText = String(payload.v || "RECEIPT CARD");
      const vLow = verdictText.toLowerCase();
      const tone = (vLow.includes("conflict") || vLow.includes("contradict")) ? " is-contradicts" : vLow.includes("match") ? " is-matches" : vLow.includes("dodg") ? " is-dodged" : "";
      head.append(el("span", verdictText, "badge" + tone));
      if (typeof payload.p === "number") head.append(el("span", Math.round(payload.p) + "% evidence score", "hint"));
      box.append(head);
      box.append(el("h3", String(payload.s) + (payload.e ? " · " + String(payload.e) : "")));
      if (payload.t) box.append(el("p", "Timestamp: " + String(payload.t), "hint"));
      paragraph(box, "On tape", "“" + String(payload.q) + "”");
      if (payload.c) {
        const citeRow = el("p");
        citeRow.append(el("strong", "Primary record: "), citation(String(payload.c), String(payload.u || "")));
        box.append(citeRow);
      }
      if (payload.b) paragraph(box, "Strongest fair alternative reading", String(payload.b));
      if (payload.f) paragraph(box, "Follow-up question", String(payload.f));
      if (payload.h) box.append(el("p", "SHA-256 fingerprint", "hint"), el("code", String(payload.h), "shared-hash"));
      $("shared-card-copy").onclick = async () => {
        const btn = $("shared-card-copy");
        try {
          await navigator.clipboard.writeText(location.href);
          btn.textContent = "Link copied";
        } catch {
          btn.textContent = "Copy from address bar";
        }
        setTimeout(() => { btn.textContent = "Copy share link"; }, 1800);
      };
      dialogOpen("shared-card");
      return true;
    } catch {
      return false;
    }
  }
  window.addEventListener("hashchange", () => openSharedCard());

  const data = initial("samples");
  if (Array.isArray(data)) archive(data);
  else loadSamples();
  startAuth();
  openSharedCard();
})();
