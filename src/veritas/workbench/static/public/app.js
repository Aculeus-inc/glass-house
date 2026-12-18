"use strict";

const $ = id => document.getElementById(id);
const usage = "https://chatgpt.com/settings/usage";
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const list = value => Array.isArray(value) ? value : [];

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#" + name);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

function button(label, action, className = "link") {
  const node = element("button", label, className);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function visit(node) {
  node.focus({ preventScroll: true });
  node.scrollIntoView({ behavior: reduced.matches ? "instant" : "smooth", block: "start" });
}

function mediaUrl(value) {
  if (typeof value !== "string" || !value || !URL.canParse(value, location.href)) return "";
  const url = new URL(value, location.href);
  return (url.protocol === "https:" || (url.protocol === "http:" && url.origin === location.origin))
    && !url.username && !url.password ? url.href : "";
}

function picture(url) {
  const img = element("img");
  img.alt = "";
  img.loading = "lazy";
  img.referrerPolicy = "no-referrer";
  img.onerror = () => img.remove();
  img.src = url;
  return img;
}

function stamp(seconds) {
  const t = Number.isFinite(+seconds) ? Math.max(0, Math.floor(seconds)) : 0;
  return Math.floor(t / 60) + ":" + String(t % 60).padStart(2, "0");
}

let toastTimer;
function toast(message) {
  clearTimeout(toastTimer);
  $("toast").textContent = message;
  toastTimer = setTimeout(() => { $("toast").textContent = ""; }, 5500);
}

async function request(path, method = "GET", body) {
  const options = { method, cache: "no-store", credentials: "same-origin", redirect: "error" };
  if (body instanceof FormData) options.body = body;
  else if (body) {
    options.body = JSON.stringify(body);
    options.headers = { "Content-Type": "application/json" };
  }
  const response = await fetch("/api/" + path, options);
  const data = response.status === 204 ? {} : await response.json().catch(() => null);
  if (!response.ok || !data) {
    const error = new Error("Request failed");
    error.status = response.status;
    error.code = data?.error_code || data?.detail?.error_code;
    throw error;
  }
  return data;
}

const menu = $("menu");
function closeMenu() { menu.setAttribute("aria-expanded", "false"); }
menu.onclick = () => menu.setAttribute("aria-expanded", String(menu.getAttribute("aria-expanded") !== "true"));
document.addEventListener("click", event => {
  if (!menu.contains(event.target)) closeMenu();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
    closeMenu();
    menu.focus();
  }
});

const connect = $("connect");
const welcome = $("welcome");
let account = {};
let mode = "";
let pendingMode = "";
let accountVersion = 0;
const main = { slot: $("main-slot") };
const extra = { slot: $("extra-slot") };
const jobs = new Set();
let active = null;
let myRead = null;
let viewingSample = false;
let removing = false;

for (const dialog of [connect, welcome]) {
  dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right ||
        event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });
}
connect.querySelector(".close").onclick = () => connect.close();
connect.onclose = () => { $("key").value = ""; };

function methods() {
  const available = account.oauth_available ?? account.openai_oauth_available;
  $("plan").hidden = available === false;
  $("pending").hidden = available !== false;
  $("local").hidden = account.local_codex_available !== true;
}

function openAccount(switching = false, preferKey = false) {
  $("account-error").textContent = "";
  $("before-logout").hidden = !jobs.size;
  $("profile").hidden = !mode || switching;
  $("methods").hidden = !$("profile").hidden;
  methods();
  if (!connect.open) connect.showModal();
  if (!$("profile").hidden) $("switch").focus();
  else if (preferKey || $("plan").hidden) $("key").focus();
  else $("oauth").focus();
}

function renderAccount(status) {
  account = status;
  const kind = account.mode || account.auth_mode;
  if (kind === "api_key") mode = "key";
  else if (kind === "local_codex") mode = "local";
  else if (["chatgpt_oauth", "openai_oauth", "oauth", "chatgpt"].includes(kind)) {
    mode = account.plan_sharing_enabled === false ? "identity" : "plan";
  } else mode = "";

  const labels = {
    key: "API key connected", local: "Local ChatGPT ready",
    plan: "Using ChatGPT plan", identity: "Signed in without plan access"
  };
  const nav = $("account");
  const billing = $("billing");
  nav.className = mode ? "connected" : "chat-button";
  nav.replaceChildren();
  if (!mode) nav.append(icon("chat"));
  nav.append(element("span", mode ? account.email || labels[mode] : "Continue with ChatGPT"));
  $("identity").textContent = [account.email, labels[mode]].filter(Boolean).join(" · ");
  $("profile").querySelector(".usage").hidden = mode !== "plan";
  if (mode === "plan") {
    const link = element("a", "Manage usage", "usage");
    link.href = usage;
    link.target = "_blank";
    link.rel = "noopener";
    billing.replaceChildren(icon("chat"), " Using ChatGPT plan ", link);
  } else if (mode === "key") {
    billing.replaceChildren("Using your OpenAI API key ", button("Switch", () => openAccount(true)));
  } else if (mode === "local") {
    billing.replaceChildren("Using local ChatGPT session ", button("Account", () => openAccount()));
  } else {
    billing.replaceChildren("Sign in with ChatGPT or add an API key to run your own videos ",
      button("Connect", () => openAccount(true, mode === "identity")));
  }
  if (connect.open) {
    methods();
    if ($("plan").hidden && document.activeElement !== $("key")) $("key").focus();
  }
  if (account.first_sign_in_confirmation_needed === true && !welcome.open) {
    if (connect.open) connect.close();
    $("welcome-error").textContent = "";
    welcome.showModal();
  }
}

async function refreshAccount() {
  const version = ++accountVersion;
  const status = await request("auth/status");
  if (version === accountVersion) renderAccount(status);
}

function resumeUpload() {
  if (!pendingMode || welcome.open || !mode || mode === "identity") return;
  const requested = pendingMode;
  pendingMode = "";
  if (main.file && !active) {
    $("analyze").focus();
    toast(requested === "force_full" ? "Connected. Choose Run full check anyway to continue." :
      "Connected. Your video is ready to analyze.");
    if (requested === "force_full" && !$("force").hidden) visit($("force"));
  }
}

async function updateAccount(path, body) {
  const dialog = path === "confirm-welcome" ? welcome : connect;
  const error = dialog === welcome ? $("welcome-error") : $("account-error");
  error.textContent = "";
  const controls = dialog.querySelectorAll("button:not(.close), input");
  controls.forEach(control => { control.disabled = true; });
  ++accountVersion;
  try {
    await request("auth/" + path, "POST", body);
    if (dialog.open) dialog.close();
    if (path === "logout") {
      pendingMode = "";
      renderAccount({ ...account, mode: "none", email: null, first_sign_in_confirmation_needed: false });
      toast("Account disconnected.");
    }
    await refreshAccount();
    if (path !== "logout") {
      $("limit").hidden = true;
      resumeUpload();
    }
  } catch {
    const message = path === "api-key" ? "We couldn’t connect. Check your key and try again." :
      "We couldn’t update your account. Please try again.";
    if (dialog.open) error.textContent = message;
    else toast(message);
  } finally {
    controls.forEach(control => { control.disabled = false; });
    if (dialog.open) (dialog === welcome ? $("confirm") : $("key")).focus();
  }
}

$("account").onclick = () => openAccount();
$("billing").querySelector("button").onclick = () => openAccount();
$("switch").onclick = () => openAccount(true);
$("switch-key").onclick = () => openAccount(true, true);
$("local").onclick = () => updateAccount("use-local-codex");
$("logout").onclick = () => updateAccount("logout");
$("confirm").onclick = () => updateAccount("confirm-welcome");
$("key-form").onsubmit = event => {
  event.preventDefault();
  const key = $("key").value.trim();
  $("key").value = "";
  if (key) updateAccount("api-key", { api_key: key });
  else $("account-error").textContent = "Enter your OpenAI API key.";
};

const authMessages = new Map([
  ["connected", "Your OpenAI account is connected."],
  ["identity_only", "You’re signed in. Add an API key to run a read without plan access."],
  ["denied", "Sign-in canceled. You can still explore the samples."],
  ["error", "Sign-in didn’t finish. Please try again."]
]);

// When there is work to preserve, keep the files in this tab, never in browser storage.
let signInWindow;
let watchSignIn;
const authChannel = typeof BroadcastChannel === "function" ? new BroadcastChannel("calmtell-sign-in") : null;
async function finishSignIn(result) {
  clearInterval(watchSignIn);
  signInWindow = null;
  $("oauth").disabled = false;
  if (connect.open) connect.close();
  if (authMessages.has(result)) toast(authMessages.get(result));
  try {
    await refreshAccount();
    if (result === "identity_only" || mode === "identity") openAccount(true, true);
    else if (result !== "denied" && result !== "error") resumeUpload();
  } catch {
    toast("We couldn’t check the connection. Please try again.");
  }
}
if (authChannel) authChannel.onmessage = event => {
  if (signInWindow && authMessages.has(event.data)) finishSignIn(event.data);
};

$("oauth").onclick = async () => {
  const preserve = Boolean(main.file || extra.file || $("notes").value || jobs.size);
  $("account-error").textContent = "";
  if (signInWindow && !signInWindow.closed) {
    signInWindow.focus();
    return;
  }
  if (preserve) {
    signInWindow = window.open("about:blank", "_blank", "popup,width=525,height=740");
    if (!signInWindow) {
      $("account-error").textContent = "Allow a sign-in window to keep this video here, or use an API key.";
      return;
    }
    signInWindow.opener = null;
    signInWindow.document.title = "Connecting to OpenAI";
    signInWindow.document.body.textContent = "Opening ChatGPT…";
    try {
      signInWindow.sessionStorage.setItem("calmtell-sign-in", "popup");
    } catch {
      signInWindow.close();
      signInWindow = null;
      $("account-error").textContent = "Allow site data for sign-in, or use an API key.";
      return;
    }
  }
  $("oauth").disabled = true;
  try {
    const { authorize_url } = await request("auth/openai/start", "POST");
    const url = new URL(authorize_url);
    if (url.origin !== "https://auth.openai.com" || url.username || url.password) throw new Error("Invalid destination");
    if (!preserve) return location.assign(url.href);
    signInWindow.location.replace(url.href);
    watchSignIn = setInterval(() => {
      if (signInWindow?.closed) finishSignIn();
    }, 1000);
    connect.close();
  } catch {
    signInWindow?.close();
    signInWindow = null;
    $("oauth").disabled = false;
    $("account-error").textContent = "We couldn’t open ChatGPT. Try again or use an API key.";
  }
};

function start() {
  const url = new URL(location.href);
  const denied = url.searchParams.get("error") === "access_denied";
  const result = denied ? "denied" : url.searchParams.get("auth");
  if (result !== null) {
    if (denied) url.searchParams.delete("error");
    url.searchParams.delete("auth");
    history.replaceState(history.state, "", url);
    if (authMessages.has(result)) toast(authMessages.get(result));
  }
  try {
    if (sessionStorage.getItem("calmtell-sign-in") === "popup") {
      sessionStorage.removeItem("calmtell-sign-in");
      if (authMessages.has(result)) authChannel?.postMessage(result);
      window.close();
      return;
    }
  } catch {
    toast("Allow site data to stay signed in.");
  }
  refreshAccount().catch(() => toast("We couldn’t check your account. You can still choose a sample."));
  loadSamples();
}

function controls() {
  const busy = Boolean(active || removing);
  $("inputs").disabled = busy;
  $("analyze").disabled = busy || !main.file;
  $("actions").hidden = Boolean(active);
  $("working").hidden = !active;
  $("saved").hidden = Boolean(active) || !jobs.size;
  $("return-read").hidden = !myRead;
  $("force").disabled = busy || !main.file || main.file !== myRead?.file;
  $("add-clip").disabled = busy;
  $("delete").disabled = busy;
  $("delete").textContent = jobs.size > 1 ? "Delete all my uploads (" + jobs.size + ")" : "Delete my video";
  $("clear").textContent = viewingSample ? "Clear sample" :
    jobs.size > 1 ? "Delete all " + jobs.size + " uploads and analyze another video" : "Delete and analyze another video";
  $("clear").disabled = !viewingSample && busy;
  $("account").disabled = busy;
}

function selectFile(item, file) {
  if (active || removing) return;
  $("problem").textContent = "";
  if (file && (!/\.(mp4|mov|webm)$/i.test(file.name) || !file.size || file.size > 150 * 1024 * 1024)) {
    $("problem").textContent = "Choose a non-empty MP4, MOV, or WebM file up to 150 MB.";
    return;
  }
  pendingMode = "";
  item.cleanup?.();
  item.file = file;
  const drop = item.slot.querySelector(".drop");
  const selection = item.slot.querySelector(".selection");
  drop.hidden = Boolean(file);
  selection.hidden = !file;
  selection.replaceChildren();
  controls();
  if (!file) {
    drop.focus({ preventScroll: true });
    return;
  }
  const size = file.size < 104858 ? Math.ceil(file.size / 1024) + " KB" :
    (file.size / 1048576).toFixed(1) + " MB";
  const label = element("span", file.name);
  const meta = element("small", size);
  label.append(meta);
  const remove = button(null, () => selectFile(item, null), "icon-button");
  remove.setAttribute("aria-label", "Remove " + file.name);
  remove.append(icon("cross"));
  selection.append(icon("film"), label, remove);
  remove.focus({ preventScroll: true });

  const video = element("video");
  video.preload = "metadata";
  const url = URL.createObjectURL(file);
  item.cleanup = () => {
    video.onloadedmetadata = video.onerror = null;
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
    item.cleanup = null;
  };
  video.onloadedmetadata = () => {
    if (Number.isFinite(video.duration)) meta.textContent = stamp(video.duration) + " · " + size;
    item.cleanup();
  };
  video.onerror = item.cleanup;
  video.src = url;
}

for (const item of [main, extra]) {
  const slot = item.slot;
  const input = slot.querySelector("input");
  slot.querySelector(".drop").onclick = () => input.click();
  input.onchange = () => {
    if (input.files.length) selectFile(item, input.files[0]);
    input.value = "";
  };
  slot.ondragover = event => {
    event.preventDefault();
    if (!active && !removing) slot.classList.add("over");
  };
  slot.ondragleave = event => {
    if (!slot.contains(event.relatedTarget)) slot.classList.remove("over");
  };
  slot.ondrop = event => {
    event.preventDefault();
    slot.classList.remove("over");
    if (active || removing) return;
    const files = event.dataTransfer.files;
    if (files.length === 1) selectFile(item, files[0]);
    else $("problem").textContent = "Drop one video at a time.";
  };
}
$("compare").querySelector("summary").onclick = event => {
  if (active || removing) event.preventDefault();
};
$("compare").ontoggle = () => {
  if (!$("compare").open && extra.file) selectFile(extra, null);
};

function reportFailure(code, modeRequested) {
  if (code === "usage_limit_reached") {
    $("limit").hidden = false;
    visit($("limit").querySelector("a"));
  } else if (["auth_required", "plan_sharing_required"].includes(code)) {
    pendingMode = modeRequested;
    openAccount(true, code === "plan_sharing_required");
  } else {
    $("problem").textContent = "We couldn’t finish this read. Check that your video plays and try again.";
  }
}

const jobPath = id => "analyze/jobs/" + encodeURIComponent(id);
async function deleteJob(id) {
  await request(jobPath(id), "DELETE");
  jobs.delete(id);
}

function finish(job) {
  clearTimeout(job.timer);
  active = null;
  controls();
}

async function cancel() {
  const job = active;
  if (!job || job.cancelling) return;
  job.cancelling = true;
  clearTimeout(job.timer);
  $("cancel").disabled = true;
  $("stage").textContent = "Canceling…";
  // The server needs to issue an id before the upload can be removed.
  if (!job.id) return;
  try {
    await deleteJob(job.id);
    finish(job);
    toast("Video read canceled.");
  } catch {
    job.cancelling = false;
    $("cancel").disabled = false;
    $("problem").textContent = "We couldn’t cancel. Please try again.";
    schedule(job);
  }
}

function schedule(job) {
  clearTimeout(job.timer);
  job.timer = setTimeout(() => poll(job), 1500);
}

function progress(data) {
  const pct = Math.min(100, Math.max(0, Number(data.progress_pct) || 0));
  const steps = [
    "Checking video length...", "Listening to voice & watching expression...",
    "Reviewing both sides...", "Preparing your read..."
  ];
  const label = String(data.stage_label || "");
  const index = pct < 25 ? 0 : pct < 70 ? 1 : pct < 90 ? 2 : 3;
  const friendly = /^(checking video length|listening to voice|reviewing both sides|preparing your read|preparing video|queued|watching the video|reading your clip|listening to the clip|checking your video|watching expression)/i;
  $("stage").textContent = (friendly.test(label) ? label : steps[index]) + " " + Math.round(pct) + "%";
  $("progress").value = pct;
}

async function poll(job) {
  let data;
  try {
    data = await request(jobPath(job.id));
  } catch (error) {
    if (job !== active || job.cancelling) return;
    if (error.status === 401 || error.status === 404) {
      finish(job);
      reportFailure(error.status === 401 ? "auth_required" : "", job.mode);
    } else {
      $("stage").textContent = "Checking your connection. We’ll try again…";
      schedule(job);
    }
    return;
  }
  if (job !== active || job.cancelling) return;
  if (["queued", "running"].includes(data.status)) {
    progress(data);
    schedule(job);
    return;
  }
  finish(job);
  if (data.status === "completed" && data.consumer_read) {
    myRead = {
      title: job.file.name, file: job.file, id: job.id, read: data.consumer_read,
      video_url: data.video_url, duration_seconds: data.duration_seconds ?? data.intake_preview?.duration_seconds
    };
    showRead(myRead, false);
  } else if (data.status === "cancelled") {
    jobs.delete(job.id);
    controls();
    toast("Video read canceled.");
  } else reportFailure(data.error_code, job.mode);
}

async function analyze(analysisMode) {
  if (!main.file || active || removing) return;
  if (!mode || mode === "identity") {
    pendingMode = analysisMode;
    openAccount(true, mode === "identity");
    return;
  }
  if (account.first_sign_in_confirmation_needed) {
    pendingMode = analysisMode;
    welcome.showModal();
    return;
  }
  const body = new FormData();
  body.append("video", main.file);
  if (extra.file && $("compare").open) body.append("baseline_video", extra.file);
  body.append("notes", $("notes").value.trim());
  body.append("analysis_mode", analysisMode);
  const job = { mode: analysisMode, file: main.file };
  active = job;
  $("problem").textContent = "";
  $("limit").hidden = true;
  $("cancel").disabled = false;
  $("progress").removeAttribute("value");
  $("stage").textContent = "Sending your video…";
  controls();
  visit($("cancel"));
  try {
    const data = await request("analyze/upload", "POST", body);
    if (!data.job_id || !/^[\w-]+$/.test(data.job_id)) throw new Error("Missing video");
    job.id = data.job_id;
    jobs.add(job.id);
    if (job.cancelling) {
      job.cancelling = false;
      return cancel();
    }
    progress(data);
    schedule(job);
  } catch (error) {
    finish(job);
    reportFailure(error.status === 401 ? "auth_required" : error.code, analysisMode);
  }
}

$("studio").onsubmit = event => {
  event.preventDefault();
  analyze("auto");
};
$("cancel").onclick = cancel;
$("force").onclick = () => analyze("force_full");
$("add-clip").onclick = () => {
  $("compare").open = true;
  if (!main.file) return visit(main.slot.querySelector(".drop"));
  visit(extra.slot.querySelector(extra.file ? ".icon-button" : ".drop"));
};
$("return-read").onclick = () => showRead(myRead, false);

async function deleteUploads() {
  if (active || removing) return;
  removing = true;
  controls();
  const result = await Promise.allSettled([...jobs].map(deleteJob));
  removing = false;
  if (myRead && !jobs.has(myRead.id)) {
    myRead = null;
    if (!viewingSample) closeRead();
  }
  controls();
  if (result.some(item => item.status === "rejected")) {
    toast("We couldn’t delete every upload. Check your account and try again.");
    return;
  }
  selectFile(extra, null);
  selectFile(main, null);
  $("compare").open = false;
  $("limit").hidden = true;
  $("notes").value = "";
  visit(main.slot.querySelector(".drop"));
  toast("Your uploads have been deleted.");
}
$("delete").onclick = deleteUploads;

const player = $("player");
const timeline = $("timeline");
const verdicts = {
  consistent: ["Looks consistent", "The moments in this clip fit together. They can’t tell us whether a statement is true."],
  too_close: ["Too close to call", "There’s more than one way to understand this clip. A longer conversation may help."],
  closer_look: ["Worth a closer look", "Some changes stand out. Replay them in context and consider what else could explain them."]
};
let points = [];
let duration = 0;
let current = -1;
let sampleButton;

function highlight(index) {
  if (current === index) return;
  for (const i of [current, index]) {
    const point = points[i];
    if (!point) continue;
    point.row.setAttribute("aria-pressed", String(i === index));
    point.tick.setAttribute("aria-pressed", String(i === index));
  }
  current = index;
}

function positionTicks() {
  if ($("read").hidden) return;
  const width = timeline.clientWidth;
  const ends = [];
  for (const point of points) {
    const fraction = duration ? Math.min(1, point.start / duration) : 0;
    const x = fraction * width;
    let lane = ends.findIndex(end => end <= x);
    if (lane < 0) lane = ends.length;
    ends[lane] = x + 31;
    point.tick.style.left = fraction * 100 + "%";
    point.tick.style.top = lane * 40 + "px";
    point.tick.classList.toggle("start", fraction < .33);
    point.tick.classList.toggle("end", fraction > .67);
  }
  timeline.style.height = Math.max(1, ends.length) * 40 + "px";
  $("duration").textContent = duration ? stamp(duration) : "";
}

new ResizeObserver(positionTicks).observe(timeline);
player.ondurationchange = () => {
  if (Number.isFinite(player.duration) && player.duration > 0) {
    duration = player.duration;
    positionTicks();
  }
};
player.ontimeupdate = () => {
  $("elapsed").textContent = stamp(player.currentTime);
  const t = player.currentTime;
  const selected = points[current];
  if (selected && t >= selected.start && t < selected.end) return;
  highlight(points.findLastIndex(point => t >= point.start && t < point.end));
};
player.onerror = () => {
  $("media-note").textContent = "This video couldn’t play. You can still explore the read below.";
};

function seek(index) {
  highlight(index);
  if (!player.hasAttribute("src") || player.error) return;
  player.currentTime = points[index].start;
  const source = player.src;
  player.play().catch(error => {
    if (error.name !== "AbortError" && player.src === source) {
      $("media-note").textContent = "Press play to watch this moment.";
    }
  });
}

function moment(data, index, tone) {
  const start = Math.max(0, Number(data.start_sec) || 0);
  const end = Math.max(start, Number(data.end_sec) || start);
  const range = stamp(start) + " – " + stamp(end);
  const title = data.title || "Replay this moment";
  const tag = String(data.channel_label || data.channel || "").toLowerCase();
  const channel = new Map([["expression", "Expression"], ["voice", "Voice"], ["wording", "Wording"]]).get(tag) || "Timing";
  const jump = () => seek(index);
  const row = button(null, jump, "moment paper");
  const detail = element("span");
  const meta = element("span", null, "row");
  meta.append(element("time", range), channel);
  detail.append(meta, element("strong", title), element("span", data.detail));
  row.append(detail);
  const crop = mediaUrl(data.crop_url);
  if (crop) row.append(picture(crop));
  row.id = "moment-" + index;
  row.setAttribute("aria-pressed", "false");
  $("moments").append(row);

  const tick = button(null, jump, "tick " + tone);
  tick.setAttribute("aria-controls", row.id);
  tick.setAttribute("aria-pressed", "false");
  tick.setAttribute("aria-label", stamp(start) + " " + title);
  tick.append(element("span", title));
  timeline.append(tick);
  return { row, tick, start, end: Math.max(start + .5, end) };
}

function closeRead() {
  player.pause();
  player.removeAttribute("src");
  player.removeAttribute("poster");
  player.load();
  $("read").hidden = true;
  $("moments").replaceChildren();
  timeline.replaceChildren();
  current = -1;
  points = [];
  viewingSample = false;
}

function showRead(clip, sample) {
  closeRead();
  viewingSample = sample;
  const read = clip.read || clip.consumer_read;
  const tone = Object.hasOwn(verdicts, read.verdict_key) ? read.verdict_key : "too_close";
  $("read-title").textContent = clip.title || "Your video";
  $("sample-tag").hidden = !sample;
  $("verdict").className = tone;
  timeline.className = tone;
  $("moments").className = tone;
  $("verdict-label").textContent = verdicts[tone][0];
  $("confidence").textContent = read.confidence_label || "Not enough to call";
  $("summary").textContent = read.summary || verdicts[tone][1];
  $("hold").hidden = read.short_clip_holdback !== true;
  $("reason").textContent = read.holdback_reason ||
    "This clip is short. Without a clip of everyday conversation, it’s hard to know what’s unusual for this person.";
  $("force").hidden = sample;
  $("add-clip").textContent = sample ? "Try your own video with a normal-talking clip" : "Add a normal-talking clip";
  $("tip").textContent = read.baseline_tip || "";
  $("stood").replaceChildren(...list(read.what_stood_out).map(text => element("li", text)));
  $("nerves").replaceChildren(...list(read.could_be_nerves).map(text => element("li", text)));
  points = list(read.moments).filter(Boolean).slice().sort((a, b) => a.start_sec - b.start_sec)
    .map((data, index) => moment(data, index, tone));
  $("watch").hidden = timeline.hidden = !points.length;
  duration = Number(clip.duration_seconds) || Math.max(0, ...points.map(point => point.end));
  $("elapsed").textContent = "0:00";
  $("media-note").textContent = "";
  const src = mediaUrl(clip.video_url);
  const poster = mediaUrl(clip.poster_url);
  if (poster) player.poster = poster;
  if (src) player.src = src;
  else player.onerror();
  $("read").hidden = false;
  controls();
  positionTicks();
  visit($("read"));
}

$("clear").onclick = () => {
  if (!viewingSample) return deleteUploads();
  closeRead();
  visit(sampleButton);
};

function sampleCard(clip) {
  const card = button(null, () => {
    sampleButton = card;
    showRead(clip, true);
  }, "sample paper");
  const preview = element("span", null, "preview");
  preview.append(icon("film"));
  const poster = mediaUrl(clip.poster_url);
  const src = mediaUrl(clip.video_url);
  if (poster) preview.append(picture(poster));
  else if (src) {
    const video = element("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "metadata";
    video.setAttribute("aria-hidden", "true");
    video.onerror = () => video.remove();
    video.src = src + (src.includes("#") ? "" : "#t=0.1");
    preview.append(video);
  }
  if (clip.duration_seconds > 0) preview.append(element("time", stamp(clip.duration_seconds)));
  const copy = element("span");
  copy.append(element("strong", clip.title), element("small", clip.subtitle),
    element("span", "View sample read", "sample-action"));
  card.append(preview, copy);
  return card;
}

async function loadSamples() {
  const choices = $("choices");
  choices.textContent = "Loading clips…";
  try {
    const response = await request("samples");
    const clips = list(response.samples || response).filter(clip => clip?.read || clip?.consumer_read);
    if (clips.length) {
      choices.replaceChildren(...clips.slice(0, 4).map(sampleCard));
      return;
    }
  } catch {
    choices.textContent = "";
  }
  const message = element("p", "Samples are unavailable right now. ", "sample-state");
  message.append(button("Try again", loadSamples));
  choices.replaceChildren(message);
}

start();
