"use strict";

const $ = id => document.getElementById(id);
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

function button(label, action, className = "") {
  const node = element("button", label, className);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function reveal(node) {
  node.scrollIntoView({ behavior: reduced.matches ? "instant" : "smooth", block: "nearest" });
}

function cleanText(value) {
  return typeof value === "string" ? value.trim() : "";
}

function descriptions(values) {
  return list(values).map(item => cleanText(item?.description || item?.label || item?.text || item)).filter(Boolean);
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
let accountVersion = 0;
let active = null;
let removing = false;
let historyVersion = 0;
let historyLoaded = false;
let currentClip = null;
let lastUpload = null;
let samples = [];
let selected = 0;
let fixture = "normal";

for (const dialog of document.querySelectorAll("dialog")) {
  dialog.addEventListener("keydown", event => {
    if (event.key !== "Tab") return;
    const items = [...dialog.querySelectorAll("a, button:enabled, input:enabled")]
      .filter(node => node.getClientRects().length);
    const first = items[0];
    const last = items.at(-1);
    if (!items.length || document.activeElement === (event.shiftKey ? first : last)) {
      event.preventDefault();
      (event.shiftKey ? last : first)?.focus();
    }
  });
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
  else if (kind === "local_codex" && account.local_codex_available === true) mode = "local";
  else if (["chatgpt_oauth", "openai_oauth", "oauth", "chatgpt"].includes(kind)) {
    mode = account.plan_sharing_enabled === false ? "identity" : "plan";
  } else mode = "";

  const mask = cleanText(status.api_key_masked);
  const labels = {
    key: /^\.{3}[\w-]{4}$/.test(mask) ? "API key " + mask : "API key connected",
    local: "Local ChatGPT ready", plan: "Using ChatGPT plan", identity: "Signed in"
  };
  const nav = $("account");
  nav.classList.toggle("connected", Boolean(mode));
  nav.replaceChildren();
  if (!mode) nav.append(icon("chat"));
  nav.append(element("span", labels[mode] || "Continue with ChatGPT"));
  $("identity").textContent = [status.email, labels[mode]].filter(Boolean).join(" · ");
  $("billing").textContent = mode === "identity" ? "Plan access needed" : labels[mode] || "Sign in to analyze";
  methods();
  if (connect.open && $("plan").hidden && document.activeElement === $("oauth")) $("key").focus();
  if (status.first_sign_in_confirmation_needed === true && mode === "plan") {
    connect.close();
    $("welcome-error").textContent = "";
    if (!welcome.open) welcome.showModal();
  }
  historyLoaded = false;
  if (!$("intake").hidden) loadJobs();
}

async function refreshAccount() {
  const version = ++accountVersion;
  const status = await request("auth/status");
  if (version === accountVersion) renderAccount(status);
}

function clearPrivate() {
  savedScreen = null;
  $("remove").close();
  $("remove-message").textContent = "";
  $("delete").onclick = null;
  historyVersion++;
  historyLoaded = false;
  $("jobs").replaceChildren();
  lastUpload = null;
  if (currentClip?.job_id) showSample(selected);
}

async function updateAccount(path, body) {
  const dialog = path === "confirm-welcome" ? welcome : connect;
  const error = dialog === welcome ? $("welcome-error") : $("account-error");
  error.textContent = "";
  const fields = dialog.querySelectorAll("button:not(.close), input");
  fields.forEach(control => { control.disabled = true; });
  ++accountVersion;
  try {
    const status = await request("auth/" + path, "POST", body);
    dialog.close();
    if (path !== "confirm-welcome") clearPrivate();
    if (path === "logout") {
      resetForm();
      toast(status.warning ? "Signed out here. Check the connection in ChatGPT settings." : "Signed out.");
    }
    if (status.mode || status.auth_mode) renderAccount(status);
    else await refreshAccount();
    $("limit").hidden = true;
    if (path !== "logout" && !welcome.open && !$("intake").hidden) $("analyze").focus();
  } catch {
    const message = path === "api-key" ? "Check your API key and try again." :
      "We couldn’t update your account. Please try again.";
    if (dialog.open) error.textContent = message;
    else toast(message);
  } finally {
    fields.forEach(control => { control.disabled = false; });
    if (dialog.open) (dialog === welcome ? $("confirm") : $("key")).focus();
  }
}

$("account").onclick = () => openAccount();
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
const authChannel = typeof BroadcastChannel === "function" ? new BroadcastChannel("fivetell-sign-in") : null;
async function finishSignIn(result) {
  clearInterval(watchSignIn);
  signInWindow = null;
  $("oauth").disabled = false;
  if (connect.open) connect.close();
  if (authMessages.has(result)) toast(authMessages.get(result));
  try {
    if (result === "connected" || result === "identity_only") clearPrivate();
    await refreshAccount();
    if (result === "identity_only" || mode === "identity") openAccount(true, true);
    else if (!welcome.open && !$("intake").hidden) $("analyze").focus();
  } catch {
    toast("We couldn’t check the connection. Please try again.");
  }
}
if (authChannel) authChannel.onmessage = event => {
  if (signInWindow && authMessages.has(event.data)) finishSignIn(event.data);
};

$("oauth").onclick = async () => {
  const preserve = Boolean(main.file || extra.file || $("question").value || currentClip?.job_id);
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
      signInWindow.sessionStorage.setItem("fivetell-sign-in", "popup");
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
    if (sessionStorage.getItem("fivetell-sign-in") === "popup") {
      sessionStorage.removeItem("fivetell-sign-in");
      if (authMessages.has(result)) authChannel?.postMessage(result);
      window.close();
      return;
    }
  } catch {
    toast("Allow site data to stay signed in.");
  }
  const hydratedAuth = $("initial-auth");
  let authBootstrapped = false;
  if (hydratedAuth) {
    try {
      const status = JSON.parse(hydratedAuth.textContent || "null");
      if (status && typeof status === "object") {
        renderAccount(status);
        if (!welcome.open && result === "identity_only") openAccount(true, true);
        authBootstrapped = true;
      }
    } catch {
      authBootstrapped = false;
    }
  }
  if (!authBootstrapped) {
    refreshAccount().then(() => {
      if (!welcome.open && result === "identity_only") openAccount(true, true);
    }).catch(() => toast("We couldn’t check your account. You can still explore the clips."));
  }
  const requested = url.searchParams.get("ds_fixture");
  const hydrated = $("initial-samples");
  if (hydrated) {
    try {
      const parsed = JSON.parse(hydrated.textContent || "[]");
      samples = list(parsed.samples || parsed).filter(clip => clip?.consumer_read || clip?.read).slice(0, 4);
    } catch {
      samples = [];
    }
  }
  if (requested === "worst" || requested === "empty") window.__DS_STRESS__(requested);
  else if (samples.length) displaySamples(samples);
  else loadSamples();
}

// Files stay in this tab until the user explicitly starts a read.
const main = fileSlot("main-slot");
const extra = fileSlot("extra-slot");
const stage = $("stage");

function fileSlot(id) {
  const slot = $(id);
  const input = slot.querySelector("input");
  const title = slot.querySelector("strong");
  const item = { input, slot, title, defaultTitle: title.textContent, file: null };
  input.onchange = () => {
    if (input.files.length) choose(item, input.files[0]);
  };
  return item;
}

function choose(item, file) {
  if (active || removing) return;
  $("problem").textContent = "";
  if (file && (!/\.(mp4|mov|webm)$/i.test(file.name) || !file.size || file.size > 150 * 1024 * 1024)) {
    $("problem").textContent = "Choose a non-empty MP4, MOV, or WebM file up to 150 MB.";
    file = null;
  }
  item.file = file;
  if (!file) item.input.value = "";
  item.title.textContent = file ? file.name + " · Choose another file" : item.defaultTitle;
  controls();
}

function resetForm() {
  $("studio").reset();
  $("extra-slot").hidden = true;
  $("limit").hidden = true;
  choose(main, null);
  choose(extra, null);
}

function controls() {
  const busy = Boolean(active || removing);
  $("inputs").disabled = busy;
  $("analyze").disabled = busy || !main.file || ($("compare").checked && !extra.file);
  $("actions").hidden = Boolean(active);
  $("working").hidden = !active;
  $("account").disabled = busy;
  $("force").disabled = busy || !main.file || !lastUpload || lastUpload.file !== main.file;
  $("jobs").querySelectorAll("button").forEach(control => { control.disabled = busy; });
}

$("compare").onchange = () => {
  extra.slot.hidden = !$("compare").checked;
  if (extra.slot.hidden) choose(extra, null);
  controls();
};

function uploadMode() {
  player.pause();
  $("screen").hidden = true;
  $("intake").hidden = false;
  $("explore").setAttribute("aria-pressed", "false");
  $("upload").setAttribute("aria-pressed", "true");
  controls();
  if (!historyLoaded) loadJobs();
}

function screenMode() {
  $("screen").hidden = false;
  $("intake").hidden = true;
  $("explore").setAttribute("aria-pressed", String(!currentClip?.job_id));
  $("upload").setAttribute("aria-pressed", "false");
  positionPins();
}

$("upload").onclick = () => {
  uploadMode();
  (active ? $("cancel") : main.input).focus({ preventScroll: true });
};
$("explore").onclick = () => {
  if (currentClip?.job_id) showSample(selected);
  screenMode();
};
$("compare-again").onclick = () => {
  uploadMode();
  $("compare").checked = true;
  $("compare").onchange();
  (main.file ? extra : main).input.focus();
};

function endDrag() {
  stage.classList.remove("dragging");
  for (const item of [main, extra]) item.slot.classList.remove("over");
}
stage.ondragover = event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  if (active || removing) return;
  if ($("intake").hidden) uploadMode();
  stage.classList.add("dragging");
  for (const item of [main, extra]) item.slot.classList.toggle("over", item.slot.contains(event.target));
};
stage.ondragleave = event => {
  if (!stage.contains(event.relatedTarget)) endDrag();
};
stage.ondrop = event => {
  event.preventDefault();
  endDrag();
  if (active || removing) return;
  uploadMode();
  if (event.dataTransfer.files.length !== 1) {
    $("problem").textContent = "Drop one video at a time.";
    return;
  }
  const item = !extra.slot.hidden && extra.slot.contains(event.target) ? extra : main;
  item.input.value = "";
  choose(item, event.dataTransfer.files[0]);
};

const jobsPath = "analyze/jobs";
const validId = value => typeof value === "string" && /^[\w-]+$/.test(value);
const jobPath = id => jobsPath + "/" + id;
const running = job => ["running", "queued"].includes(job.status);

function jobRow(data) {
  const row = element("div", null, "job row");
  const name = cleanText(data.filename) || "Your video";
  const ready = data.status === "completed";
  const limited = data.error_code === "usage_limit_reached";
  const label = ready ? stamp(data.duration_seconds) + " · Open clip" :
    running(data) ? "See progress" : limited ? "Usage limit reached · See options" : "Analysis stopped";
  const open = ready || running(data) || limited ? button(null, () => {
    if (active || removing) return;
    if (limited) return showLimit();
    if (ready && data.consumer_read) return openJob(data);
    active = { id: data.job_id, file: null };
    begin();
    poll(active);
  }) : element("div");
  open.append(element("strong", name), element("span", label));
  const remove = button("Delete", () => {
    $("remove-message").textContent = name + " and its analysis will be removed. This can’t be undone.";
    $("delete").onclick = () => deleteClip(data.job_id);
    $("remove").showModal();
  });
  remove.setAttribute("aria-label", "Delete " + name);
  row.append(open, remove);
  return row;
}

async function loadJobs() {
  const version = ++historyVersion;
  const container = $("jobs");
  container.textContent = "Checking for clips…";
  try {
    const result = await request(jobsPath);
    if (version !== historyVersion) return;
    const jobs = list(result.jobs || result).filter(job => validId(job?.job_id));
    container.replaceChildren(...jobs.map(jobRow));
    if (!jobs.length) container.textContent = "Videos you analyze will appear here.";
    historyLoaded = true;
    controls();
  } catch {
    if (version !== historyVersion) return;
    container.replaceChildren("We couldn’t load your videos. ", button("Try again", loadJobs));
  }
}

$("keep").onclick = () => $("remove").close();
async function deleteClip(id) {
  $("remove").close();
  if (removing || active) return;
  removing = true;
  controls();
  try {
    await request(jobPath(id), "DELETE");
    removing = false;
    if (currentClip?.job_id === id) showSample(selected);
    if (lastUpload?.id === id) {
      if (lastUpload.file === main.file) resetForm();
      lastUpload = null;
    }
    toast("Clip deleted.");
    loadJobs();
  } catch {
    $("problem").textContent = "We couldn’t delete this clip. Please try again.";
  } finally {
    removing = false;
    controls();
  }
}

function openJob(data) {
  showClip(data);
  screenMode();
  player.focus({ preventScroll: true });
  reveal(player);
}

function begin() {
  $("problem").textContent = "";
  $("limit").hidden = true;
  $("cancel").disabled = false;
  $("progress").removeAttribute("value");
  $("progress-label").textContent = active.id ? "Checking progress…" : "Sending your video…";
  controls();
  $("cancel").focus();
}

function finish(job) {
  clearTimeout(job.timer);
  active = null;
  controls();
  historyLoaded = false;
  if (!$("intake").hidden) loadJobs();
}

function showLimit() {
  $("limit").hidden = false;
  reveal($("limit"));
}

function failure(job, error) {
  finish(job);
  if ($("intake").hidden) uploadMode();
  if (error.code === "usage_limit_reached") {
    showLimit();
  } else if (error.status === 401 || ["auth_required", "plan_sharing_required"].includes(error.code)) {
    openAccount(true, error.code === "plan_sharing_required");
  } else {
    $("problem").textContent = error.status === 404 ? "This clip is no longer available." :
      "We couldn’t analyze that clip. Check the file and try again.";
  }
}

const steps = new Map([
  ["queued", "Waiting to start"],
  ["preparing_video", "Preparing your video"],
  ["intake_check", "Checking the length of your clip"],
  ["feature_extraction", "Watching for movement and voice changes"],
  ["astra_stage1_video", "Reviewing the recording"],
  ["grounding", "Checking each moment against the recording"],
  ["astra_stage2_judge", "Considering other explanations"],
  ["calibration_and_grounding", "Checking the marked moments"]
]);

function progress(data) {
  const pct = Math.max(0, Math.min(100, Number(data.progress_pct) || 0));
  const step = steps.get(data.stage) || (pct < 90 ? "Reviewing your clip" : "Preparing your read");
  $("progress-label").textContent = step + " · " + Math.round(pct) + "%";
  $("progress").value = pct;
}

function schedule(job) {
  clearTimeout(job.timer);
  job.timer = setTimeout(() => poll(job), 1500);
}

async function cancel() {
  const job = active;
  if (!job || job.cancelling) return;
  clearTimeout(job.timer);
  job.cancelling = true;
  $("cancel").disabled = true;
  $("progress-label").textContent = "Canceling…";
  // During upload the server has not yet returned the id to delete.
  if (!job.id) return;
  try {
    await request(jobPath(job.id), "DELETE");
    finish(job);
    toast("Analysis canceled.");
  } catch {
    job.cancelling = false;
    $("cancel").disabled = false;
    $("problem").textContent = "We couldn’t cancel. Please try again.";
    schedule(job);
  }
}

function acceptJob(job, data) {
  if (running(data)) {
    progress(data);
    schedule(job);
  } else if (data.status === "completed" && data.consumer_read) {
    finish(job);
    if (job.file) lastUpload = job;
    openJob({ filename: job.file?.name, ...data, job_id: job.id });
  } else if (data.status === "cancelled") {
    finish(job);
    toast("Analysis canceled.");
  } else failure(job, { code: data.error_code });
}

async function poll(job) {
  let data;
  try {
    data = await request(jobPath(job.id));
  } catch (error) {
    if (job !== active || job.cancelling) return;
    if (error.code === "usage_limit_reached" ||
        (error.status >= 400 && error.status < 500 && error.status !== 429)) return failure(job, error);
    $("progress-label").textContent = "Checking your connection. We’ll try again…";
    schedule(job);
    return;
  }
  if (job === active && !job.cancelling) acceptJob(job, data);
}

async function analyze(analysisMode) {
  if (active || removing || $("analyze").disabled) return;
  if (!mode || mode === "identity") return openAccount(true, mode === "identity");
  if (account.first_sign_in_confirmation_needed) return welcome.showModal();
  const body = new FormData();
  body.append("video", main.file);
  if ($("compare").checked && extra.file) body.append("baseline_video", extra.file);
  const question = $("question").value.trim();
  body.append("question_context", question);
  body.append("analysis_mode", analysisMode);
  const job = { file: main.file };
  active = job;
  begin();
  let data;
  try {
    data = await request("analyze/upload", "POST", body);
    if (!validId(data.job_id)) throw new Error("Missing video");
  } catch (error) {
    return failure(job, error);
  }
  job.id = data.job_id;
  if (job.cancelling) {
    job.cancelling = false;
    return cancel();
  }
  if (!data.status) schedule(job);
  else acceptJob(job, data);
}
$("studio").onsubmit = event => {
  event.preventDefault();
  analyze("auto");
};
$("cancel").onclick = cancel;
$("force").onclick = () => {
  uploadMode();
  analyze("force_full");
};

// Each timed item owns one row and one timeline target.
const player = $("player");
const tracks = ["windows", "wording", "voice"];
const tabs = [...$("tabs").querySelectorAll("button")];
let points = [];
let duration = 0;
let frame = 0;
let localMedia = "";

function selectTab(id) {
  for (const tab of tabs) {
    const panel = $(tab.getAttribute("aria-controls"));
    const chosen = panel.id === id;
    tab.setAttribute("aria-selected", String(chosen));
    tab.tabIndex = chosen ? 0 : -1;
    panel.hidden = !chosen;
  }
}
for (const [index, tab] of tabs.entries()) {
  tab.onclick = () => selectTab(tab.getAttribute("aria-controls"));
  tab.onkeydown = event => {
    const direction = getComputedStyle(tab).direction === "rtl" ? -1 : 1;
    const next = { ArrowRight: index + direction, ArrowLeft: index - direction, Home: 0, End: tabs.length - 1 };
    if (!Object.hasOwn(next, event.key)) return;
    event.preventDefault();
    const target = tabs[(next[event.key] + tabs.length) % tabs.length];
    target.click();
    target.focus();
  };
}

function sync(t = player.currentTime) {
  const elapsed = stamp(t);
  if ($("elapsed").textContent !== elapsed) $("elapsed").textContent = elapsed;
  $("playhead").style.left = (duration ? Math.min(1, t / duration) * 100 : 0) + "%";
  for (const point of points) {
    const pressed = t >= point.start && t < point.end;
    if (point.pressed === pressed) continue;
    point.pressed = pressed;
    for (const node of [point.pin, point.row]) node.setAttribute("aria-pressed", String(pressed));
  }
}

function animate() {
  sync();
  if (!player.paused && !player.ended && !reduced.matches) frame = requestAnimationFrame(animate);
}
function resumeClock() {
  cancelAnimationFrame(frame);
  animate();
}
player.onplaying = () => {
  $("media-note").textContent = "";
  resumeClock();
};
player.onpause = resumeClock;
player.ontimeupdate = player.onseeked = () => sync();
reduced.addEventListener("change", resumeClock);
player.ondurationchange = () => {
  if (!Number.isFinite(player.duration) || player.duration <= 0 || fixture !== "normal") return;
  duration = player.duration;
  positionPins();
};
player.onerror = () => {
  if (player.hasAttribute("src")) $("media-note").textContent = "This video couldn’t play. You can still explore its details.";
};

function seek(point) {
  selectTab(point.track === "windows" ? "breakdown" : "record");
  const panel = point.row.closest('[role="tabpanel"]');
  if (panel.scrollHeight > panel.clientHeight) {
    const y = point.row.getBoundingClientRect().top - panel.getBoundingClientRect().top;
    if (y < 0 || y + point.row.offsetHeight > panel.clientHeight) panel.scrollTop += y - 16;
  }
  sync(point.start);
  if (!player.hasAttribute("src") || player.error) return;
  player.currentTime = point.start;
  const source = player.src;
  player.play().catch(error => {
    if (error.name !== "AbortError" && player.src === source) $("media-note").textContent = "Press play to watch this moment.";
  });
  if (player.getBoundingClientRect().bottom < 80) reveal(player);
}

// Keep the ink at its exact time even when a hit area touches an edge.
// Stack colliding targets in separate lanes instead of moving their times.
function positionPins() {
  $("duration").textContent = stamp(duration);
  const width = $("windows").clientWidth;
  if (!width || $("screen").hidden) return;
  const steps = width >= 360 ? 4 : 2;
  const ruler = $("ruler");
  ruler.replaceChildren();
  for (let i = 0; i <= steps; i++) ruler.append(element("span", stamp(duration * i / steps)));
  for (const id of tracks) {
    const track = $(id);
    const ends = [];
    track.querySelectorAll(".rail, .tick").forEach(line => line.remove());
    for (let i = 1; i < steps; i++) {
      const tick = element("i", null, "tick");
      tick.style.left = 100 * i / steps + "%";
      track.prepend(tick);
    }
    for (const { start, end, pin, track: lane } of points) {
      if (lane !== id) continue;
      const scale = width / (duration || 1);
      const x = Math.min(width, start * scale);
      const span = id === "windows" ? Math.min(width - x, (end - start) * scale) : 0;
      const hit = Math.min(width, Math.max(32, span));
      const left = Math.min(width - hit, Math.max(0, x - (hit - span) / 2));
      let level = ends.findIndex(right => right <= left);
      if (level === -1) level = ends.length;
      ends[level] = left + hit;
      pin.style.cssText = "width:" + hit + "px;left:" + left + "px;top:" + level * 32 + "px";
      pin.firstChild.style.left = (x - left) + "px";
      if (id === "windows") pin.firstChild.style.width = span + "px";
    }
    track.style.height = Math.max(1, ends.length) * 32 + "px";
    for (let level = 0; level < Math.max(1, ends.length); level++) {
      const rail = element("i", null, "rail");
      rail.style.top = (level * 32 + 16) + "px";
      track.prepend(rail);
    }
  }
  sync();
}
let measuredWidth = 0;
new ResizeObserver(([entry]) => {
  const width = entry.contentRect.width;
  if (width === measuredWidth) return;
  measuredWidth = width;
  requestAnimationFrame(positionPins);
}).observe($("windows"));

function addPoint(data, track, start, end, title, tags = []) {
  const cluster = track === "windows";
  const container = cluster ? $("clusters") : $("moments");
  const point = { track, start, end: Math.max(start + .5, end) };
  const jump = () => seek(point);
  const row = point.row = button(null, jump, "entry");
  const pin = point.pin = button(null, jump, cluster ? "pin band" : "pin");
  row.id = "event-" + points.length;
  const range = stamp(start) + (cluster ? " – " + stamp(end) : "");
  const channel = cluster ? "5s window" : cleanText(data.channel_label || data.channel);
  pin.setAttribute("aria-controls", row.id);
  pin.setAttribute("aria-label", [range, channel, title || tags.join(", ")].filter(Boolean).join(" · "));
  pin.title = pin.getAttribute("aria-label");
  pin.append(element("i", null, cluster ? "" : track === "wording" ? "word-key" : "voice-key"));
  $(track).append(pin);

  const copy = element("span", null, "detail");
  const time = element("time", null);
  time.dateTime = "PT" + start + "S";
  time.dir = "ltr";
  time.append(icon("play-icon"), range + (!cluster && channel ? " · " + channel : ""));
  copy.append(time);
  if (title) copy.append(element("span", title));
  if (tags.length) {
    const labels = element("span", null, "tags");
    labels.append(...tags.map(tag => element("span", tag)));
    copy.append(labels);
  }
  if (!cluster && cleanText(data.detail)) copy.append(element("span", data.detail, "observation"));
  row.append(copy);
  const crop = mediaUrl(data.crop_url);
  if (crop && data.verified !== false && data.crop_verified !== false) row.append(picture(crop));
  container.append(row);
  points.push(point);
}

function timed(items, key) {
  const mapped = [];
  for (const item of list(items)) {
    if (!item || item.verified === false) continue;
    const time = item[key] ?? item.start_sec ?? item.stimulus_t0_s;
    const start = Number(time);
    if (time == null || !Number.isFinite(start) || start < 0 || (duration && start >= duration)) continue;
    mapped.push({ item, start });
  }
  return mapped.sort((a, b) => a.start - b.start);
}

// Older clips have observation times but no question clock. Show replay
// groups separately, without inferring a verdict or an unanswered claim.
function replayGroups(moments) {
  const groups = [];
  for (let i = 0; i < moments.length;) {
    const start = moments[i].start;
    const group = [];
    while (i < moments.length && moments[i].start <= start + 5) group.push(moments[i++].item);
    const labels = [...new Set(group.map(m => cleanText(m.title || m.channel_label)).filter(Boolean))];
    if (labels.length >= 2) groups.push({ start, item: {
      indicators: labels,
      crop_url: group.find(m => m.crop_url && m.crop_verified !== false)?.crop_url
    } });
  }
  return groups;
}

function renderTimeline(read) {
  const moments = timed(read.moments, "start_sec");
  const supplied = read.five_second_clusters ?? read.clusters;
  const legacy = !Array.isArray(supplied);
  const groups = legacy ? replayGroups(moments) : timed(supplied, "stimulus_t0");
  $("cluster-title").textContent = legacy && groups.length ? "5-second replays" : "5-second clusters";
  for (const { item, start } of groups) {
    const end = Math.min(duration || Infinity, start + 5, Number(item.window_end) || Infinity);
    if (end <= start) continue;
    // Use the short name when On record already carries the full observation.
    const tags = descriptions(item.indicators || item.indicator_tags).map(description => {
      const match = moments.find(m => m.start >= start && m.start <= end && m.item.detail === description);
      return cleanText(match?.item.title) || description;
    });
    addPoint(item, "windows", start, end, cleanText(item.trigger_summary || item.title || item.summary), tags);
  }
  for (const { item, start } of moments) {
    const track = /word|verbal|language|evasion|text/i.test(item.channel_label || item.channel) ? "wording" : "voice";
    addPoint(item, track, start, Number(item.end_sec) || start, cleanText(item.title));
  }
  const clusterBox = $("clusters");
  const hasClusters = clusterBox.childElementCount > 0;
  if (!hasClusters) clusterBox.append(element("p", "No five-second cluster to replay."));
  else if (clusterBox.childElementCount > 2) {
    const extra = [...clusterBox.children].slice(2);
    const more = element("details");
    more.append(element("summary", extra.length + " more five-second windows"), ...extra);
    clusterBox.append(more);
  }
  if (!moments.length) $("moments").append(element("p", "No individual moments were marked."));
  if (!duration) duration = Math.max(0, ...points.map(point => point.end));
  return { found: !legacy && hasClusters, groups };
}

function reading(title, values, empty, compact = false) {
  const block = element("section", null, "reading");
  const items = descriptions(values).map(value => element("p", value));
  block.append(element("h3", title), items.shift() || element("p", empty));
  if (compact && items.length) {
    const details = element("details");
    details.append(element("summary", "More context"), ...items);
    block.append(details);
  } else block.append(...items);
  return block;
}

function promptCard(item) {
  const card = element("article", null, "prompt");
  const question = item.question;
  const copy = button(null, async () => {
    try {
      await navigator.clipboard.writeText(question);
      copy.textContent = "Copied";
      setTimeout(() => copy.replaceChildren(icon("copy-icon"), "Copy question"), 1800);
    } catch {
      const field = card.querySelector("textarea") || element("textarea");
      field.value = question;
      field.readOnly = true;
      field.setAttribute("aria-label", "Question to copy");
      copy.after(field);
      field.select();
      toast("Copy the selected question using your device’s copy command.");
    }
  }, "secondary");
  copy.setAttribute("aria-live", "polite");
  copy.append(icon("copy-icon"), "Copy question");
  card.append(element("strong", question), copy);
  const why = cleanText(item.why_it_works || item.why_ask);
  const straight = cleanText(item.straight_answer_looks_like || item.straight_answer);
  if (why) card.append(element("h3", "Why ask this"), element("p", why));
  if (straight) card.append(element("h3", "What a straight answer sounds like"), element("p", straight));
  return card;
}

function showQuestions(read) {
  const prompts = $("prompts");
  prompts.replaceChildren();
  const questions = list(read.follow_up_questions).filter(item => cleanText(item?.question));
  if (questions.length) {
    prompts.append(...questions.slice(0, 3).map(promptCard));
    return;
  }
  const first = points.find(point => point.track !== "windows");
  if (!first) {
    prompts.append(element("p", "There isn’t enough context to suggest a question yet."));
    return;
  }
  prompts.append(element("p", "No tailored questions came with this clip. Try these conversation starters.", "blank"),
    promptCard({
      question: "At " + stamp(first.start) + ", what were you thinking about as you answered?",
      why_it_works: "It gives the speaker room to explain that moment in their own words.",
      straight_answer_looks_like: "They name a thought, or say they don’t remember."
    }),
    promptCard({
      question: "Which detail are you most certain of, and what would you want to check?",
      why_it_works: "It separates what they remember from what they’re estimating.",
      straight_answer_looks_like: "They give a specific detail and explain any uncertainty."
    }));
}

function renderRead(read) {
  const { found, groups } = renderTimeline(read);
  const verdict = $("verdict");
  const direct = read.directness_read || {};
  const style = cleanText(direct.style);
  const headline = cleanText(direct.headline);
  if (read.verdict_key === "consistent") {
    verdict.className = "steady";
    verdict.textContent = "Direct & consistent";
  } else if (found && read.verdict_key !== "too_close") {
    verdict.className = "found";
    verdict.textContent = "5-second cluster spotted";
  } else {
    verdict.className = "";
    verdict.textContent = read.verdict_key === "closer_look" ? "Worth a closer look" : "Too close to call";
  }
  $("confidence").textContent = cleanText(read.confidence_label);
  $("directness").replaceChildren();
  if (style) $("directness").append(element("strong", style), headline ? " · " + headline : "");
  else $("directness").textContent = cleanText(read.summary || currentClip.subtitle);

  const alternatives = [...new Set([...descriptions(read.could_be_nerves),
    ...groups.map(({ item }) => cleanText(item.benign_alternative)).filter(Boolean)])];
  const nextQuestions = list(read.follow_up_questions).filter(item => cleanText(item?.question));
  const balanceItems = [
    reading("What stood out", read.what_stood_out, "No clear change stood out.", true),
    reading("Why it could still be innocent", alternatives, "A pause can simply mean someone is recalling a detail.", true),
  ];
  if (nextQuestions.length) {
    const preview = element("section", null, "reading");
    const openFollowups = button("See follow-ups", () => selectTab("questions"), "secondary");
    preview.append(element("h3", "Next question to ask"), element("p", cleanText(nextQuestions[0].question)), openFollowups);
    balanceItems.push(preview);
  }
  $("balance").replaceChildren(...balanceItems);
  $("short").hidden = read.short_clip_holdback !== true;
  $("reason").textContent = read.holdback_reason || "A comparison clip can help put a short answer in context.";
  $("force").hidden = !lastUpload || currentClip.job_id !== lastUpload.id || main.file !== lastUpload.file;
  const record = read.verifiability_read || {};
  $("claims").replaceChildren(
    reading("Committed on record", record.committed_on_record, "No specific claim was recorded."),
    reading("Left unsaid", record.left_unsaid, "No missing detail was identified.")
  );
  showQuestions(read);
}

function clearScreen() {
  cancelAnimationFrame(frame);
  player.pause();
  player.removeAttribute("src");
  player.removeAttribute("poster");
  player.load();
  if (localMedia) URL.revokeObjectURL(localMedia);
  localMedia = "";
  duration = 0;
  points = [];
  currentClip = null;
  for (const id of [...tracks, "clusters", "balance", "prompts", "moments", "claims", "directness",
    "confidence", "media-note", "reason"]) $(id).replaceChildren();
  $("short").hidden = true;
  $("verdict").className = "";
  $("verdict").textContent = "Waiting for a clip";
  $("cluster-title").textContent = "5-second clusters";
  selectTab("breakdown");
  for (const panel of document.querySelectorAll('[role="tabpanel"]')) panel.scrollTop = 0;
  sync(0);
}

function showClip(clip) {
  clearScreen();
  currentClip = clip;
  const title = cleanText(clip.title || clip.filename) || "Your video";
  $("clip-title").textContent = title;
  player.setAttribute("aria-label", title);
  duration = Number(clip.duration_seconds || clip.intake_preview?.duration_seconds) || 0;
  renderRead(clip.consumer_read || clip.read || {});
  const poster = mediaUrl(clip.poster_url);
  if (poster) player.poster = poster;
  let src = mediaUrl(clip.video_url);
  if (!src && lastUpload?.id && lastUpload.id === clip.job_id) {
    localMedia = URL.createObjectURL(lastUpload.file);
    src = localMedia;
  }
  if (src) player.src = src + (src.includes("#") || src.startsWith("blob:") ? "" : "#t=0.2");
  else $("media-note").textContent = "No video is available for this read.";
  for (const [index, card] of [...$("samples").children].entries()) {
    card.setAttribute("aria-pressed", String(!clip.job_id && index === selected));
  }
  positionPins();
}

function sampleCard(clip, index) {
  const title = cleanText(clip.title) || "Clip " + (index + 1);
  const card = button(null, () => {
    if (clip !== currentClip) showSample(index);
    screenMode();
    reveal(player);
  }, "sample");
  const preview = element("span", null, "preview");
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
  card.append(preview, element("span", title));
  return card;
}

let displayed = [];
function showSample(index) {
  selected = displayed[index] ? index : 0;
  if (displayed.length) showClip(displayed[selected]);
  else {
    clearScreen();
    $("clip-title").textContent = "No sample clips";
    player.setAttribute("aria-label", "No sample clips");
    $("clusters").textContent = "Choose a video to explore its first five seconds.";
    $("prompts").textContent = "Follow-up questions will appear here.";
    $("moments").textContent = "No moments to replay yet.";
    positionPins();
  }
}

function displaySamples(clips) {
  displayed = clips;
  const choices = $("samples");
  choices.replaceChildren(...clips.map(sampleCard));
  if (!clips.length) {
    const blank = element("div", "No samples are available right now. ", "blank");
    blank.append(button("Try again", loadSamples));
    choices.append(blank);
  }
  if (!currentClip?.job_id || fixture !== "normal") showSample(selected);
}

async function loadSamples() {
  try {
    const data = await request("samples");
    samples = list(data.samples || data).filter(clip => clip?.consumer_read || clip?.read).slice(0, 4);
  } catch {
    samples = [];
  }
  if (fixture === "normal") displaySamples(samples);
}

// Exercise the same timing, text and panel layout as a live read.
function stressClips() {
  const name = "Alexandra-Montgomery-Fitzpatrick-Jones";
  const clusters = Array.from({ length: 5 }, (_, index) => ({
    stimulus_t0: index * 5, trigger_summary: name,
    indicators: ["Answer restarts", "Voice softens", "A pause before the next detail"]
  }));
  const read = {
    verdict_key: "closer_look", confidence_label: "Moderate lean",
    directness_read: { style: "Mixed", headline: name },
    five_second_clusters: clusters,
    moments: clusters.map((group, i) => ({
      title: name, start_sec: group.stimulus_t0, end_sec: group.stimulus_t0 + 2,
      channel_label: i % 2 ? "Wording" : "Voice", detail: name
    })),
    what_stood_out: [name], could_be_nerves: ["Remembering a sequence of events can take time."],
    follow_up_questions: clusters.slice(0, 3).map((group, i) => ({
      question: name + ", could you walk me through what happened at " + stamp(group.stimulus_t0) +
        " and explain which details you saw yourself, which came from other people, and which you still need to check?",
      why_it_works: "It separates first-hand experience from the rest of the account.",
      straight_answer_looks_like: "A specific example from the conversation and the source of detail " + (i + 1) + "."
    })),
    verifiability_read: { committed_on_record: [name], left_unsaid: [name] }
  };
  return Array.from({ length: 4 }, (_, i) => ({
    ...samples[i], title: name, duration_seconds: 25, consumer_read: read
  }));
}

let savedScreen;
window.__DS_STRESS__ = mode => {
  if (!["worst", "empty", "normal"].includes(mode)) return;
  if (fixture === "normal" && mode !== "normal") {
    savedScreen = { index: selected, privateClip: currentClip?.job_id ? currentClip : null,
      tab: tabs.find(tab => tab.tabIndex === 0).getAttribute("aria-controls"), upload: !$("intake").hidden };
  }
  fixture = mode;
  if (mode === "normal") {
    if (!savedScreen) return;
    selected = savedScreen.index;
    displaySamples(samples);
    if (savedScreen.privateClip) showClip(savedScreen.privateClip);
    selectTab(savedScreen.tab);
    if (savedScreen.upload) uploadMode();
    else screenMode();
    savedScreen = null;
  } else {
    displaySamples(mode === "worst" ? stressClips() : []);
    screenMode();
  }
};

start();
