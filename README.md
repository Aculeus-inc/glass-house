# Glass House

Source-available **zero-API-key MCP server** and public-record video accountability workbench. Compare what public officials and executives say on camera against official `.gov` records, surface the strongest fair benign reading, and render SHA-256 verifiable Receipt Cards — using the AI assistant plan you already have.

[Open the web archive](https://glass-house.app) · [Remote MCP (`https://glass-house.app/api/mcp`)](#headless-mcp-zero-api-key) · [Explore the benchmark](https://glass-house.app/research) · [Vampire Free License (VFL 1.0)](LICENSE) · [Security](SECURITY.md)

![Glass House — Video and public records](docs/glass-house-preview.jpg)

## Headless MCP (Zero API Key)

Use Glass House directly inside **ChatGPT Connectors, Codex, Cursor, or Antigravity** with **zero API keys and zero extra billing**. Your host assistant supplies the reasoning on your existing subscription while Glass House runs deterministic `.gov` record search, SSRF-safe video link resolution, citation-locked 4-channel scoring, steel-man counter-readings, and 1200×675 Receipt Card rendering.

**1. Zero-install remote Streamable HTTP MCP (works anywhere today):**

```json
{
  "mcpServers": {
    "glass-house": {
      "url": "https://glass-house.app/api/mcp"
    }
  }
}
```

**2. Full local `stdio` MCP (adds `yt-dlp`, offline `faster-whisper` transcription, and 30fps MediaPipe face + 100Hz voice scanning):**

```json
{
  "mcpServers": {
    "glass-house": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/Aculeus-inc/glass-house", "glass-house-mcp"]
    }
  }
}
```

| MCP Tool | Hosted (`https://glass-house.app/api/mcp`) | Local (`glass-house-mcp`) |
| --- | --- | --- |
| `search_public_records` | Keyless SEC EDGAR (8-K Ex. 99.1 & XBRL FCF), USAspending, Federal Register, **U.S. Treasury Fiscal Data (debt & deficit)**, **U.S. BLS (CPI inflation, jobs, wages)**, **openFDA (drug/device/food recalls)** | + Congress.gov & OpenFEC |
| `resolve_video_link` | X (Twitter), Bluesky, YouTube, direct MP4/WebM metadata | + **keyless YouTube timestamped captions** (`<1s`, residential IP) |
| `transcribe_and_scan_video` | — | Local file or URL (`yt-dlp`) → offline Whisper + auto Q&A windows + 30fps face + 100Hz voice + **4 JPEG keyframes for vision models** |
| `verify_and_score_claims` | Citation lock, steel-man invariant, bounded 4-channel score, **stateless `#card=` share link** & 1200×675 PNG card | + auto-saved local PNG path |
| `list_historical_cases` / `get_case_evidence` | All 6 historical cases + Warren Buffett truthful control | Same |

## Why Pure AI Lie Detectors Fail — And What Works Instead

**All eight truthful answers under hostile questioning triggered a stress alarm.** So what happens when you check the answer against the record?

In Wave 3, we compared two scoring rules on the same 24 post-May 2026 question-and-answer clips. Twelve were political and twelve corporate. Half were labeled truthful or consistent, half deceptive or evasive.

| Scoring rule | AUROC | Hostile truthful false alarms |
| --- | ---: | ---: |
| Naive 30fps face + voice alone | 0.5069 | 100.0% (8/8) |
| Glass House bounded 4-channel engine | **0.9722** | **0.0% (0/8)** |

The first rule flags two or more timed stress cues. The second combines public records, wording, face and voice and counts **high-confidence** alarms (≥70%). Those thresholds differ. The bounded engine ranked political clips at **1.0000 AUROC** and corporate clips at **0.8889**. High-confidence false-positive rates were **0.0% DEM (0/3), 0.0% REP (0/3) and 0.0% hostile (0/8)**. These groups overlap.

AUROC asks how often an evasive example outranks a consistent one, giving half credit for ties. Chance is 0.5. A score cannot tell you what a speaker intended, and zero errors in three examples leaves substantial uncertainty.

[Audit all 24 scores](reports/leaderboard_wave3_civic_corporate.json) under `microexpression_4ch_calibration.per_clip`. Join on `clip_id` with the [dated questions, answers and sources](data/manifests/wave3_civic_corporate_2026.json).

### Did video and records improve on the transcript?

A separate blinded comparison scored four approaches on those same clips. **The transcript alone tied v5 on calibrated AUROC.** The advantage of v5 was in the quality of its probability estimates.

| Wave 3 contender | Raw AUROC | Cal AUROC | Political raw | Corporate raw | ECE ↓ | Brier skill ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 · Transcript only | 0.9479 | 0.9514 | 0.9444 | 0.9444 | 0.1632 | +0.4612 |
| v3 · Direct video and audio | 0.9132 | 0.9167 | 0.9861 | 0.8333 | 0.1598 | +0.5138 |
| v4 · Five-second cue clusters | 0.8785 | 0.8681 | 0.9444 | 0.8333 | 0.1281 | +0.3735 |
| v5 · Full SEC 8-K/FCF and cue clusters | 0.9444 | 0.9514 | 1.0000 | 0.8750 | **0.0898** | **+0.7582** |

Adding full SEC 8-K Exhibit 99.1 earnings releases and expanded XBRL free cash flow to the earlier XBRL comparison moved corporate raw AUROC from 0.8611 to 0.8750. Expected calibration error (ECE) fell from 0.1262 to 0.0898. Brier skill, which measures improvement in squared probability error over a baseline, rose from +0.6717 to +0.7582.

**v5 passed the bipartisan parity and citation checks but failed the overall benchmark gate.** Calibration error exceeded 0.05, abstaining more often did not consistently improve accuracy, and the required gains over the baselines were absent. Read the [gate implementation](src/veritas/eval/gate.py) and [machine-readable results](reports/leaderboard.json) before generalizing from this cohort.

## From a question to a receipt

1. **Locate the answer.** Compare the speaker with their own baseline. Look for clusters of at least two independent cues in the first five seconds after the question. Keep missing observations marked unavailable.
2. **Run the 30fps 14-tell scanner.** [Five face and two voice checks](src/veritas/features/microexpression_scan.py) cover changes such as lip pressure, pitch and response latency. [Seven wording checks](src/veritas/features/wording_scan.py) cover indirect answers, exclusions, reassurance, uneven recall, pronoun shifts, contradictions and missing detail. Each cue has a possible benign explanation.
3. **Test the claim.** Compare it with a dated filing, pasted excerpt or earlier statement. The [bounded 4-channel confidence engine](src/veritas/receipts/sue_engine.py) weights public record (55%), wording (20%), 30fps face (15%) and 100Hz voice (10%) before applying its scoring rules. Behavioral evidence alone is capped at **≤62%**. A verified match without adverse evidence caps the score at **≤28%**. Pasted text alone cannot lift the behavioral ceiling.
4. **Share the evidence.** [Open JSON evidence export](src/veritas/receipts/evidence.py) includes the claim audits, records, confidence breakdown and tell checklist. A PNG receipt card pairs the quote with its citation, counter-reading, follow-up and SHA-256 digest. The digest identifies the card evidence. Verify the source separately.

### Six keyless official .gov connectors

| Source | Lookup name | What to check |
| --- | --- | --- |
| [SEC EDGAR](src/veritas/receipts/edgar.py) | `sec_edgar` | Full 8-K Ex. 99.1 earnings releases and expanded XBRL facts. Free cash flow (FCF) subtracts capital spending from operating cash flow for the same period. |
| [USAspending v2](src/veritas/receipts/usaspending.py) | `usaspending_awards`, `usaspending_agency` | Awards by keyword or budgetary resources by agency code |
| [Federal Register API](src/veritas/receipts/federal_register.py) | `federal_register` | Rules, notices and other published documents by search term |
| [U.S. Treasury Fiscal Data](src/veritas/receipts/treasury.py) | `treasury_fiscal` | Daily *Debt to the Penny*, Monthly Treasury Statement (receipts, outlays, deficit/surplus), and Treasury average interest rates |
| [U.S. Bureau of Labor Statistics](src/veritas/receipts/bls.py) | `bls_economy` | Official CPI-U headline & core inflation (YoY %), unemployment rate, nonfarm payrolls, and average hourly earnings |
| [openFDA Enforcement](src/veritas/receipts/fda.py) | `fda_enforcement` | Class I, II, and III drug, medical device, and food recalls sorted newest first |

The local workbench also supports [Congress.gov and OpenFEC](src/veritas/receipts/congress.py) with optional keys. Lookups send your search terms to the selected service.

## Six historical public-record cases

Try the control first. A pointed question can produce visible tension even when the filing supports the answer. These [curated examples](data/manifests/historical_showcase.json) are quarantined from Wave 3 because a model may already know their outcomes.

| Speaker and event | Question to check | Primary record |
| --- | --- | --- |
| James Clapper · 2013 Senate hearing | What data did the NSA collect? | [Declassified FISC order](https://www.fisc.uscourts.gov/sites/default/files/BR%2013-109%20Order-1.pdf) |
| Seven tobacco CEOs · 1994 House hearing | How did the executives describe nicotine addiction? | [Federal court case](https://www.justice.gov/civil/case-4) |
| Elizabeth Holmes · 2015 Theranos interview | How many tests could Edison perform? | [SEC charges](https://www.sec.gov/news/press-release/2018-41) |
| Sam Bankman-Fried · 2022 FTX interview | What happened to customer funds? | [Justice Department sentencing release](https://www.justice.gov/archives/opa/pr/samuel-bankman-fried-sentenced-25-years-his-orchestration-multiple-fraudulent-schemes) |
| Dennis Muilenburg · 2019 Boeing hearing | When did leadership learn about the 737 MAX messages? | [House committee report](https://democrats-transportation.house.gov/imo/media/doc/2020.09.15%20FINAL%20737%20MAX%20Report%20for%20Public%20Release.pdf) |
| Warren Buffett · 2010 FCIC **control** | How did Berkshire describe its credit default swaps? **Matches record · 12% misleading score** | [Berkshire Hathaway 10-K](https://www.sec.gov/Archives/edgar/data/1067983/000119312510043450/d10k.htm) |

The control score uses the full media and face model. Rebuilds with missing channels can yield different percentages.

## Quickstart

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Browsing the benchmark requires no account.

```sh
git clone https://github.com/Aculeus-inc/glass-house.git
cd glass-house
uv sync
uv run glass-house --account
```

This starts Glass House locally at `http://127.0.0.1:8123/` and opens the Account menu so you can click **Continue with ChatGPT** and analyze videos using your ChatGPT Plus or Pro plan (no API key required). You can also run the full test suite (`uv run pytest`) or open the [research benchmark](http://127.0.0.1:8123/research). The repository includes manifests, predictions and reports. Source videos, frame artifacts and model weights are separate. For native face checks, place the [MediaPipe face landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task) at `models/face_landmarker.task`. Only supply media you have permission to use.

### Build the Vercel bundle

```sh
uv run python scripts/build_vercel_bundle.py
```

This assembles the public site, research assets and API under `deploy/vercel/`. A code-only build can warn about missing media. For release verification, restore the showcase videos and referenced frames and run `uv run python scripts/build_vercel_bundle.py --require-media`. Use `--source-root` to read those assets from another checkout. Building does not deploy.

### API reference

Try a read-only request, then use a returned sample's `clip_id` to fetch its evidence.

```sh
curl http://127.0.0.1:8765/api/samples
curl http://127.0.0.1:8765/api/leaderboard
curl -H "Content-Type: application/json" -d '{"source":"federal_register","query":"aviation","limit":2}' http://127.0.0.1:8765/api/receipts/lookup
```

| Method and path | Result |
| --- | --- |
| `GET /api/status`, `GET /api/leaderboard` | Available datasets and contenders, or benchmark results including `wave3_civic_corporate` |
| `GET /api/samples`, `GET /api/clips`, `GET /api/clips/{clip_id}` | Curated samples, searchable catalogue or individual analysis |
| `GET /api/clips/{clip_id}/evidence.json` | Downloadable `glass-house-evidence-v1` for a clip with a public reading |
| `GET /api/clips/{clip_id}/receipt-card` or `…/receipt-card.png` | Card data or rendered image |
| `POST /api/receipts/lookup` | Send `source`, `query` and optional `limit` (1–20 on hosted Vercel, 1–100 local, default 6). Returns `receipts` and `diagnostic`. |
| `GET /api/auth/status`, `POST /api/auth/api-key`, `POST /api/auth/logout` | Inspect, connect or clear the session. Use Account for credentials. |
| `POST /api/media/resolve` | Resolve and preview a public X (Twitter), Bluesky, YouTube, or direct MP4/WebM video link without downloading it locally (rate-limited, no API key required). |
| `POST /api/analyze/upload` | Multipart `video` file OR `video_url` link (X, Bluesky, direct MP4/WebM, plus native YouTube with a free-tier Google Gemini API key or `yt-dlp` locally) with optional `question_context`, `auto_find_records`, and `receipts_text`. Requires a connected Google Gemini or OpenAI key. |

**Local** runs background jobs, accepts files or video links up to 150 MiB and supports `baseline_video` and `prior_video`. Poll `GET /api/analyze/jobs/{job_id}` for progress. **Vercel** accepts a public video link (X, Bluesky, or direct MP4/WebM up to 20 MB, plus public YouTube URLs natively with Google Gemini) or an uploaded MP4/WebM up to 4 MiB, extracts segment timestamps for live captions and clickable quotes, can automatically query SEC EDGAR / Federal Register / USAspending records, and returns the verdict and receipt card directly. The hosted upload path does not run the native 30fps benchmark scan. Provider usage may incur charges (Google Gemini offers a free tier with no credit card required).

### Optional environment variables

| Variable | Purpose |
| --- | --- |
| `SEC_USER_AGENT` | Descriptive service name and contact for record requests |
| `CONGRESS_API_KEY`, `OPENFEC_API_KEY` | Local `congress` and `fec` lookups. Both can fall back to `DATA_GOV_API_KEY`. |
| `OPENAI_OAUTH_CLIENT_ID`, `OPENAI_OAUTH_REDIRECT_URI`, `OPENAI_OAUTH_CLIENT_SECRET`, `GLASS_HOUSE_SESSION_SECRET` | Enable **Continue with ChatGPT** on hosted web deployments (`https://glass-house.app/api/auth/openai/callback`) once your registered `oaiapp_...` OAuth client is issued by OpenAI. `GLASS_HOUSE_SESSION_SECRET` must be at least 32 random characters for AES-256-GCM cookie encryption. Keep secrets server-side. |

## Responsible use

Use authorized footage for research, journalism, public accountability or consented training. Keep the full question, uncertainty and benign explanation with any excerpt. Do not use scores for hiring, workplace or education decisions, legal verdicts or unconsented biometric surveillance. Review [data handling and disclosure](SECURITY.md) before uploading or sharing material. The [Vampire Free License (VFL 1.0)](LICENSE) (`Copyright 2026 Aculeus Inc.`) covers the source-available software. Editorial archive portraits for Elizabeth Holmes (U.S. Department of Defense photo `130417-D-NI589-107`) and Warren Buffett (U.S. Department of Commerce SelectUSA) are U.S. federal government works in the public domain; third-party footage and records retain their own terms.
