# GLASS HOUSE

**Live App:** https://glass-house.app · **Research Benchmark:** https://glass-house.app/research · **Open-Source Repo:** https://github.com/Aculeus-inc/glass-house  
**Open-source public-record & video accountability — MIT Licensed.**

Glass House hands ordinary citizens the exact behavioral and primary-record examination tools that hedge funds and investigative teams keep behind closed doors. Upload any hearing, CEO Q&A, press briefing, or interview—using **your own ChatGPT or OpenAI API account** with zero paywall—and inspect what shifts in the first five seconds alongside immutable public records.

> **Fairness & Lawful Scope:** Glass House never calls anyone a "liar." Every flagged conflict, dodge, or 5-second cluster is presented alongside the **strongest honest innocent reading** and an immutable primary citation. Designed for civic oversight, financial due diligence, journalism, and research—never for autonomous hiring, workplace screening, or legal verdicts.

---

## What Makes It Different (The 4-Layer Architecture)

Passive behavioral scoring alone hits an empirical ~60–70% ceiling because nerves and deception share physiology. Glass House fuses four verifiable layers:

1. **Full-Turn `Q → A` Mapping & In-Room Baselining:** Maps routine vs. sensitive questions on the same speaker in the same room so every answer is judged against that person's own cadence—with an automatic monologue guard when no question is audible.
2. **The Receipts Engine (Strategic Use of Evidence):** Confronts spoken claims on tape against immutable primary records—never partisan commentary:
   - **Pasted Receipts:** Paste audit findings, transcripts, contract lines, or filing excerpts directly.
   - **Then vs. Now (Dual-Video):** Upload an earlier video of the same speaker to surface direct reversals, quiet walk-backs, and shifting definitions side by side.
   - **Keyless Primary Public-Record Connectors (`src/veritas/receipts/`):**
     - **SEC EDGAR** (`data.sec.gov`) — keyless 10-K, 10-Q, 8-K, Form 4, and XBRL financial facts.
     - **USAspending** (`api.usaspending.gov`) — keyless federal contracts, awards, and agency budgetary resources.
     - **Congress.gov & OpenFEC** — optional free `api.data.gov` key for bills, roll-call records, and committee filings.
3. **5-Second Stimulus-Locked Clusters & Anti-Weaponization Guardrails:** Deterministic exact-decimal `[t₀, t₀ + 5.0s]` onset window requiring `>= 2` independent indicators across wording, voice, and expression; zero hallucinated citations (`verify_receipt_citations`); mandatory honest benign counter-readings (`enforce_steel_man_invariant`); and an automated bipartisan parity gate (`src/veritas/eval/partisan_parity.py`, enforcing `|FPR_PartyA - FPR_PartyB| <= 0.05`).
4. **Citizen Follow-Up Playbook & Shareable Receipt Cards:** Generates polite, surgical follow-up questions tailored to pin down unresolved facts, plus deterministic JSON and 1200×675 PNG **Receipt Cards** stamped with a reproducible SHA-256 verification hash.

---

## Historical Public-Record Showcase (Quarantined From Live Benchmarks)

The homepage opens with four iconic historical `Q → A` cases verified against court judgments, SEC complaints, and declassified records (strictly marked `memorization_quarantined: true` and excluded from all post-May 2026 benchmark metrics):

- **Congressional Hearings:** James Clapper (U.S. Senate Intelligence Committee, 2013) · Seven Tobacco CEOs (U.S. House Subcommittee, 1994)
- **Executive Q&As:** Elizabeth Holmes / Theranos (CNBC *Mad Money*, 2015) · Sam Bankman-Fried / FTX (ABC *Good Morning America*, 2022)

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.12 via uv)
uv sync

# 2. Run the full verification suite (233+ unit, API, citation-grounding & parity tests)
uv run pytest -v

# 3. Launch Glass House locally (Public site at / · Research benchmark at /research)
uv run uvicorn veritas.workbench.app:app --host 127.0.0.1 --port 8765
```

### Optional Environment Variables

- `CONGRESS_API_KEY` / `OPENFEC_API_KEY` / `DATA_GOV_API_KEY`: Optional free key from `api.data.gov` to enable Congress.gov and OpenFEC lookups (`SEC EDGAR` and `USAspending` require zero keys).
- `OPENAI_OAUTH_CLIENT_ID` / `OPENAI_OAUTH_REDIRECT_URI`: Optional hosted OAuth settings (local loopback uses dynamic public-client registration or session-only API keys).

---

## License

Released under the [MIT License](LICENSE).
