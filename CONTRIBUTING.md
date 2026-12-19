# Contributing to Glass House

A useful contribution makes a claim easier to check. Start with a question someone could answer from the public record, then show how another person can reproduce the comparison.

For a suspected security problem, follow [private disclosure](SECURITY.md) before sharing any details.

## Run a local review

Use Python 3.12 and uv from the repository root.

```sh
uv sync
uv run pytest
uv run uvicorn veritas.workbench.app:app --host 127.0.0.1 --port 8765
```

Check the [public app](http://127.0.0.1:8765/) and [research benchmark](http://127.0.0.1:8765/research). A fresh checkout includes the reports. Playback and native scans need the separate media and model described in the [quickstart](README.md#quickstart). Use synthetic clips and mocked HTTP responses in tests so contributors can run them without accounts or paid requests.

## Add a keyless public-record connector

Use the [Federal Register connector](src/veritas/receipts/federal_register.py) and [its tests](tests/test_federal_register.py) as a working example.

1. **Define the question.** Pick an official HTTPS endpoint, document the query format and identify the date, period, units and stable document identifier needed to interpret a result. Keep the service origin fixed. Accept a search term or agency identifier instead of a user-supplied destination.
2. **Normalize the response.** Add a module under [receipts](src/veritas/receipts/) with a function accepting `query`, keyword-only `limit` and an injectable HTTP `transport`. Bound requests and results. Return [ReceiptItem](src/veritas/receipts/models.py) values with a stable, namespaced `receipt_id`, supported `source_type`, title, citation, official URL, concise excerpt and date or period. Preserve units and identify derived values. Skip ambiguous data.
3. **Keep evidence separate from instructions.** Treat every excerpt as untrusted. Never forward account credentials or cookies. Distinguish a valid empty result from an unavailable upstream. Avoid including upstream response bodies in user-facing errors.
4. **Wire both runtimes.** Register the source in [the workbench](src/veritas/workbench/app.py) and [the hosted API](deploy/vercel/api/index.py). Include its module in [the bundle builder](scripts/build_vercel_bundle.py). Update the source selector and README. Direct lookup and automatic upload enrichment have separate call sites. Make clear which ones the change supports.
5. **Exercise the full path.** Mock valid, empty, malformed, duplicate, timeout and rate-limited responses. Assert the outgoing host, query, limits and absence of credentials. Call `POST /api/receipts/lookup` in both runtimes, then check that an invented or ambiguous ID cannot produce a verified citation.

## Propose a historical case

Start with the **complete question and answer**, a public source URL, exact timestamps, speaker, event date, publication rights and a primary **.gov** record. Include the document date, section or page and a short excerpt. Identify whether the record is a filing, allegation, judgment or finding. Explain what was knowable on the interview date and what came later.

- Supply the strongest reasonable innocent explanation and one neutral follow-up. A matched-record control is valuable. See Warren Buffett’s FCIC testimony in the [showcase manifest](data/manifests/historical_showcase.json).
- For an implementation, add a unique clip ID to that manifest and a matching entry to the [showcase predictions](reports/predictions/c7_glasshouse_historical_showcase.json). Preserve `historical_showcase` and `memorization_quarantined: true`. Keep historical cases out of training, calibration and post-cutoff evaluation.
- Check the speaker and event in the [consumer view](src/veritas/workbench/consumer.py), update expected case coverage in the bundle tests and review the rendered card and downloaded JSON. Confirm that the quote, time, citation, counter-reading and follow-up still describe the same exchange.
- Keep raw video, biometric crops, model weights, secrets and private transcripts out of Git. Describe how a reviewer with permission can obtain the source material. Run a strict bundle build with the cleared media before release.

## Protect the benchmark

| Invariant | Evidence to include |
| --- | --- |
| Stress has benign causes | Preserve unavailable observations, timing and counter-readings. A five-second cluster requires at least two independent indicators. Never infer intent from a movement. |
| Records bound confidence | Test the ≤62% behavioral ceiling and ≤28% ceiling for a clean verified match. Pasted text alone cannot lift the behavioral limit. |
| Citations are traceable | Resolve IDs against supplied records. Unknown or ambiguous citations cannot support a record-based finding. Check [the citation and scoring code](src/veritas/receipts/sue_engine.py). |
| Party comparisons use the same rules | Run [the parity gate](src/veritas/eval/partisan_parity.py). The maximum truthful false-positive gap is 5 percentage points, hostile truthful FPR is at most 10%, and citation grounding must reach 100% when audits exist. Report group counts and missing groups. |
| Results remain comparable | Keep labels out of model inputs, preserve speaker splits and compare the same clips. Report thresholds, refusals, errors, coverage, calibration and failed gates alongside AUROC. Keep parity and [overall qualification](src/veritas/eval/gate.py) separate. |

## Before submitting

Run the full suite and the checks relevant to your change.

```sh
uv run pytest
uv run pytest tests/test_receipts_engine.py tests/test_federal_register.py tests/test_edgar_full_earnings.py
uv run pytest tests/test_microexpression_confidence.py tests/test_v5_sue_contender.py
uv run pytest tests/test_vercel_bundle.py tests/test_workbench_api.py
node --check src/veritas/workbench/static/app.js
uv run python scripts/build_vercel_bundle.py
git diff --check
```

The builder transforms the local research HTML and JavaScript for Vercel. Review both versions when changing navigation, asset URLs or upload behavior. For a media-complete check, add `--require-media` to the build command.

In your pull request, include the question you set out to answer, a minimal reproduction, source provenance, before-and-after behavior and exact checks run. Note any unavailable media or untested service. For interface changes, include narrow and wide screenshots with public or synthetic data.
