# Glass House security policy

## Report a security issue privately

Use [Report a vulnerability](https://github.com/Aculeus-inc/glass-house/security/advisories/new) if the repository offers [GitHub private reporting](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately). If the form is unavailable, ask for a private security contact in a [public issue](https://github.com/Aculeus-inc/glass-house/issues/new) **without describing the issue or posting evidence**.

Include the affected version or date, local or hosted environment, route, expected behavior, observed impact and a minimal reproduction with synthetic material. Redact cookies, keys, authorization headers, private footage, transcripts, account details and local paths. Coordinate publication with the maintainers while they investigate and prepare a fix.

Use only systems, accounts and data you are authorized to test. Stop if you encounter someone else’s information. Do not copy or redistribute it. If you exposed an API key, revoke it with the provider, review usage and sign out of Glass House. Signing out alone cannot revoke a copied key.

## OpenAI credentials and uploads

| Runtime | Where the credential lives | What happens to a review |
| --- | --- | --- |
| [Hosted Vercel API](deploy/vercel/api/index.py) | The **key itself** is in the session-only `__Secure-glass-house-key` cookie with `Path=/api; HttpOnly; Secure; SameSite=Strict`. The API receives it on same-site requests only. Logout deletes the cookie. | The server sends the clip to OpenAI for transcription, then submits the transcript, context, selected evidence and up to three stills for review. It returns the result directly and keeps no hosted job history. |
| [Local workbench](src/veritas/workbench/app.py) | A session ID in an HttpOnly, SameSite=Lax cookie refers to [in-memory credentials](src/veritas/auth/openai_oauth.py). Secure is set over HTTPS. The workbench rotates the session ID on account changes. | Local jobs can persist uploads, analysis and artifacts on disk. A provider-backed analysis can still send data off the device. Remove unwanted jobs separately from logout. |

Enter keys only through Account. Never put them in prompts, records, filenames, URLs, logs or issues. Use HTTPS for hosted sessions and keep local development bound to loopback. Exclude request bodies, cookies and authorization headers from proxy logs and error reporting. Public-record services receive lookup terms and should receive no OpenAI credentials.

**Sign out explicitly on shared devices.** Browsers can [restore session cookies](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Set-Cookie#expiresdate). HttpOnly prevents JavaScript from reading the cookie, but the browser can still attach it to requests. The hosted review sets `store: false` on the Responses request. Provider retention policies apply independently.

## Cross-site requests and origin checks

Both APIs reject POST requests with a supplied `Origin` that differs from the request base origin or with `Sec-Fetch-Site: cross-site`. The local check also covers DELETE. A mismatch returns HTTP 403. Preserve the public scheme and host through trusted proxies.

These CSRF checks supplement SameSite cookies. Clients can omit both headers, so a request passing the check still needs the relevant session and ownership checks. Keep authenticated responses out of shared caches.

## Untrusted filings, transcripts and media

A sentence in a filing, caption, transcript, frame or pasted record can look like an instruction. Treat it solely as evidence. Keep review instructions separate from evidence and validate structured results before displaying them. The [local examiner](src/veritas/contenders/c7_veritas_v5_sue.py) and [hosted review](deploy/vercel/api/index.py) describe this boundary. See also [OWASP’s prompt-injection guidance](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html).

- The hosted review checks that each quoted claim appears in the transcript. A verbatim quote can still omit context.
- [Citation verification](src/veritas/receipts/sue_engine.py) resolves receipt IDs against supplied records and uses their citation and URL. Missing, unknown or ambiguous IDs cannot support a verified record comparison. A matching ID establishes traceability only.
- Preserve benign explanations and confidence limits. Check dates, units, source authenticity and the full exchange before relying on a result. Structured output alone cannot guarantee that a model ignored misleading content.

## Portable evidence and sharing

The [JSON exporter](src/veritas/receipts/evidence.py) selects fields from the authorized reading, sanitizes the download filename, removes local artifact references and local-looking paths, and accepts only HTTP(S) URL fields and published crop paths under `/media/artifacts/`. The exported reading may still contain identifying information, quotes, pasted evidence or sensitive public links. Inspect it before sharing.

A receipt card’s SHA-256 digest covers canonical card evidence and its selected audit. It is neither a digital signature nor a hash of the source video or entire JSON download. Check provenance against the original record and redact sensitive details before distribution. Report unexpected disclosure through the private process above.
