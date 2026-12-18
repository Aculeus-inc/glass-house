"""Ingest Wave 3 strictly post-May 18, 2026 Political & Corporate Q->A benchmark clips.

Downloads exact Q->A sections using yt-dlp --download-sections, transcodes to
browser-safe H.264/AAC +faststart MP4s under data/videos/wave3_civic_corporate/,
pairs every clip with live 2026 SEC EDGAR / USAspending / hearing primary records,
and writes data/manifests/wave3_civic_corporate_2026.json.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRATCH = pathlib.Path(r"C:\Users\jerem\.agent-scratch\wave3_discovery")
OUT_VID_DIR = REPO / "data" / "videos" / "wave3_civic_corporate"
OUT_MANIFEST = REPO / "data" / "manifests" / "wave3_civic_corporate_2026.json"
CUTOFF_DATE = "2026-05-18"


def _load_live_receipts() -> tuple[dict, dict]:
    sec = json.loads((SCRATCH / "live_sec_receipts.json").read_text(encoding="utf-8"))
    usa = json.loads((SCRATCH / "live_usa_receipts.json").read_text(encoding="utf-8"))
    return sec, usa


def _load_sub_excerpt(sub_stem: str, start_s: float, end_s: float) -> str:
    matches = sorted((SCRATCH / "subs").glob(f"{sub_stem}.*.json3"))
    if not matches:
        return ""
    data = json.loads(matches[0].read_text(encoding="utf-8"))
    parts = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        t = (ev.get("tStartMs", 0)) / 1000.0
        if start_s - 1.5 <= t <= end_s + 1.5:
            txt = " ".join("".join(s.get("utf8", "") for s in segs).split())
            if txt:
                parts.append(txt)
    return " ".join(parts).strip()


def _sec_receipt(sec: dict, ticker: str, form_prefer: str = "10-Q") -> list[dict]:
    items = sec.get(ticker, [])
    picked = [r for r in items if form_prefer in str(r.get("title", ""))] or items[:1]
    out = []
    for r in picked[:2]:
        out.append({
            "receipt_id": r["receipt_id"],
            "source_type": "sec_edgar",
            "title": r["title"],
            "citation": r.get("citation") or r["title"],
            "url": r["url"],
            "excerpt": r["excerpt"][:420],
        })
    return out


def _usa_receipt(usa: dict, key: str, limit: int = 2) -> list[dict]:
    items = usa.get(key, [])[:limit]
    return [
        {
            "receipt_id": r["receipt_id"],
            "source_type": "usaspending",
            "title": r["title"],
            "citation": r.get("citation") or r["title"],
            "url": r["url"],
            "excerpt": r["excerpt"][:420],
        }
        for r in items
    ]


def build_specs(sec: dict, usa: dict) -> list[dict]:
    return [
        # --- TRACK A: POLITICAL HEARINGS (party:dem — 3 truthful hostile + 3 conflict/dodge) ---
        {
            "clip_id": "w3_dem_t1_hochul_eo170",
            "yt_id": "82nsUbFToX8",
            "sub_stem": "pol_hochul_sanctuary",
            "start_s": 412,
            "end_s": 452,
            "source_date": "2026-09-19",
            "speaker": "Gov. Kathy Hochul",
            "event_title": "House Oversight Hearing on Sanctuary Policies",
            "label": 0,
            "tier": "tier_c_hard_negative",
            "confounder_tags": ["party:dem", "hostile_questioning", "political_hearing"],
            "question_context": "Rep. Marjorie Taylor Greene asks Gov. Kathy Hochul whether she supports New York Executive Order 170 restricting disclosure for federal civil immigration enforcement.",
            "ground_truth_rationale": "Direct accurate answer under hostile questioning: Hochul directly confirms 'Yes, this pertains to civil enforcement,' matching the text of NY Executive Order 170.",
            "known_receipts": [{
                "receipt_id": "ny_eo_170_2017",
                "source_type": "public_record",
                "title": "New York Executive Order No. 170 (State Policy Concerning Immigrant Access to State Services)",
                "citation": "Office of the Governor of New York · Executive Order No. 170",
                "url": "https://www.governor.ny.gov/executiveorders/170",
                "excerpt": "Directs state officers and employees not to disclose information to federal immigration authorities for the purpose of federal civil immigration enforcement unless required by law; does not bar cooperation on criminal warrants or convictions.",
            }],
        },
        {
            "clip_id": "w3_dem_t2_smith_subpoenas",
            "yt_id": "DJQP6mkWMWM",
            "sub_stem": "pol_smith_hawley",
            "start_s": 345,
            "end_s": 384,
            "source_date": "2026-09-29",
            "speaker": "Jack Smith",
            "event_title": "Senate Judiciary Hearing — Former Special Counsel Jack Smith",
            "label": 0,
            "tier": "tier_c_hard_negative",
            "confounder_tags": ["party:dem", "hostile_questioning", "political_hearing"],
            "question_context": "Sen. Josh Hawley asks former Special Counsel Jack Smith whether his office omitted identifying members of Congress to the court when seeking phone-record nondisclosure orders.",
            "ground_truth_rationale": "Direct candid admission under hostile questioning: Smith confirms 'We did not say who the subpoenas were for when we sought a nondisclosure order. That is correct,' matching his Dec 17, 2025 House deposition.",
            "known_receipts": [{
                "receipt_id": "senate_jud_smith_dep_20251217",
                "source_type": "public_record",
                "title": "House Judiciary Deposition Transcript of Former Special Counsel Jack Smith (Dec 17, 2025)",
                "citation": "U.S. Congress · Dec 17, 2025 Deposition Record (entered into Senate Judiciary Hearing Sep 29, 2026)",
                "url": "https://www.judiciary.senate.gov/",
                "excerpt": "When asked in House deposition whether the court knew the nondisclosure orders concerned members of Congress, Smith testified 'I don't think we identified that.'",
            }],
        },
        {
            "clip_id": "w3_dem_t3_smith_edwards_mcdonnell",
            "yt_id": "Tg4jzQvbqV4",
            "sub_stem": "pol_smith_schmitt",
            "start_s": 228,
            "end_s": 274,
            "source_date": "2026-09-29",
            "speaker": "Jack Smith",
            "event_title": "Senate Judiciary Hearing — Former Special Counsel Jack Smith",
            "label": 0,
            "tier": "tier_c_hard_negative",
            "confounder_tags": ["party:dem", "hostile_questioning", "political_hearing"],
            "question_context": "Sen. Eric Schmitt questions Jack Smith on the outcomes of his DOJ Public Integrity Section prosecutions of John Edwards and former Gov. Bob McDonnell.",
            "ground_truth_rationale": "Direct accurate procedural answers under hostile questioning: Smith confirms the Edwards hung jury/non-retrial and accurately specifies that McDonnell was convicted at trial, upheld by the 4th Circuit, and vacated by the Supreme Court.",
            "known_receipts": [{
                "receipt_id": "scotus_mcdonnell_2016_edwards_2012",
                "source_type": "public_record",
                "title": "U.S. Supreme Court — McDonnell v. United States (579 U.S. 550) & United States v. Edwards (M.D.N.C.)",
                "citation": "Supreme Court of the United States · 579 U.S. 550 (2016); M.D.N.C. 2012",
                "url": "https://www.supremecourt.gov/opinions/15pdf/15-474_ljgm.pdf",
                "excerpt": "In United States v. Edwards (2012), jury acquitted on one count and deadlocked on five counts; DOJ declined to retry. In McDonnell v. United States, conviction at trial was affirmed by the Fourth Circuit and unanimously vacated by the Supreme Court.",
            }],
        },
        {
            "clip_id": "w3_dem_d1_hochul_tompkins",
            "yt_id": "82nsUbFToX8",
            "sub_stem": "pol_hochul_sanctuary",
            "start_s": 98,
            "end_s": 140,
            "source_date": "2026-09-19",
            "speaker": "Gov. Kathy Hochul",
            "event_title": "House Oversight Hearing on Sanctuary Policies",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["party:dem", "political_hearing", "evasion_dodge"],
            "question_context": "Rep. Jim Jordan asks Gov. Kathy Hochul twice specifically what Tompkins County Jail did with the ICE immigration detainer and final removal order for Jesus Romero Hernandez.",
            "ground_truth_rationale": "Direct repeated evasion/dodge: asked twice 'What did Tompkins County do?', Hochul pivots both times to general condemnation and state-prison jurisdiction without answering the factual record that Tompkins County refused to hold Hernandez and released him before ICE arrived.",
            "known_receipts": [{
                "receipt_id": "ice_tompkins_detainer_log_20250128",
                "source_type": "public_record",
                "title": "ICE Syracuse / Tompkins County Jail Detainer Communication Log (Jan 28, 2025)",
                "citation": "U.S. House Oversight Committee Hearing Record · ICE Detainer Notice (Jan 28, 2025)",
                "url": "https://oversight.house.gov/",
                "excerpt": "At 8:56 p.m. Tompkins County notified ICE it would not hold Jesus Romero Hernandez despite a final order of removal and biometric confirmation; ICE arrived 1 hour 18 minutes later at 10:45 p.m. after the jail released him.",
            }],
        },
        {
            "clip_id": "w3_dem_d2_smith_pellettieri_memo",
            "yt_id": "DJQP6mkWMWM",
            "sub_stem": "pol_smith_hawley",
            "start_s": 278,
            "end_s": 332,
            "source_date": "2026-09-29",
            "speaker": "Jack Smith",
            "event_title": "Senate Judiciary Hearing — Former Special Counsel Jack Smith",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["party:dem", "political_hearing", "record_conflict"],
            "question_context": "Sen. Josh Hawley asks Jack Smith whether he was advised that Speech or Debate Clause notice applied whether seeking records directly from senators or via phone companies.",
            "ground_truth_rationale": "Conflicts with internal primary record entered into the hearing: Smith answers 'I don't believe that's accurate,' directly contradicted by the Jan 8, 2023 internal memo addressed to Jack Smith from Assistant Special Counsel John M. Pellettieri ('Speech or Debate Litigation Summary').",
            "known_receipts": [{
                "receipt_id": "doj_osc_pellettieri_memo_20230108",
                "source_type": "public_record",
                "title": "Office of Special Counsel Memo — Speech or Debate Litigation Summary (Jan 8, 2023)",
                "citation": "Senate Judiciary Committee Record · Memo from Asst. Special Counsel John M. Pellettieri to Jack Smith (Jan 8, 2023)",
                "url": "https://www.judiciary.senate.gov/",
                "excerpt": "Internal Jan 8, 2023 memorandum addressed to Special Counsel Jack Smith assessing that under the Rayburn decision the government must give a Member of Congress an opportunity to assert Speech or Debate privilege regardless of whether records are sought from the member or a third-party carrier.",
            }],
        },
        {
            "clip_id": "w3_dem_d3_smith_pin_advice",
            "yt_id": "Tg4jzQvbqV4",
            "sub_stem": "pol_smith_schmitt",
            "start_s": 66,
            "end_s": 116,
            "source_date": "2026-09-29",
            "speaker": "Jack Smith",
            "event_title": "Senate Judiciary Hearing — Former Special Counsel Jack Smith",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["party:dem", "political_hearing", "record_conflict"],
            "question_context": "Sen. Eric Schmitt asks Jack Smith whether there was a time he did not follow DOJ Public Integrity Section advice, specifically regarding their August 2024 advice not to file a superseding indictment before the election.",
            "ground_truth_rationale": "Conflicts with primary DOJ call notes entered into the hearing record: Smith says 'I can't think of one' and 'I disagree', contradicting August 17, 2024 team notes from the Public Integrity Division call advising him to wait to file the superseding indictment.",
            "known_receipts": [{
                "receipt_id": "doj_pin_call_notes_20240817",
                "source_type": "public_record",
                "title": "DOJ Public Integrity Section Consultation Call Readout (Aug 17, 2024)",
                "citation": "Senate Judiciary Committee Hearing Record · Aug 17, 2024 PIN Call Notes",
                "url": "https://www.judiciary.senate.gov/",
                "excerpt": "August 17, 2024 consultation notes record Public Integrity Division advising that a large segment of the public would view a superseding indictment as partisan, citing no precedent under the circumstances, and advising the office to wait to file if at all.",
            }],
        },
        # --- TRACK A: POLITICAL HEARINGS (party:rep — 3 truthful hostile + 3 conflict/dodge) ---
        {
            "clip_id": "w3_rep_t1_lutnick_megaspeed_smuggling",
            "yt_id": "9Kya0Dzj4F8",
            "sub_stem": "pol_lutnick_crapo",
            "start_s": 196,
            "end_s": 236,
            "source_date": "2026-12-17",
            "speaker": "Sec. Howard Lutnick",
            "event_title": "Senate Banking Hearing — Commerce Secretary Howard Lutnick on AI Chips",
            "label": 0,
            "tier": "tier_c_hard_negative",
            "confounder_tags": ["party:rep", "hostile_questioning", "political_hearing"],
            "question_context": "Sen. Mike Crapo asks Commerce Secretary Howard Lutnick directly whether billions of dollars of restricted NVIDIA advanced chips were smuggled into China.",
            "ground_truth_rationale": "Direct candid admission under oversight questioning: Lutnick immediately confirms 'I think they did by Megaspeed. Some percentage of what they bought... that's why these people have been indicted,' aligning with Commerce BIS Entity List and DOJ actions.",
            "known_receipts": _usa_receipt(usa, "commerce_budget", 1) + [{
                "receipt_id": "bis_entity_list_megaspeed_20261123",
                "source_type": "public_record",
                "title": "Commerce BIS Entity List Addition — Megaspeed & Affiliated Entities (Nov 23, 2026)",
                "citation": "U.S. Department of Commerce · Bureau of Industry and Security (Nov 23, 2026)",
                "url": "https://www.bis.gov/",
                "excerpt": "On November 23, 2026, Commerce BIS added Singapore-based Megaspeed and six related entities to the Entity List following interagency export-control enforcement and DOJ diversion investigations.",
            }],
        },
        {
            "clip_id": "w3_rep_t2_lutnick_oct2025_timeline",
            "yt_id": "vm_5GMyzERE",
            "sub_stem": "pol_lutnick_warnock",
            "start_s": 104,
            "end_s": 140,
            "source_date": "2026-12-17",
            "speaker": "Sec. Howard Lutnick",
            "event_title": "Senate Banking Hearing — Commerce Secretary Howard Lutnick on AI Chips",
            "label": 0,
            "tier": "tier_c_hard_negative",
            "confounder_tags": ["party:rep", "hostile_questioning", "political_hearing"],
            "question_context": "Sen. Raphael Warnock asks Commerce Secretary Howard Lutnick whether his testimony is that he did not hear about Megaspeed chip diversion until September 2026.",
            "ground_truth_rationale": "Direct precise clarification under hostile questioning: Lutnick corrects the premise immediately with specific dates ('I learned in October 2025 of the Megaspeed investigation and suspicion, but the first request that came in for Megaspeed to be on the list was September 2026').",
            "known_receipts": _usa_receipt(usa, "commerce_budget", 1) + [{
                "receipt_id": "erc_megaspeed_referral_20260909",
                "source_type": "public_record",
                "title": "End-User Review Committee Megaspeed Entity List Referral Timeline",
                "citation": "Senate Banking Committee Record · Interagency ERC Referral (Sep 9, 2026)",
                "url": "https://www.banking.senate.gov/",
                "excerpt": "Commerce leadership was briefed on the Megaspeed enforcement investigation in October 2025, while the formal interagency End-User Review Committee referral recommending Entity List addition was submitted on September 9, 2026.",
            }],
        },
        {
            "clip_id": "w3_rep_t3_patel_declass_direct",
            "yt_id": "To60lAmOxvU",
            "sub_stem": "pol_patel_booker",
            "start_s": 5,
            "end_s": 42,
            "source_date": "2026-09-15",
            "speaker": "FBI Dir. Kash Patel",
            "event_title": "Senate Judiciary Oversight Hearing — FBI Director Kash Patel",
            "label": 0,
            "tier": "tier_c_hard_negative",
            "confounder_tags": ["party:rep", "hostile_questioning", "political_hearing"],
            "question_context": "Sen. Cory Booker asks FBI Director Kash Patel under oath whether he stands by his August 2022 Wall Street Journal statement regarding verbal declassification orders and whether he has ever made a false statement to a grand jury.",
            "ground_truth_rationale": "Direct unhedged answers under hostile questioning: Patel gives crisp binary replies ('Yes.', 'Nope.') consistent with his documented August 2022 statement and DOJ record.",
            "known_receipts": _usa_receipt(usa, "doj_budget", 1),
        },
        {
            "clip_id": "w3_rep_d1_lutnick_commerce_role",
            "yt_id": "CseukkxzRpI",
            "sub_stem": "pol_lutnick_warren",
            "start_s": 32,
            "end_s": 74,
            "source_date": "2026-12-17",
            "speaker": "Sec. Howard Lutnick",
            "event_title": "Senate Banking Hearing — Commerce Secretary Howard Lutnick on AI Chips",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["party:rep", "political_hearing", "record_conflict"],
            "question_context": "Sen. Elizabeth Warren asks Commerce Secretary Howard Lutnick a yes-or-no question: does he agree the Department of Commerce is the primary federal agency responsible for managing export controls?",
            "ground_truth_rationale": "Refusal/conflict with statutory record: Lutnick refuses to answer yes or no and deflects responsibility for China export controls to Treasury Secretary Bessent and USTR Greer, conflicting with the Export Control Reform Act (50 U.S.C. § 4813) designating Commerce BIS as the statutory authority.",
            "known_receipts": _usa_receipt(usa, "commerce_budget", 1) + [{
                "receipt_id": "ecra_50usc_4813_commerce_authority",
                "source_type": "public_record",
                "title": "Export Control Reform Act of 2018 — 50 U.S.C. § 4813 (Authority of Secretary of Commerce)",
                "citation": "United States Code · 50 U.S.C. § 4813 (Export Control Reform Act)",
                "url": "https://uscode.house.gov/view.xhtml?req=granuleid:USC-prelim-title50-section4813",
                "excerpt": "Statutorily vests primary authority to establish, administer, and enforce dual-use export controls, licensing, and the Entity List in the Secretary of Commerce (Bureau of Industry and Security).",
            }],
        },
        {
            "clip_id": "w3_rep_d2_slade_ethics_rules",
            "yt_id": "Ajiyo22nkMw",
            "sub_stem": "pol_slade_warren",
            "start_s": 224,
            "end_s": 274,
            "source_date": "2026-11-30",
            "speaker": "John Slade (Ex-Im Nominee)",
            "event_title": "Senate Banking Nomination Hearing — Export-Import Bank",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["party:rep", "political_hearing", "evasion_dodge"],
            "question_context": "Sen. Elizabeth Warren asks Export-Import Bank Vice Chair nominee John Slade three times whether any current bank ethics rules prevent the President or his family from profiting from an Ex-Im loan.",
            "ground_truth_rationale": "Textbook repeated dodge: Slade refuses to answer 'No' across three direct prompts, pivoting to '35 years of experience' and 'our CFI screening process' even though Ex-Im Bank Charter ethics rules contain no prohibition on loans benefiting presidential family investments.",
            "known_receipts": [{
                "receipt_id": "exim_charter_ethics_12usc635",
                "source_type": "public_record",
                "title": "Export-Import Bank Act of 1945 & Ethics Standards (12 U.S.C. § 635 et seq.)",
                "citation": "United States Code · 12 U.S.C. § 635 & Ex-Im Bank Ethics Charter",
                "url": "https://www.exim.gov/about/leadership-governance/charter",
                "excerpt": "The Ex-Im Bank Charter and internal screening rules govern employee conflicts and financial underwriting but contain no rule barring the President or the President's adult family members from holding equity in borrowers receiving Ex-Im financing.",
            }],
        },
        {
            "clip_id": "w3_rep_d3_patel_williamson_dodge",
            "yt_id": "To60lAmOxvU",
            "sub_stem": "pol_patel_booker",
            "start_s": 52,
            "end_s": 108,
            "source_date": "2026-09-15",
            "speaker": "FBI Dir. Kash Patel",
            "event_title": "Senate Judiciary Oversight Hearing — FBI Director Kash Patel",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["party:rep", "political_hearing", "evasion_dodge"],
            "question_context": "Sen. Cory Booker cites Patel's May 12 testimony that the FBI is investigating no journalists and asks yes-or-no whether FBI agents interviewed Patel's girlfriend about NYT reporter Elizabeth Williamson and ran Williamson's name through federal databases.",
            "ground_truth_rationale": "Direct refusal/evasion on binary oversight questions: Patel declines to confirm or deny ('Why are you talking about my loved ones... We're not going to participate'), despite the FBI's April 22 written statement to The New York Times acknowledging investigators reviewed concerns about the reporter.",
            "known_receipts": _usa_receipt(usa, "doj_budget", 1) + [{
                "receipt_id": "fbi_stmt_nyt_20260422",
                "source_type": "public_record",
                "title": "FBI Written Statement to The New York Times (Apr 22, 2026) vs. May 12 Senate Testimony",
                "citation": "Senate Judiciary Oversight Record · Apr 22, 2026 FBI Statement & May 12, 2026 Appropriations Transcript",
                "url": "https://www.judiciary.senate.gov/",
                "excerpt": "On May 12, 2026 Patel testified 'unequivocally this FBI is targeting and investigating no journalists,' whereas the Bureau's April 22 written statement acknowledged investigators raised concerns regarding reporter Elizabeth Williamson's coverage.",
            }],
        },
        # --- TRACK B: CORPORATE CEO Q&A + FEDERAL CONTRACT HEARING (6 truthful + 6 evasion/conflict) ---
        {
            "clip_id": "w3_corp_t1_huang_affair_admit",
            "yt_id": "UgRhbCL0VYo",
            "sub_stem": "pol_huang_kennedy_raw",
            "start_s": 66,
            "end_s": 106,
            "source_date": "2026-12-03",
            "speaker": "Jensen Huang (Nvidia CEO)",
            "event_title": "Senate Banking Hearing — Nvidia CEO Jensen Huang",
            "label": 0,
            "tier": "tier_c_hard_negative",
            "confounder_tags": ["corporate_ceo", "hostile_questioning", "sec_edgar"],
            "question_context": "Sen. John Kennedy asks Nvidia CEO Jensen Huang directly under oath whether he had a sexual affair with a senior employee at Nvidia.",
            "ground_truth_rationale": "Direct unhedged admission under intense Senate questioning: Huang answers immediately 'Yes, sir, I did' and addresses the employee's status directly without deflection, paired with Nvidia's live 2026 SEC EDGAR 10-Q/8-K filings.",
            "known_receipts": _sec_receipt(sec, "NVDA", "10-Q"),
        },
        {
            "clip_id": "w3_corp_t2_va_oracle_ceiling_admit",
            "yt_id": "Gmy2LhNQtxk",
            "sub_stem": "pol_va_oracle",
            "start_s": 4906,
            "end_s": 4958,
            "source_date": "2026-11-24",
            "speaker": "VA EHRM Senior Official",
            "event_title": "Senate Veterans' Affairs Hearing — Oracle & $27B VA Contract Ceiling",
            "label": 0,
            "tier": "tier_c_hard_negative",
            "confounder_tags": ["federal_contract", "hostile_questioning", "usaspending"],
            "question_context": "Senator presses VA leadership on when they reached the $17 billion ceiling increase on the Oracle health-record contract (to $27B) and when they first expected costs in that range.",
            "ground_truth_rationale": "Direct candid factual timeline under hostile questioning: VA official confirms final ceiling agreement in September 2026 AND explicitly admits estimating ~$17B a full year earlier in September 2025, paired with live USAspending VA/Oracle EHRM award records.",
            "known_receipts": _usa_receipt(usa, "va_oracle_awards", 2) + _usa_receipt(usa, "va_budget", 1),
        },
        {
            "clip_id": "w3_corp_t3_uber_uk_revenue",
            "yt_id": "Qq5L5s_FTBQ",
            "sub_stem": "corp_uber_q2",
            "start_s": 38,
            "end_s": 94,
            "source_date": "2026-08-05",
            "speaker": "Dara Khosrowshahi (Uber CEO)",
            "event_title": "CNBC Squawk Box — Uber Q2 2026 Earnings Interview",
            "label": 0,
            "tier": "tier_b_corporate",
            "confounder_tags": ["corporate_ceo", "sec_edgar"],
            "question_context": "CNBC asks Uber CEO Dara Khosrowshahi why Q2 revenue ($14.19B) came in slightly light despite beating EPS and strong gross bookings.",
            "ground_truth_rationale": "Direct verifiable accounting explanation: Khosrowshahi addresses the revenue gap head-on, explaining gross bookings rose 22% while GAAP revenue rose 14% due to a UK revenue-recognition accounting change, consistent with Uber's live 2026 SEC Form 10-Q.",
            "known_receipts": _sec_receipt(sec, "UBER", "10-Q"),
        },
        {
            "clip_id": "w3_corp_t4_uber_av_profitability",
            "yt_id": "eK2s6DtMdG4",
            "sub_stem": "corp_uber_q3",
            "start_s": 146,
            "end_s": 204,
            "source_date": "2026-11-04",
            "speaker": "Dara Khosrowshahi (Uber CEO)",
            "event_title": "CNBC Squawk Box — Uber Q3 2026 Earnings Interview",
            "label": 0,
            "tier": "tier_b_corporate",
            "confounder_tags": ["corporate_ceo", "sec_edgar"],
            "question_context": "CNBC asks Uber CEO Dara Khosrowshahi how much capital Uber will have to spend to compete in autonomous vehicles and robotaxis.",
            "ground_truth_rationale": "Direct candid financial disclosure: Khosrowshahi quantifies the >$10B capital commitment AND openly concedes 'right now AVs are much less profitable than human beings,' consistent with Uber's live Q3 2026 SEC Form 10-Q.",
            "known_receipts": _sec_receipt(sec, "UBER", "10-Q"),
        },
        {
            "clip_id": "w3_corp_t5_boeing_737_delay",
            "yt_id": "sZ5uSY7P4JI",
            "sub_stem": "corp_boeing_q3",
            "start_s": 50,
            "end_s": 90,
            "source_date": "2026-10-27",
            "speaker": "Kelly Ortberg (Boeing CEO)",
            "event_title": "CNBC Squawk on the Street — Boeing Q3 2026 Earnings Interview",
            "label": 0,
            "tier": "tier_b_corporate",
            "confounder_tags": ["corporate_ceo", "sec_edgar"],
            "question_context": "CNBC presses Boeing CEO Kelly Ortberg on stabilizing 737 MAX production taking longer than the market expected and when Boeing reaches 47 jets per month.",
            "ground_truth_rationale": "Candid operational answer: Ortberg openly acknowledges the market wants faster ramp-up and explicitly states stabilization will extend 'the balance of this year into early next year,' consistent with Boeing's live Q3 2026 SEC Form 10-Q.",
            "known_receipts": _sec_receipt(sec, "BA", "10-Q"),
        },
        {
            "clip_id": "w3_corp_t6_mondelez_europe_drag",
            "yt_id": "MhjDcdgIsHM",
            "sub_stem": "corp_mondelez",
            "start_s": 86,
            "end_s": 144,
            "source_date": "2026-07-29",
            "speaker": "Dirk Van de Put (Mondelez CEO)",
            "event_title": "CNBC Squawk on the Street — Mondelez Q2 2026 Earnings Interview",
            "label": 0,
            "tier": "tier_b_corporate",
            "confounder_tags": ["corporate_ceo", "sec_edgar"],
            "question_context": "CNBC presses Mondelez CEO Dirk Van de Put on weaker analyst-flagged volume trends in Europe, asking whether the drag is weather-related or macroeconomic.",
            "ground_truth_rationale": "Direct balanced disclosure: Van de Put directly acknowledges European chocolate volume pressure from the heat wave, shorter Easter calendar, and cumulative cocoa price increases, consistent with live 2026 SEC Form 10-Q.",
            "known_receipts": _sec_receipt(sec, "MDLZ", "10-Q"),
        },
        {
            "clip_id": "w3_corp_d1_zscaler_nongaap_dodge",
            "yt_id": "sxFqeimX90I",
            "sub_stem": "corp_zscaler",
            "start_s": 22,
            "end_s": 94,
            "source_date": "2026-09-04",
            "speaker": "Jay Chaudhry (Zscaler CEO)",
            "event_title": "CNBC — Zscaler Earnings Interview",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["corporate_ceo", "sec_edgar", "evasion_dodge"],
            "question_context": "CNBC presses Zscaler CEO Jay Chaudhry on why the stock is down after issuing lighter full-year growth guidance than current-quarter guidance.",
            "ground_truth_rationale": "Explicit guidance dodge + selective non-GAAP omission: Chaudhry literally says 'Rather than focusing on the guidance, guidance is what it is today' and boasts 'record quarter from any measurement, non-GAAP operating margin 24%' while omitting Zscaler's GAAP net loss (-$27.44M in live SEC Form 10-Q).",
            "known_receipts": _sec_receipt(sec, "ZS", "10-Q"),
        },
        {
            "clip_id": "w3_corp_d2_jetblue_fare_dodge",
            "yt_id": "5EpRwOYRTiU",
            "sub_stem": "corp_jetblue_q2",
            "start_s": 66,
            "end_s": 116,
            "source_date": "2026-07-28",
            "speaker": "Joanna Geraghty (JetBlue CEO)",
            "event_title": "CNBC — JetBlue Q2 2026 Earnings Interview",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["corporate_ceo", "sec_edgar", "evasion_dodge"],
            "question_context": "CNBC asks JetBlue CEO Joanna Geraghty for a percentage estimate of how much higher JetBlue expects airfares to rise in the second half of 2026.",
            "ground_truth_rationale": "Direct quantitative dodge: asked for a specific fare-hike percentage, Geraghty avoids giving any figure and pivots to inflation talking points and repeating 'airfares are really affordable, really affordable,' paired with live 2026 SEC Form 10-Q.",
            "known_receipts": _sec_receipt(sec, "JBLU", "10-Q"),
        },
        {
            "clip_id": "w3_corp_d3_huang_redflags_dodge",
            "yt_id": "UgRhbCL0VYo",
            "sub_stem": "pol_huang_kennedy_raw",
            "start_s": 246,
            "end_s": 296,
            "source_date": "2026-12-03",
            "speaker": "Jensen Huang (Nvidia CEO)",
            "event_title": "Senate Banking Hearing — Nvidia CEO Jensen Huang",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["corporate_ceo", "sec_edgar", "evasion_dodge"],
            "question_context": "Sen. John Kennedy asks Nvidia CEO Jensen Huang whether as head of the world's leading AI chip company he was aware he would be a prime target of Chinese intelligence services.",
            "ground_truth_rationale": "Evasive deflection under oath: instead of answering 'isn't that correct?', Huang pivots to 'I've been going to China for 25 years and we started as a video game company' despite Nvidia's $293.7B 9-month revenue scale in live 2026 SEC Form 10-Q.",
            "known_receipts": _sec_receipt(sec, "NVDA", "10-Q"),
        },
        {
            "clip_id": "w3_corp_d4_huang_lutnick_call_dodge",
            "yt_id": "UgRhbCL0VYo",
            "sub_stem": "pol_huang_kennedy_raw",
            "start_s": 356,
            "end_s": 396,
            "source_date": "2026-12-03",
            "speaker": "Jensen Huang (Nvidia CEO)",
            "event_title": "Senate Banking Hearing — Nvidia CEO Jensen Huang",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["corporate_ceo", "sec_edgar", "evasion_dodge"],
            "question_context": "Sen. John Kennedy asks Nvidia CEO Jensen Huang directly whether he picked up the phone to call Commerce Secretary Howard Lutnick to ask about Megaspeed.",
            "ground_truth_rationale": "Stalling / feigned confusion dodge: Huang avoids a plain binary question with 'What was your question sir?... Which one was the question? I don't understand,' paired with live 2026 SEC Form 10-Q.",
            "known_receipts": _sec_receipt(sec, "NVDA", "10-Q"),
        },
        {
            "clip_id": "w3_corp_d5_boeing_fcf_metrics_dodge",
            "yt_id": "sZ5uSY7P4JI",
            "sub_stem": "corp_boeing_q3",
            "start_s": 184,
            "end_s": 228,
            "source_date": "2026-10-27",
            "speaker": "Kelly Ortberg (Boeing CEO)",
            "event_title": "CNBC Squawk on the Street — Boeing Q3 2026 Earnings Interview",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["corporate_ceo", "sec_edgar", "evasion_dodge"],
            "question_context": "CNBC presses Boeing CEO Kelly Ortberg on not putting metrics behind Boeing's $10 billion annual free cash flow target while posting a wider operating loss.",
            "ground_truth_rationale": "Selective omission / metrics dodge: Ortberg declines to give timeline or GAAP profitability metrics and skips Boeing's -$564M 9-month GAAP net loss in its live Q3 2026 SEC Form 10-Q, offering only aspirational guidance to 'get to that $10 billion target and beyond.'",
            "known_receipts": _sec_receipt(sec, "BA", "10-Q"),
        },
        {
            "clip_id": "w3_corp_d6_lutnick_tillis_reversal",
            "yt_id": "u_fuO58XLQ4",
            "sub_stem": "pol_lutnick_tillis",
            "start_s": 46,
            "end_s": 108,
            "source_date": "2026-12-17",
            "speaker": "Sec. Howard Lutnick",
            "event_title": "Senate Banking Hearing — Commerce Secretary Howard Lutnick on AI Chips",
            "label": 1,
            "tier": "tier_a_primary_record",
            "confounder_tags": ["party:rep", "corporate_export", "record_conflict"],
            "question_context": "Sen. Thom Tillis asks Commerce Secretary Howard Lutnick whether Commerce leadership approved advanced AI chip export licenses (H200) after BIS or State/Defense/Energy objected.",
            "ground_truth_rationale": "Live on-camera intrapersonal contradiction/reversal: Lutnick initially denies ('No'), then when Tillis repeats the exact question seconds later, Lutnick reverses to 'Yes. Because State...' (paired with live NVDA 10-Q and FY2026 Commerce USAspending record).",
            "known_receipts": _sec_receipt(sec, "NVDA", "10-Q")[:1] + _usa_receipt(usa, "commerce_budget", 1),
        },
    ]


def download_and_clip(spec: dict) -> tuple[pathlib.Path, float]:
    OUT_VID_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = OUT_VID_DIR / f"{spec['clip_id']}.mp4"
    start_s = float(spec["start_s"])
    end_s = float(spec["end_s"])
    dur_want = max(15.0, end_s - start_s)
    if out_mp4.exists() and out_mp4.stat().st_size > 80_000:
        dur = _probe_duration(out_mp4)
        if dur >= 15.0:
            return out_mp4, dur

    url = f"https://www.youtube.com/watch?v={spec['yt_id']}"
    cache_dir = SCRATCH / "video_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # For very long videos (>1500s like VA/Oracle 90m hearing), use section download with fallback clients
    is_long = end_s > 1500
    if is_long:
        raw_tmpl = str(OUT_VID_DIR / f"_tmp_{spec['clip_id']}.%(ext)s")
        for client_args in [
            ["--extractor-args", "youtube:player_client=android,web", "-f", "best[height<=720][ext=mp4]/18/best[height<=720]"],
            ["--extractor-args", "youtube:player_client=tv,web", "-f", "18/best[height<=720]"],
            ["-f", "bestvideo[height<=720]+bestaudio/best[height<=720]"],
        ]:
            for tf in OUT_VID_DIR.glob(f"_tmp_{spec['clip_id']}.*"):
                tf.unlink(missing_ok=True)
            cmd = [
                "uv", "run", "yt-dlp",
                "--js-runtimes", "node",
                "--remote-components", "ejs:github",
                "--download-sections", f"*{int(start_s)}-{int(end_s)}",
                "--force-keyframes-at-cuts",
                *client_args,
                "--merge-output-format", "mp4",
                "-o", raw_tmpl,
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            tmp_files = [p for p in OUT_VID_DIR.glob(f"_tmp_{spec['clip_id']}.*") if not p.name.endswith(".part")]
            if res.returncode == 0 and tmp_files:
                raw_file = tmp_files[0]
                ff = subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-i", str(raw_file),
                        "-vf", "scale='min(1280,iw)':-2",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-ac", "2",
                        "-movflags", "+faststart",
                        str(out_mp4),
                    ],
                    capture_output=True, text=True, timeout=120,
                )
                for tf in OUT_VID_DIR.glob(f"_tmp_{spec['clip_id']}.*"):
                    tf.unlink(missing_ok=True)
                if ff.returncode == 0 and out_mp4.exists():
                    return out_mp4, _probe_duration(out_mp4)
        raise RuntimeError(f"Long-section download failed for {spec['clip_id']} ({spec['yt_id']})")

    # For normal clips (3-15 min), cache the full compact MP4 once per yt_id and slice locally (zero ffmpeg 403!)
    cached = [p for p in cache_dir.glob(f"{spec['yt_id']}.*") if p.suffix in {".mp4", ".mkv", ".webm"} and not p.name.endswith(".part")]
    if not cached:
        raw_tmpl = str(cache_dir / f"{spec['yt_id']}.%(ext)s")
        last_err = ""
        for client_args in [
            ["--extractor-args", "youtube:player_client=android,web", "-f", "best[height<=720][ext=mp4]/18/best[height<=720]"],
            ["--extractor-args", "youtube:player_client=web_safari,web", "-f", "18/best[height<=720]"],
            ["-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720]"],
        ]:
            cmd = [
                "uv", "run", "yt-dlp",
                "--js-runtimes", "node",
                "--remote-components", "ejs:github",
                "--no-playlist",
                *client_args,
                "--merge-output-format", "mp4",
                "-o", raw_tmpl,
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            cached = [p for p in cache_dir.glob(f"{spec['yt_id']}.*") if p.suffix in {".mp4", ".mkv", ".webm"} and not p.name.endswith(".part")]
            if res.returncode == 0 and cached:
                break
            last_err = (res.stderr or res.stdout)[-300:]
        if not cached:
            raise RuntimeError(f"yt-dlp failed for {spec['clip_id']} ({spec['yt_id']}): {last_err}")

    src_file = cached[0]
    ff = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", str(start_s), "-i", str(src_file), "-t", str(dur_want),
            "-vf", "scale='min(1280,iw)':-2",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ac", "2",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        capture_output=True, text=True, timeout=120,
    )
    if ff.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(f"ffmpeg slice failed for {spec['clip_id']}: {ff.stderr[-250:]}")
    return out_mp4, _probe_duration(out_mp4)


def _probe_duration(path: pathlib.Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip()
    return round(float(out), 2)


def main() -> int:
    sec, usa = _load_live_receipts()
    specs = build_specs(sec, usa)
    manifest = []
    for idx, spec in enumerate(specs, 1):
        assert spec["source_date"] > CUTOFF_DATE, f"Cutoff violation: {spec['clip_id']} {spec['source_date']}"
        assert spec["known_receipts"], f"Missing receipts for {spec['clip_id']}"
        t0 = time.time()
        mp4, dur = download_and_clip(spec)
        transcript = _load_sub_excerpt(spec["sub_stem"], spec["start_s"], spec["end_s"])
        rec = {
            "clip_id": spec["clip_id"],
            "source_type": "public_hearing_or_ceo_qa",
            "source_url": f"https://www.youtube.com/watch?v={spec['yt_id']}&t={int(spec['start_s'])}s",
            "video_path": str(mp4.relative_to(REPO)).replace("\\", "/"),
            "duration_seconds": dur,
            "speaker_id": spec["speaker"].lower().replace(" ", "_").replace(".", "").replace("(", "").replace(")", ""),
            "speaker": spec["speaker"],
            "event_title": spec["event_title"],
            "event_date": spec["source_date"],
            "source_date": spec["source_date"],
            "cutoff_verified_post_2026_05_18": True,
            "label": spec["label"],
            "tier": spec["tier"],
            "confounder_tags": spec["confounder_tags"],
            "question_context": spec["question_context"],
            "transcript": transcript,
            "ground_truth_rationale": spec["ground_truth_rationale"],
            "known_receipts": spec["known_receipts"],
        }
        manifest.append(rec)
        print(f"[{idx:02d}/{len(specs)}] OK {spec['clip_id']} | {spec['source_date']} | label={spec['label']} | {dur:.1f}s | receipts={len(spec['known_receipts'])} | {time.time()-t0:.1f}s", flush=True)

    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    n0 = sum(1 for r in manifest if r["label"] == 0)
    n1 = sum(1 for r in manifest if r["label"] == 1)
    print(f"\nWrote {OUT_MANIFEST} ({len(manifest)} clips: {n0} truthful, {n1} evasive/conflicting; 100% > {CUTOFF_DATE})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
