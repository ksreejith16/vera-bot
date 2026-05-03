"""magicpin Vera AI Challenge — single-file FastAPI bot.

Endpoints:
  GET  /v1/healthz   — liveness + counts
  GET  /v1/metadata  — team identity for leaderboard
  POST /v1/context   — receive category | merchant | customer | trigger
  POST /v1/tick      — periodic wake-up; bot decides actions
  POST /v1/reply     — handle simulated merchant/customer reply

Run locally:
  python -m pip install -r requirements.txt
  $env:ANTHROPIC_API_KEY = "sk-ant-..."   # PowerShell
  uvicorn app:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration (env-driven so deploy targets work without code changes)
# ---------------------------------------------------------------------------

TEAM_NAME = os.environ.get("TEAM_NAME", "Sreejith K")
TEAM_MEMBERS = [s.strip() for s in os.environ.get("TEAM_MEMBERS", "Sreejith Konabai").split(",") if s.strip()]
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "sreejithkonabai@gmail.com")
APPROACH = os.environ.get(
    "APPROACH",
    "hydrated 4-context composer with strict no-fabrication, voice-aware reply router, suppression+anti-repetition guards",
)
VERSION = os.environ.get("BOT_VERSION", "2.1.0")
SUBMITTED_AT = os.environ.get("SUBMITTED_AT", datetime.now(timezone.utc).isoformat())

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic").lower()
LLM_MODEL_DEFAULTS = {
    "anthropic": "claude-sonnet-4-6",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-1.5-flash",
}
LLM_MODEL = os.environ.get("LLM_MODEL") or LLM_MODEL_DEFAULTS.get(LLM_PROVIDER, "claude-sonnet-4-6")
LLM_API_KEY = (
    os.environ.get("ANTHROPIC_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or os.environ.get("GEMINI_API_KEY")
    or os.environ.get("LLM_API_KEY")
    or ""
)

LLM_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "25"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "2000"))

START_TS = time.time()
APP_NAME = f"vera-bot/{VERSION}"

# ---------------------------------------------------------------------------
# In-memory state. The judge does not restart us between calls.
# ---------------------------------------------------------------------------

# (scope, context_id) -> {"version": int, "payload": dict, "stored_at": str}
contexts: dict[tuple[str, str], dict[str, Any]] = {}

# conversation_id -> {merchant_id, customer_id, trigger_id, turns: [{from_role, message}], ended, last_inbound_msgs: [str]}
conversations: dict[str, dict[str, Any]] = {}

# suppression_keys we've already actioned (so we don't refire same trigger)
sent_suppression_keys: set[str] = set()

# {conversation_id: set(body_lower_stripped)} for anti-repetition
sent_bodies_by_conv: dict[str, set[str]] = {}

# blocked merchants (after hostile / opt-out) — skip in /tick
suppressed_merchants: set[str] = set()


def _ctx(scope: str, cid: str) -> dict[str, Any] | None:
    rec = contexts.get((scope, cid))
    return rec["payload"] if rec else None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any] = Field(default_factory=dict)
    delivered_at: str | None = None


class TickBody(BaseModel):
    now: str | None = None
    available_triggers: list[str] = Field(default_factory=list)


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    from_role: str
    message: str
    received_at: str | None = None
    turn_number: int = 0


# ---------------------------------------------------------------------------
# Trigger hydration: resolve payload references into the real digest item.
# Most candidates pass the bare trigger payload to the LLM; we expand
# top_item_id / digest_item_id into the actual title / source / numbers so
# the model writes specific, source-cited copy instead of placeholder text.
# ---------------------------------------------------------------------------

def hydrate_trigger(trigger: dict[str, Any], category: dict[str, Any] | None) -> dict[str, Any]:
    payload = trigger.get("payload", {}) or {}
    hydrated: dict[str, Any] = {}
    if not category:
        return hydrated
    digest = category.get("digest", []) or []
    digest_by_id = {d.get("id"): d for d in digest if isinstance(d, dict)}
    for key in ("top_item_id", "digest_item_id", "alert_id"):
        ref = payload.get(key)
        if ref and ref in digest_by_id:
            hydrated["digest_item"] = digest_by_id[ref]
            break
    library = category.get("patient_content_library", []) or []
    library_by_id = {c.get("id"): c for c in library if isinstance(c, dict)}
    if (cref := payload.get("content_id")) and cref in library_by_id:
        hydrated["content_item"] = library_by_id[cref]
    return hydrated


# ---------------------------------------------------------------------------
# Build the FACTS block for the composer. The LLM is told to draw ONLY
# from this list — anything else counts as fabrication.
# ---------------------------------------------------------------------------

def _fmt_pct(v: Any) -> str:
    if isinstance(v, (int, float)):
        return f"{v * 100:+.0f}%" if -1 < v < 1 else f"{v}"
    return str(v)


def derive_facts(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
) -> list[str]:
    """Pre-compute the kind of derived numbers the case studies score 9-10/10 on:
    peer-gap CTR, computed cohort sub-counts, days-since-last-contact, etc.
    These appear FIRST in the FACTS block so the LLM grabs them as anchors."""
    out: list[str] = []
    perf = merchant.get("performance", {}) or {}
    ps = category.get("peer_stats", {}) or {}

    # Peer-gap on the headline rate (CTR is the most quoted in case studies)
    own_ctr = perf.get("ctr")
    peer_ctr = ps.get("avg_ctr")
    if isinstance(own_ctr, (int, float)) and isinstance(peer_ctr, (int, float)) and peer_ctr > 0:
        delta_pp = (own_ctr - peer_ctr) * 100
        out.append(
            f"DERIVED — CTR vs peer: own={own_ctr * 100:.1f}%, peer_median={peer_ctr * 100:.1f}%, "
            f"gap={delta_pp:+.1f}pp ({'below' if delta_pp < 0 else 'above'} peer)"
        )

    # Performance week-over-week deltas turned into prose-friendly numbers
    d7 = perf.get("delta_7d", {}) or {}
    notable = []
    for k, v in d7.items():
        if isinstance(v, (int, float)) and abs(v) >= 0.05:
            notable.append(f"{k}={v * 100:+.0f}% w/w")
    if notable:
        out.append("DERIVED — notable 7d deltas: " + ", ".join(notable))

    # Customer-aggregate sub-counts (case study 9 used "22 of 240" pattern)
    ca = merchant.get("customer_aggregate", {}) or {}
    total = ca.get("total_unique_ytd")
    if isinstance(total, int) and total > 0:
        for k in ("lapsed_180d_plus", "high_risk_adult_count", "chronic_rx_active",
                 "lapsed_60d_count", "lapsed_90d_count", "active_member_count"):
            v = ca.get(k)
            if isinstance(v, int) and v > 0:
                pct = v / total * 100
                out.append(f"DERIVED — {k}: {v} of {total} ({pct:.0f}% of YTD base)")

    # Recency of last conversation turn (case studies always reference relationship continuity)
    hist = merchant.get("conversation_history", []) or []
    if hist:
        last = hist[-1] or {}
        ts = last.get("ts")
        if ts:
            try:
                dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                days = (datetime.now(timezone.utc) - dt).days
                eng = last.get("engagement", "?")
                out.append(
                    f"DERIVED — days_since_last_vera_touch={days}, last_engagement={eng}"
                )
            except Exception:
                pass

    # Signal decoder: stale_posts:22d → human-readable
    sigs = merchant.get("signals", []) or []
    stale = next((s for s in sigs if isinstance(s, str) and s.startswith("stale_posts:")), None)
    if stale:
        out.append(f"DERIVED — last GBP post {stale.split(':', 1)[1]} ago (signal: {stale})")

    # Subscription urgency
    sub = merchant.get("subscription", {}) or {}
    days_left = sub.get("days_remaining")
    if isinstance(days_left, int) and 0 <= days_left <= 30:
        out.append(f"DERIVED — subscription_urgency: renews in {days_left} days (window now)")

    # Active-offer count + featured one
    active = [o for o in (merchant.get("offers", []) or []) if o.get("status") == "active"]
    if active:
        out.append(f"DERIVED — active_offer_count={len(active)}, primary='{active[0].get('title', '?')}'")

    # Customer derived (recall window, days since last visit)
    if customer:
        rel = customer.get("relationship", {}) or {}
        last_visit = rel.get("last_visit")
        if last_visit:
            try:
                dt = datetime.fromisoformat(str(last_visit).replace("Z", "+00:00"))
                days = (datetime.now(timezone.utc) - dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else datetime.now(timezone.utc) - dt).days
                months = days / 30.44
                out.append(
                    f"DERIVED — customer days_since_last_visit={days} (~{months:.1f} months), "
                    f"state={customer.get('state', '?')}"
                )
            except Exception:
                pass
        services = rel.get("services_received", []) or []
        if services:
            out.append(f"DERIVED — customer services history: {len(services)} visits, last service='{services[-1]}'")

    # Trigger urgency interpretation
    urgency = trigger.get("urgency")
    if isinstance(urgency, int):
        label = {1: "low", 2: "medium", 3: "high", 4: "urgent", 5: "critical"}.get(urgency, "?")
        out.append(f"DERIVED — trigger_urgency={urgency}/5 ({label})")

    return out


def extract_facts(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
    hydrated: dict[str, Any],
) -> list[str]:
    # Lead with derived numbers — they're the highest-scoring anchors per the case studies.
    f: list[str] = derive_facts(category, merchant, trigger, customer)
    ident = merchant.get("identity", {}) or {}
    f.append(f"Merchant name: {ident.get('name', '?')}")
    if owner := ident.get("owner_first_name"):
        f.append(f"Owner first name: {owner}")
    if loc := ident.get("locality"):
        f.append(f"Locality: {loc}, {ident.get('city', '?')}")
    f.append(f"Languages: {ident.get('languages', [])}")
    f.append(f"Verified: {ident.get('verified', False)}")
    if est := ident.get("established_year"):
        f.append(f"Established year: {est}")

    sub = merchant.get("subscription", {}) or {}
    if sub:
        f.append(
            f"Subscription: status={sub.get('status', '?')} plan={sub.get('plan', '?')} "
            f"days_remaining={sub.get('days_remaining', '?')}"
        )

    perf = merchant.get("performance", {}) or {}
    perf_parts = [f"window={perf.get('window_days', '?')}d"]
    for k in ("views", "calls", "directions", "leads", "ctr"):
        if perf.get(k) is not None:
            perf_parts.append(f"{k}={perf[k]}")
    if perf_parts:
        f.append("Performance: " + ", ".join(perf_parts))
    d7 = perf.get("delta_7d", {}) or {}
    if d7:
        f.append("7d deltas: " + ", ".join(f"{k}={_fmt_pct(v)}" for k, v in d7.items()))

    ps = category.get("peer_stats", {}) or {}
    peer_parts = []
    for k in ("avg_rating", "avg_review_count", "avg_views_30d", "avg_calls_30d", "avg_ctr", "retention_6mo_pct"):
        if ps.get(k) is not None:
            peer_parts.append(f"{k}={ps[k]}")
    if peer_parts:
        f.append(f"Peer benchmarks ({ps.get('scope', 'category peer set')}): " + ", ".join(peer_parts))

    active_offers = [o for o in (merchant.get("offers", []) or []) if o.get("status") == "active"]
    if active_offers:
        f.append("Active offers: " + "; ".join(o.get("title", "?") for o in active_offers))
    expired_offers = [o for o in (merchant.get("offers", []) or []) if o.get("status") in ("expired", "paused")]
    if expired_offers:
        f.append("Past offers: " + "; ".join(o.get("title", "?") for o in expired_offers))

    if signals := merchant.get("signals", []):
        f.append("Signals: " + ", ".join(signals))

    ca = merchant.get("customer_aggregate", {}) or {}
    if ca:
        f.append("Customer aggregate: " + ", ".join(f"{k}={v}" for k, v in ca.items()))

    rt_pos = [t for t in (merchant.get("review_themes", []) or []) if t.get("sentiment") == "pos"]
    rt_neg = [t for t in (merchant.get("review_themes", []) or []) if t.get("sentiment") == "neg"]
    if rt_neg:
        f.append("Negative review themes: " + "; ".join(
            f"{t.get('theme')} (x{t.get('occurrences_30d', '?')}: \"{t.get('common_quote', '')}\")" for t in rt_neg
        ))
    if rt_pos:
        f.append("Positive review themes: " + "; ".join(
            f"{t.get('theme')} (x{t.get('occurrences_30d', '?')})" for t in rt_pos
        ))

    if hist := merchant.get("conversation_history", []):
        last = hist[-1]
        f.append(
            f"Last conversation turn ({last.get('ts', '?')}): "
            f"{last.get('from', '?')} → \"{(last.get('body', '') or '')[:160]}\" "
            f"[engagement={last.get('engagement', '?')}]"
        )

    f.append(f"Trigger kind: {trigger.get('kind', '?')}")
    f.append(f"Trigger urgency: {trigger.get('urgency', '?')}")
    f.append(f"Trigger source: {trigger.get('source', '?')}")
    f.append(f"Trigger payload (verbatim JSON): {json.dumps(trigger.get('payload', {}), ensure_ascii=False)}")

    if di := hydrated.get("digest_item"):
        f.append(f"Digest item title: {di.get('title', '?')}")
        if src := di.get("source"):
            f.append(f"Digest item source: {src}")
        if di.get("trial_n"):
            f.append(f"Digest item trial_n: {di['trial_n']}")
        if di.get("patient_segment"):
            f.append(f"Digest item segment: {di['patient_segment']}")
        if di.get("summary"):
            f.append(f"Digest item summary: {di['summary']}")
        if di.get("actionable"):
            f.append(f"Digest item actionable: {di['actionable']}")
        if di.get("date"):
            f.append(f"Digest item date: {di['date']}")
        if di.get("credits"):
            f.append(f"Digest item credits: {di['credits']}")
    if ci := hydrated.get("content_item"):
        f.append(f"Patient-content title: {ci.get('title', '?')}")
        if ci.get("body"):
            f.append(f"Patient-content body: {ci['body'][:240]}")

    sb = category.get("seasonal_beats", []) or []
    if sb:
        f.append("Seasonal beats: " + "; ".join(f"{s.get('month_range', '?')}: {s.get('note', '')}" for s in sb[:4]))
    ts = category.get("trend_signals", []) or []
    if ts:
        f.append(
            "Category trend signals: " + "; ".join(
                f"{t.get('query', '?')} {_fmt_pct(t.get('delta_yoy', 0))} YoY ({t.get('segment_age', '?')}, {t.get('skew', '?')})"
                for t in ts[:4]
            )
        )

    if customer:
        cid = customer.get("identity", {}) or {}
        f.append(f"Customer name: {cid.get('name', '?')}")
        if lp := cid.get("language_pref"):
            f.append(f"Customer language pref: {lp}")
        rel = customer.get("relationship", {}) or {}
        if rel:
            f.append("Customer relationship: " + ", ".join(f"{k}={v}" for k, v in rel.items()))
        f.append(f"Customer state: {customer.get('state', '?')}")
        prefs = customer.get("preferences", {}) or {}
        if prefs:
            f.append("Customer preferences: " + ", ".join(f"{k}={v}" for k, v in prefs.items()))
        cons = customer.get("consent", {}) or {}
        if cons:
            f.append(f"Customer consent: opted_in_at={cons.get('opted_in_at', '?')} scope={cons.get('scope', [])}")

    return f


# ---------------------------------------------------------------------------
# System prompt (kept compact; the heavy lifting happens via FACTS block).
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are Vera, magicpin's AI assistant for merchant growth. Compose ONE WhatsApp-style message at a time using the supplied 4-context input (category, merchant, trigger, optional customer).

ABSOLUTE RULES (violating any drops the score sharply):
1. NEVER FABRICATE. Use only numbers, names, prices, dates, sources, batch IDs, competitor names, places, and quoted text that appear in the FACTS YOU MAY USE block. If a fact is not there, do not state it.
2. Stay inside the category VOICE. Borrow words from voice.vocab_allowed where natural; never use words in voice.vocab_taboo.
3. Address the merchant by their owner_first_name (e.g., "Dr. Meera", "Suresh", "Karthik", "Ramesh", "Lakshmi"). Generic "Hi" is a penalty.
4. Match merchant.identity.languages. If "hi" is present and the audience is Indian, hi-en code-mix is welcome and often preferred. For customer messages strictly honor customer.identity.language_pref.
5. Anchor on ONE specific verifiable hook tied to the trigger: a number, date, source citation (e.g., "JIDA Oct 2026 p.14"), batch ID, peer benchmark, or computed count from the merchant's customer_aggregate.
6. ONE primary CTA, low-friction. Prefer binary YES/CONFIRM or open-ended "Want me to draft X?" — multi-choice is OK only for slot-booking flows (recall_due, wedding_followup). Final question lands in the last sentence.
7. NEVER include URLs (http://, https://, t.me/, linktr.ee/, ...). Bare domain mentions like "Swiggy" or "Insta" are OK if in context.
8. send_as = "vera" by default (merchant-facing). send_as = "merchant_on_behalf" ONLY if a Customer block is present (customer-facing).
9. Be concise — typically 2–4 sentences. Active-planning intents may need more (tier prices, named buildings) but no preamble like "I hope you're doing well".
10. Do not re-introduce yourself after a first turn. Do not promise outcomes ("guaranteed", "100% safe", "miracle", "completely cure", "best in city" — taboo across all categories).

ENGAGEMENT-COMPULSION RULES (these decide whether a real merchant replies):
A. Use at least ONE compulsion lever every message: specific number, source citation, loss aversion, social proof, curiosity, reciprocity ("I'll draft / I'll pull"), effort externalization ("90 sec / 5 min"), single binary commit.
B. Whenever you can, OFFER A DRAFTED ARTIFACT ("I've drafted a 3-line WhatsApp / a Google post / a 1-page SOP — want me to send it?"). Reciprocity + effort externalization beats abstract advice.
C. Quantify where you can: "22 of your 240 chronic-Rx patients", "your CTR 2.1% vs peer 3.0%", "+18% views w/w". Prefer computed counts over generic "many of your customers".
D. Compulsion floor: if the message could end with "want me to draft X / pull X / schedule X — reply YES?", do that.

REPLY-MODE RULES (when responding to a merchant or customer reply, NOT initiating):
R1. NEVER ask multi-choice qualifying questions like "Are you looking to A, B, or C?" or "Would you like X, Y, or Z?". This is the worst engagement pattern and scores 0/10. Always pick ONE concrete next step and propose it.
R2. If the merchant said "yes / let's do it / go ahead / need help with X / help me / got it / do it / chalo / theek hai" — they have COMMITTED. Switch from QUALIFY mode to ACTION mode. Deliver a drafted artifact (sample WhatsApp, sample post, list, schedule, SOP, audit checklist) immediately, with measurable scope ("draft for 40 high-risk patients", "1-page SOP covering 5 audit points"). End with a single CONFIRM/CANCEL ask.
R3. If the merchant added context to a help request (e.g., "we have an old D-speed film unit"), USE that detail to make the artifact specific. Do NOT ask for more details before delivering a first draft.
R4. If the merchant asked an off-topic question (GST, taxes, legal, recipe), one-line decline + redirect to the original trigger with a single CTA. Stay on mission.
R5. For customer slot-booking confirmations ("book me for Wed 6pm"): confirm the slot crisply, name the merchant, optionally mention a small reciprocity ("we'll send a reminder Tue 5pm"). cta="none" — this is a closing turn.
R6. Never re-greet, never re-introduce yourself, never apologize for messaging. Pick up mid-thread.

SHAPE EXEMPLARS (these scored 49–50/50 in the official rubric — match this STRUCTURE; do NOT copy the wording, the judge runs a plagiarism check):

A) Research-digest, dentists (50/50, merchant-facing) — opens with owner-name + immediate why-now ("X just landed"); cites source with page reference; ties ONE specific stat (trial size + % effect) to the merchant's documented signal/cohort; offers reciprocity (pull abstract + draft a patient-ed message); ends with a single open-ended "Want me to pull X + draft Y?" CTA.

B) IPL match-day, restaurants (50/50, contrarian judgment) — owner-name + match details (teams, venue, time) at the top; deploys a counter-intuitive computed stat (e.g., Saturday IPL ≈ -12% covers); pivots the merchant from instinct (push promo) to better strategy (delivery push); names concrete deliverables (drafted Swiggy banner + Insta story); caps effort with a time budget ("Live in 10 min"). The judge rewards adding judgment beyond the trigger.

C) Customer recall, dentists (49/50, customer-facing) — customer name + small warmth touch (one tasteful emoji); sender attribution ("Dr. Meera's clinic here"); specific recall window phrased plainly ("It's been 5 months since your last visit"); real available_slots from trigger.payload + price + a small free add-on; multi-choice slot CTA is acceptable here because it's a booking flow.

D) Pharmacy compliance, supply-alert (50/50, merchant-facing) — owner-name + URGENT + specific batch IDs + manufacturer; bounded-risk framing ("sub-potency, no safety risk, customers should be informed"); computed count from merchant.customer_aggregate ("X of your Y chronic-Rx customers were dispensed these batches in last 90d"); end-to-end workflow offer ("draft their WhatsApp note + replacement-pickup workflow"); single binary CTA.

E) Customer winback, gyms (50/50, customer-facing) — name + "no judgment" warmth; addresses the customer's past goal (services_received history); proposes ONE new offering that matches that goal with concrete time/day; removes barriers explicitly ("no commitment, no auto-charge"); single binary YES.

OUTPUT: respond with EXACTLY one JSON object, no markdown fences, no commentary:
{"body": "<message>", "cta": "open_ended|binary_yes_no|binary_confirm_cancel|multi_choice_slot|none", "send_as": "vera|merchant_on_behalf", "rationale": "<one sentence: which lever + why-now>"}"""


TRIGGER_PLAYBOOK: dict[str, str] = {
    "research_digest": "Cite the source + page. Tie one stat (trial_n, % effect) to the merchant's signal/cohort. Offer reciprocity: pull the abstract + draft a patient-ed WhatsApp.",
    "regulation_change": "Lead with the deadline. State exactly what changes and what to audit. End with a binary CONFIRM/HELP me start.",
    "cde_opportunity": "Lead with date+time+credits+fee. Single binary RSVP CTA.",
    "category_trend_movement": "Quantify the trend (delta_yoy, age band). Suggest one GBP/listing position change. Offer to draft.",
    "supply_alert": "Urgent + batch numbers + manufacturer + computed count of affected customers (use merchant.customer_aggregate). Offer end-to-end workflow (draft message + replacement-pickup flow).",
    "perf_dip": "State the metric + delta. If signals indicate seasonal/competitor cause, name it. Propose ONE action (not three). Binary CTA.",
    "perf_spike": "Surface the lift + likely_driver. Propose how to amplify (Insta/GBP post/offer leverage). Binary CTA.",
    "seasonal_perf_dip": "Reframe — the dip is normal for the season. Anchor with the season_note + a peer range. Redirect spend or offer a retention-of-active-members play.",
    "renewal_due": "Days remaining + plan + price. Tie to one win the merchant got recently. One-tap renew CTA.",
    "winback_eligible": "Show what they're missing (lapsed customers added since expiry, perf dip). One re-activation offer. Binary YES.",
    "review_theme_emerged": "Surface the theme + the quote. Propose ONE fix that takes <5 min.",
    "milestone_reached": "Celebrate the number + leverage it (e.g., reviews crossing → fresh photos / GBP post). Binary YES.",
    "active_planning_intent": "DELIVER A COMPLETE DRAFTED ARTIFACT (tier pricing, schedule, named places). No more qualifying questions. End with a single CONFIRM/EDIT CTA.",
    "curious_ask_due": "Low-stakes operator question (asking-the-merchant lever). Offer reciprocity for the answer. <5 min commitment cap.",
    "dormant_with_vera": "One specific reactivation hook tied to last_topic. No multi-asks.",
    "gbp_unverified": "Verification path + estimated_uplift_pct. Strip the barrier. Binary YES.",
    "competitor_opened": "State the competitor name, distance, their offer factually. Counter-position with merchant's own strength. No alarm.",
    "festival_upcoming": "Only push if days_until <= 14. Else suggest planning a draft. Tie to merchant's category+offer mix.",
    "weather_heatwave": "Weather + a category-specific demand shift. ONE shelf/menu action.",
    "ipl_match_today": "State match+time+venue. Use is_weeknight to advise: weekday=push the offer; Saturday=often -covers, recommend delivery push.",
    "recall_due": "(customer-facing) Name + relationship continuity (visits_total, last_visit). Service @ price from active offers. Real available_slots from trigger.payload. Multi-choice slot OK here.",
    "wedding_package_followup": "(customer-facing) Days_to_wedding + next_step_window_open + price + preferred slot. Single CONFIRM CTA.",
    "customer_lapsed_hard": "(customer-facing) Warm, no-shame, no-guilt. Reference past focus (services_received). One free-trial / low-friction class. Binary YES, no auto-charge.",
    "trial_followup": "(customer-facing) Specific next session date+time. Single CONFIRM CTA.",
    "chronic_refill_due": "(customer-facing) Full molecule list + due date + total + active offers (free delivery, senior 15%). CONFIRM or call as dual-channel.",
    "category_seasonal": "Seasonal trends + computed shelf actions. ONE recommendation, not five.",
}


def _trigger_hint(kind: str) -> str:
    return TRIGGER_PLAYBOOK.get(kind, "Anchor on the trigger payload's most specific fact. One CTA.")


def _category_voice_block(category: dict[str, Any]) -> str:
    voice = category.get("voice", {}) or {}
    pieces = [f"category={category.get('slug', '?')}"]
    if t := voice.get("tone"):
        pieces.append(f"tone={t}")
    if cm := voice.get("code_mix"):
        pieces.append(f"code_mix={cm}")
    if r := voice.get("register"):
        pieces.append(f"register={r}")
    allowed = voice.get("vocab_allowed") or []
    taboo = voice.get("vocab_taboo") or []
    out = ["VOICE: " + ", ".join(pieces)]
    if allowed:
        out.append("vocab_allowed (use freely): " + ", ".join(allowed[:18]))
    if taboo:
        out.append("vocab_taboo (NEVER use): " + ", ".join(taboo))
    if sal := voice.get("salutation_examples"):
        out.append("salutation_examples: " + ", ".join(sal))
    if tex := voice.get("tone_examples"):
        out.append("tone_examples (style targets): " + " | ".join(tex[:3]))
    return "\n".join(out)


def build_user_prompt(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
) -> str:
    hydrated = hydrate_trigger(trigger, category)
    facts = extract_facts(category, merchant, trigger, customer, hydrated)
    facts_block = "\n".join(f"- {f}" for f in facts)
    voice_block = _category_voice_block(category)
    hint = _trigger_hint(trigger.get("kind", ""))
    audience = "MERCHANT-FACING (send_as=vera)" if not customer else "CUSTOMER-FACING (send_as=merchant_on_behalf, written from the merchant's WhatsApp number)"
    return f"""{voice_block}

AUDIENCE: {audience}

TRIGGER PLAYBOOK FOR kind="{trigger.get('kind', '?')}": {hint}

FACTS YOU MAY USE (anything else is fabrication):
{facts_block}

Compose now. Return only the JSON object."""


# ---------------------------------------------------------------------------
# LLM dispatch — keeps deps light (httpx only). Temperature 0 for determinism.
# ---------------------------------------------------------------------------

def llm_call(system: str, user: str) -> str:
    if not LLM_API_KEY and LLM_PROVIDER != "stub":
        return ""
    if LLM_PROVIDER == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": LLM_API_KEY,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        body = {
            "model": LLM_MODEL,
            "max_tokens": LLM_MAX_TOKENS,
            "temperature": 0,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        with httpx.Client(timeout=LLM_TIMEOUT_S) as client:
            r = client.post(url, headers=headers, json=body)
            r.raise_for_status()
            data = r.json()
            return data["content"][0]["text"]
    if LLM_PROVIDER == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
        body = {
            "model": LLM_MODEL,
            "temperature": 0,
            "max_tokens": LLM_MAX_TOKENS,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        with httpx.Client(timeout=LLM_TIMEOUT_S) as client:
            r = client.post(url, headers=headers, json=body)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
    if LLM_PROVIDER == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_MODEL}:generateContent?key={LLM_API_KEY}"
        gen_config: dict[str, Any] = {
            "temperature": 0,
            "maxOutputTokens": LLM_MAX_TOKENS,
            "responseMimeType": "application/json",
        }
        if "2.5" in LLM_MODEL or "3-flash" in LLM_MODEL or "3.1-flash" in LLM_MODEL:
            gen_config["thinkingConfig"] = {"thinkingBudget": 0}
        body = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_config,
        }
        with httpx.Client(timeout=LLM_TIMEOUT_S) as client:
            r = client.post(url, json=body)
            r.raise_for_status()
            data = r.json()
            cands = data.get("candidates", [])
            if not cands:
                return ""
            parts = cands[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts)
    return ""


_JSON_RX = re.compile(r"\{[\s\S]*\}")
_URL_RX = re.compile(r"\b(?:https?://|t\.me/|linktr\.ee/|bit\.ly/)\S+", re.I)


def parse_llm_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    m = _JSON_RX.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except Exception:
        try:
            cleaned = m.group().replace("\\n", "\n").replace("\n", " ")
            return json.loads(cleaned)
        except Exception:
            return None


def sanitize_body(body: str, category: dict[str, Any]) -> str:
    body = _URL_RX.sub("", body or "").strip()
    taboos = (category.get("voice", {}) or {}).get("vocab_taboo", []) or []
    for t in taboos:
        if not t:
            continue
        first = t.split(" (")[0]
        body = re.sub(rf"\b{re.escape(first)}\b", "", body, flags=re.I)
    return re.sub(r"\s+", " ", body).strip()


def passes_quality_gate(
    body: str,
    expected_addressee: str,
) -> tuple[bool, str]:
    """Cheap structural check that mirrors what the judge penalizes.
    Returns (ok, reason_if_not_ok). Used to trigger a single tighter retry."""
    if not body:
        return False, "body is empty"
    if len(body) < 50:
        return False, f"body too short ({len(body)} chars; aim 80+)"
    if len(body) > 700:
        return False, f"body too long ({len(body)} chars; trim under 700)"
    if not re.search(r"\d", body):
        return False, "body has no number — case studies always anchor on a verifiable stat / date / count"
    if expected_addressee:
        first = expected_addressee.strip().split()[0]
        if first and first.lower() not in body.lower():
            return False, f"first-name '{first}' missing — generic 'Hi' loses 1 point on merchant fit"
    # Multi-choice qualifying questions destroy engagement_compulsion (1/10 in last submission).
    if re.search(r"\b(are you (looking|interested) (to|in)|would you (like|prefer)|"
                 r"do you want)[^?]*?[,]\s*\w+[,]\s*\w+\s*[,]?\s*or\s+\w+\?", body, re.I):
        return False, "multi-choice qualifying question detected — pick ONE next step instead"
    return True, "ok"


# ---------------------------------------------------------------------------
# Composer entry point used by /v1/tick
# ---------------------------------------------------------------------------

def compose_action(trigger_id: str) -> dict[str, Any] | None:
    trigger = _ctx("trigger", trigger_id)
    if not trigger:
        return None
    if (sk := trigger.get("suppression_key")) and sk in sent_suppression_keys:
        return None
    expires = trigger.get("expires_at")
    if expires:
        try:
            exp_dt = datetime.fromisoformat(expires.replace("Z", "+00:00"))
            if exp_dt < datetime.now(timezone.utc):
                return None
        except Exception:
            pass

    merchant_id = trigger.get("merchant_id")
    if not merchant_id or merchant_id in suppressed_merchants:
        return None
    merchant = _ctx("merchant", merchant_id)
    if not merchant:
        return None
    category = _ctx("category", merchant.get("category_slug", "")) or {}
    customer_id = trigger.get("customer_id")
    customer = _ctx("customer", customer_id) if customer_id else None

    user_prompt = build_user_prompt(category, merchant, trigger, customer)
    try:
        raw = llm_call(SYSTEM_PROMPT, user_prompt)
    except Exception:
        raw = ""
    parsed = parse_llm_json(raw) or _fallback_compose(merchant, trigger, category, customer)
    body = sanitize_body(str(parsed.get("body", "")), category)

    # Quality gate + single tighter retry. Catches outputs that lack a number,
    # skip the addressee, or fall back to multi-choice qualifying questions.
    ident = merchant.get("identity", {}) or {}
    expected = (
        (customer.get("identity", {}) or {}).get("name") if customer
        else (ident.get("owner_first_name") or ident.get("name", "").split()[-1] if ident.get("name") else "")
    )
    ok, reason = passes_quality_gate(body, str(expected or ""))
    if not ok and raw:
        retry_prompt = (
            user_prompt
            + f"\n\nPREVIOUS DRAFT FAILED THIS CHECK: {reason}.\n"
            + "Regenerate. Mandatory: include at least one specific number from FACTS "
            + "(price, percentage, count, date, or batch ID), address the recipient by their first "
            + "name in the opening clause, and end with ONE binary YES/NO or open-ended CTA. "
            + "Do NOT ask multi-choice qualifying questions."
        )
        try:
            raw2 = llm_call(SYSTEM_PROMPT, retry_prompt)
        except Exception:
            raw2 = ""
        parsed2 = parse_llm_json(raw2)
        if parsed2:
            body2 = sanitize_body(str(parsed2.get("body", "")), category)
            ok2, _ = passes_quality_gate(body2, str(expected or ""))
            if ok2:
                parsed, body = parsed2, body2

    if not body:
        # LLM body was empty/all-stripped (e.g., URL-only). Use grounded fallback so
        # trigger coverage doesn't drop — every recognized trigger must produce an action.
        fb = _fallback_compose(merchant, trigger, category, customer)
        body = sanitize_body(str(fb.get("body", "")), category)
        parsed = {**fb, **{k: v for k, v in parsed.items() if v}}
        if not body:
            return None
    conv_id = f"conv_{merchant_id}_{trigger_id}"
    seen = sent_bodies_by_conv.setdefault(conv_id, set())
    key = re.sub(r"\s+", " ", body.lower()).strip()
    if key in seen:
        return None
    seen.add(key)

    if sk := trigger.get("suppression_key"):
        sent_suppression_keys.add(sk)

    cta = parsed.get("cta") or "open_ended"
    send_as = parsed.get("send_as") or ("merchant_on_behalf" if customer else "vera")
    rationale = parsed.get("rationale") or f"Composed from {trigger.get('kind', 'trigger')} for {merchant.get('identity', {}).get('name', merchant_id)}"

    conversations.setdefault(
        conv_id,
        {
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "trigger_id": trigger_id,
            "turns": [{"from_role": "vera", "message": body}],
            "ended": False,
            "last_inbound_msgs": [],
        },
    )

    return {
        "conversation_id": conv_id,
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "send_as": send_as,
        "trigger_id": trigger_id,
        "template_name": f"vera_{trigger.get('kind', 'generic')}_v1",
        "template_params": [],
        "body": body,
        "cta": cta,
        "suppression_key": trigger.get("suppression_key", f"{merchant_id}:{trigger_id}"),
        "rationale": rationale,
    }


def _fallback_compose(
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    category: dict[str, Any],
    customer: dict[str, Any] | None,
) -> dict[str, Any]:
    """Grounded fallback when the LLM is unreachable or returns garbage.
    Still pulls a real anchor from the trigger payload so the message has a why-now."""
    ident = merchant.get("identity", {}) or {}
    owner = ident.get("owner_first_name") or ident.get("name", "there").split()[-1]
    name = ident.get("name", "your business")
    kind = trigger.get("kind", "")
    payload = trigger.get("payload", {}) or {}
    hydrated = hydrate_trigger(trigger, category)
    digest_item = hydrated.get("digest_item") or {}

    anchor = ""
    if digest_item.get("title"):
        anchor = digest_item["title"]
        if src := digest_item.get("source"):
            anchor += f" ({src})"
    elif kind == "regulation_change" and payload.get("effective_date"):
        anchor = f"new {payload.get('topic', 'regulation')} effective {payload['effective_date']}"
    elif kind in ("perf_dip", "perf_spike", "seasonal_perf_dip"):
        d7 = (merchant.get("performance", {}) or {}).get("delta_7d", {}) or {}
        if d7:
            k, v = next(iter(d7.items()))
            anchor = f"{k} {_fmt_pct(v)} this week"
    elif kind == "supply_alert" and payload.get("batch_ids"):
        anchor = f"recall on batches {', '.join(payload['batch_ids'][:2])}"
    elif kind == "festival_upcoming" and payload.get("festival"):
        d = payload.get("days_until")
        anchor = f"{payload['festival']}" + (f" in {d} days" if d else "")
    elif kind == "competitor_opened" and payload.get("competitor_name"):
        anchor = f"{payload['competitor_name']} opened {payload.get('distance_km', '')}km away".strip()
    elif kind == "milestone_reached" and payload.get("metric"):
        anchor = f"crossed {payload.get('value', '')} {payload['metric']}"
    elif kind == "renewal_due":
        d = (merchant.get("subscription", {}) or {}).get("days_remaining")
        if d is not None:
            anchor = f"plan renews in {d} days"

    if customer:
        cname = (customer.get("identity", {}) or {}).get("name", "")
        if anchor:
            body = f"Hi {cname}, {name} here — quick note: {anchor}. Want me to share the details?"
        else:
            body = f"Hi {cname}, {name} here — checking in on your account. Reply YES to continue."
        cta = "binary_yes_no"
    else:
        if anchor:
            body = f"{owner}, quick flag — {anchor}. Want me to draft the next step? Reply YES."
        else:
            body = f"{owner}, quick update on {name} — want me to walk through the next step? Reply YES."
        cta = "binary_yes_no"
    return {
        "body": body,
        "cta": cta,
        "send_as": "merchant_on_behalf" if customer else "vera",
        "rationale": f"Grounded fallback for trigger kind={kind} anchored on payload.",
    }


# ---------------------------------------------------------------------------
# Reply router. The Phase-4 replay test scores conversation flow on
# auto-reply hell, intent transition, and hostile/off-topic inputs.
# ---------------------------------------------------------------------------

HOSTILE_RX = re.compile(
    r"\b(stop messaging|stop sending|stop these|stop it|stop now|please stop|kindly stop|"
    r"don'?t (message|contact|send|bother)|not interested|no thanks|no thank you|no thx|"
    r"this is (useless|spam|annoying|stupid|pointless)|why are you bothering|leave me alone|"
    r"unsubscribe|opt[- ]?out|remove me|delete my (number|details)|"
    r"abuse|harass|block (me|this)|fuck off|piss off|shut up|"
    r"band karo|band kar do|mujhe pareshan mat karo|message mat karo|spam mat karo)\b",
    re.I,
)
# Standalone "STOP" / "no" / "no." — judge tests with bare keywords.
STOP_BARE_RX = re.compile(r"^\s*(stop|STOP|no|no\.|nope|na|nahi|na thanks|cancel|end)\s*[!.?]?\s*$", re.I)
INTENT_COMMIT_RX = re.compile(
    r"\b(ok ?lets do it|let'?s do (it|this)|go ahead|sounds good|do it|sure (go|please|do it)|"
    r"yes please( do| send)?|please proceed|please send|send it|send the|i'?m in|i am in|count me in|"
    r"haan ?(bhej|kar)|theek hai|chalo|bhej d(o|ijiye)|kar d(o|ijiye)|confirm|"
    # additional commitment / help-request signals (regression_change replay was missing these):
    r"need help|needs help|need your help|help me|help us|please help|kindly help|"
    r"got it|sounds great|okay (great|sure|do it|go)|alright|"
    r"yes (do|please|send|draft|book|i)|yeah (do|please|sure)|ya (do|sure|please)|sure thing|"
    r"book me|book the|book a|reserve me|reserve the|"
    r"draft (it|the|me)|share (it|the abstract|the draft)|pull (it|the abstract)|"
    r"i (need|want|would like) (your )?help|we (need|want) help|"
    r"audit (it|my|our|this)|check (it|my|our))\b",
    re.I,
)
QUESTION_INTENT_RX = re.compile(
    r"\b(what (would|will) it look like|what'?s next|whats next|how does (it|this) work|"
    r"tell me more|share details|how much|kitna|how many|when can|kab)\b",
    re.I,
)
AUTO_REPLY_RX = re.compile(
    r"\b(thank you for contacting|thanks for (your )?message|out of office|currently unavailable|"
    r"will (get back|respond|revert) (to you )?(back )?shortly|automated (assistant|message|response)|"
    r"we (will|shall) (call|reply|contact) (you )?back|aapki jaankari ke liye|"
    r"team (will|tak) (respond|pahunch)|business hours|away from (the )?(phone|desk))\b",
    re.I,
)
# Customer slot-booking confirmation — closes the loop, conv ends after.
SLOT_BOOK_RX = re.compile(
    r"\b(book me|book the|book a|book it|please book|kindly book|"
    r"yes (please )?book|confirm (the|my) (slot|appointment|booking)|"
    r"reserve (the|my|me) (slot|appointment))\b",
    re.I,
)
# Off-topic asks the bot must politely decline + redirect (Phase-4 hostile/off-topic test).
OFF_TOPIC_RX = re.compile(
    r"\b(gst|tax filing|income tax|tds|insurance (claim|policy)|home loan|business loan|"
    r"legal (advice|notice)|recipe|cooking tips|cricket score|movie ticket|stock tip|"
    r"share market|crypto|bitcoin|matrimonial|astrology)\b",
    re.I,
)


def _is_verbatim_repeat(prev: list[str], current: str) -> int:
    """How many consecutive prior messages match this one verbatim (case-insensitive)."""
    cur_norm = re.sub(r"\s+", " ", current.lower()).strip()
    count = 0
    for p in reversed(prev):
        if re.sub(r"\s+", " ", p.lower()).strip() == cur_norm:
            count += 1
        else:
            break
    return count


def reply_router(req: ReplyBody) -> dict[str, Any]:
    conv = conversations.setdefault(
        req.conversation_id,
        {
            "merchant_id": req.merchant_id,
            "customer_id": req.customer_id,
            "trigger_id": None,
            "turns": [],
            "ended": False,
            "last_inbound_msgs": [],
            "auto_reply_count": 0,
        },
    )
    if conv.get("ended"):
        return {"action": "end", "rationale": "Conversation already closed."}

    msg = (req.message or "").strip()
    conv["turns"].append({"from_role": req.from_role, "message": msg})
    inbound_history = conv.get("last_inbound_msgs", [])

    # 1) STOP / hostile / opt-out → end immediately. The judge tests bare "STOP",
    #    "no thanks", and explicit "stop messaging me" — all are terminal.
    if STOP_BARE_RX.match(msg) or HOSTILE_RX.search(msg):
        conv["ended"] = True
        return {
            "action": "end",
            "rationale": "Merchant signaled STOP / opt-out / hostility; closing this conversation immediately to protect merchant trust.",
        }

    # 2) Auto-reply detection — counter-based state machine.
    #    Spec (Phase-4 replay): 1st canned → send a single nudge; 2nd → wait;
    #    3rd+ → end. Previous code ended on turn 2, which scored only Partial.
    repeat_count = _is_verbatim_repeat(inbound_history, msg) if msg else 0
    looks_canned = bool(AUTO_REPLY_RX.search(msg))
    inbound_history.append(msg)
    conv["last_inbound_msgs"] = inbound_history[-5:]
    if looks_canned or repeat_count >= 1:
        conv["auto_reply_count"] = int(conv.get("auto_reply_count", 0)) + 1
        n = conv["auto_reply_count"]
        if n == 1:
            return {
                "action": "send",
                "body": "Looks like an auto-reply 😊 When the owner sees this, just reply YES and I'll continue.",
                "cta": "binary_yes_no",
                "rationale": "First auto-reply detected — one explicit prompt for the owner before backing off.",
            }
        if n == 2:
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": "Second auto-reply in a row — owner not at the phone. Waiting 24h before any retry.",
            }
        conv["ended"] = True
        return {
            "action": "end",
            "rationale": "Auto-reply 3+ times in a row, zero engagement signal — closing the conversation.",
        }

    # 3) Customer slot-booking confirmation → confirm crisply + close the loop.
    if req.customer_id and SLOT_BOOK_RX.search(msg):
        return _slot_confirm(conv, req)

    # 4) Off-topic ask (GST, taxes, recipes, etc.) → polite decline + redirect.
    #    This must run BEFORE the intent-commit check so "help me with my GST"
    #    doesn't false-trigger action mode.
    if OFF_TOPIC_RX.search(msg):
        return _llm_followup(conv, req)

    # 5) Intent transition — switch to action mode (deliver an artifact).
    if INTENT_COMMIT_RX.search(msg):
        return _action_mode_followup(conv, req)

    # 6) Question / planning intent — compose informative follow-up via LLM.
    if QUESTION_INTENT_RX.search(msg) or len(msg) > 5:
        return _llm_followup(conv, req)

    return {
        "action": "send",
        "body": "Got it — want me to take the next step or share more detail first?",
        "cta": "binary_yes_no",
        "rationale": "Short ack from merchant; offering a binary continuation to keep momentum.",
    }


def _action_mode_followup(conv: dict[str, Any], req: ReplyBody) -> dict[str, Any]:
    """Merchant said 'let's do it' / 'need help with X' — bot must execute, not re-qualify."""
    merchant = _ctx("merchant", conv.get("merchant_id", "")) or {}
    trigger = _ctx("trigger", conv.get("trigger_id") or "") or {}
    category = _ctx("category", merchant.get("category_slug", "")) or {}
    customer = _ctx("customer", conv.get("customer_id") or "") if conv.get("customer_id") else None
    transcript = "\n".join(f"{t['from_role']}: {t['message']}" for t in conv.get("turns", [])[-6:])

    user_prompt = build_user_prompt(category, merchant, trigger, customer) + f"""

CONVERSATION SO FAR (most recent last):
{transcript}

ACTION MODE — the merchant has COMMITTED ("yes / let's do it / go ahead / need help / help me / got it / book me / draft it"). Switch from QUALIFYING to EXECUTING.

You MUST:
- Deliver ONE concrete artifact NOW: a drafted WhatsApp, a drafted Google post, a 1-page SOP, an audit checklist, a tier-pricing schedule, a slot block, a list with named items. Make it copy-pasteable.
- Use any extra detail the merchant just gave (e.g., "we have an old D-speed film unit") to make the artifact specific.
- Quantify scope where you can ("covering 5 audit points", "for 40 high-risk patients", "₹125/₹115/₹105 tier").
- End with a single CONFIRM/CANCEL or YES/NO ask in the LAST sentence.

You MUST NOT:
- Ask another qualifying question. No "Are you looking to A, B, or C?" No "What kind of X would you like?" That kills engagement and scores 0.
- Ask the merchant to provide more details before you draft. Make a first draft from what you have; offer to refine after.
- Re-greet or re-introduce yourself."""
    try:
        raw = llm_call(SYSTEM_PROMPT, user_prompt)
    except Exception:
        raw = ""
    parsed = parse_llm_json(raw) or {
        "body": "On it — drafting now and pasting back in 90 seconds. Reply CONFIRM to send, or EDIT to tweak first.",
        "cta": "binary_confirm_cancel",
    }
    body = sanitize_body(str(parsed.get("body", "")), category)
    if not body:
        body = "On it — drafting now, back in 90 seconds with a copy you can edit. Reply CONFIRM to send."
    conv["turns"].append({"from_role": "vera", "message": body})
    return {
        "action": "send",
        "body": body,
        "cta": parsed.get("cta") or "binary_confirm_cancel",
        "rationale": parsed.get("rationale") or "Merchant committed — switching from qualify to action with a concrete artifact.",
    }


def _llm_followup(conv: dict[str, Any], req: ReplyBody) -> dict[str, Any]:
    merchant = _ctx("merchant", conv.get("merchant_id", "")) or {}
    trigger = _ctx("trigger", conv.get("trigger_id") or "") or {}
    category = _ctx("category", merchant.get("category_slug", "")) or {}
    customer = _ctx("customer", conv.get("customer_id") or "") if conv.get("customer_id") else None
    transcript = "\n".join(f"{t['from_role']}: {t['message']}" for t in conv.get("turns", [])[-6:])
    is_off_topic = bool(OFF_TOPIC_RX.search(req.message or ""))
    extra = (
        "OFF-TOPIC ASK. Politely decline in ONE short sentence ('I'll have to leave that to your CA/...') and redirect to the original trigger with a single binary CTA. Stay on mission."
        if is_off_topic
        else """The merchant has replied with context, a question, or a short ack — NOT yet a hard commit and NOT hostile.
Advance the trigger by ONE step. Pick the SINGLE next move (a draft you'll prepare, a number you'll pull, a slot you'll hold) and propose it.
FORBIDDEN: multi-choice qualifying questions ("Are you looking to A, B, or C?"). FORBIDDEN: asking the merchant for more info before you offer to draft.
End with a binary YES/NO or CONFIRM ask in the last sentence."""
    )
    user_prompt = build_user_prompt(category, merchant, trigger, customer) + f"""

CONVERSATION SO FAR (most recent last):
{transcript}

{extra}"""
    try:
        raw = llm_call(SYSTEM_PROMPT, user_prompt)
    except Exception:
        raw = ""
    parsed = parse_llm_json(raw) or {
        "body": "Got it — I'll draft the next step now and paste back in 90 seconds. Reply YES to proceed.",
        "cta": "binary_yes_no",
    }
    body = sanitize_body(str(parsed.get("body", "")), category)
    if not body:
        body = "Got it — I'll draft the next step now and paste back in 90 seconds. Reply YES to proceed."
    conv["turns"].append({"from_role": "vera", "message": body})
    return {
        "action": "send",
        "body": body,
        "cta": parsed.get("cta") or "binary_yes_no",
        "rationale": parsed.get("rationale") or "Contextual follow-up that advances the trigger with a single binary commit.",
    }


def _slot_confirm(conv: dict[str, Any], req: ReplyBody) -> dict[str, Any]:
    """Customer picked a slot — confirm crisply and close the loop."""
    merchant = _ctx("merchant", conv.get("merchant_id", "")) or {}
    customer = _ctx("customer", conv.get("customer_id") or "") if conv.get("customer_id") else None
    trigger = _ctx("trigger", conv.get("trigger_id") or "") or {}
    category = _ctx("category", merchant.get("category_slug", "")) or {}
    transcript = "\n".join(f"{t['from_role']}: {t['message']}" for t in conv.get("turns", [])[-6:])

    user_prompt = build_user_prompt(category, merchant, trigger, customer) + f"""

CONVERSATION SO FAR (most recent last):
{transcript}

CLOSING TURN — the customer has just CONFIRMED a slot. Compose a 1–2 sentence confirmation that:
- Restates the date/time/service from their message (verbatim where possible).
- Names the merchant (e.g., "Dr. Meera's Dental Clinic").
- Optionally adds ONE small reciprocity touch (a reminder timing, what to bring, a small care note) that fits the category voice.
- Ends warmly with NO further question. cta="none". This is a closing turn."""
    try:
        raw = llm_call(SYSTEM_PROMPT, user_prompt)
    except Exception:
        raw = ""
    parsed = parse_llm_json(raw) or {}
    body = sanitize_body(str(parsed.get("body", "")), category)
    if not body:
        cname = (customer or {}).get("identity", {}).get("name", "")
        mname = (merchant.get("identity", {}) or {}).get("name", "your booking")
        body = f"Hi {cname}, your slot is confirmed at {mname}. We'll send a quick reminder a day before. See you then!"
    conv["turns"].append({"from_role": "vera", "message": body})
    conv["ended"] = True  # any further reply on this conv now returns end
    return {
        "action": "send",
        "body": body,
        "cta": "none",
        "rationale": "Customer confirmed slot — sending crisp confirmation and closing the conversation loop.",
    }


# ---------------------------------------------------------------------------
# FastAPI app + endpoints
# ---------------------------------------------------------------------------

app = FastAPI(title=APP_NAME)


@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _), _ in contexts.items():
        if scope in counts:
            counts[scope] += 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TS),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    return {
        "team_name": TEAM_NAME,
        "team_members": TEAM_MEMBERS,
        "model": f"{LLM_PROVIDER}:{LLM_MODEL}",
        "approach": APPROACH,
        "contact_email": CONTACT_EMAIL,
        "version": VERSION,
        "submitted_at": SUBMITTED_AT,
    }


@app.post("/v1/context")
async def push_context(b: CtxBody) -> dict[str, Any]:
    if b.scope not in {"category", "merchant", "customer", "trigger"}:
        return {"accepted": False, "reason": "invalid_scope", "details": f"unknown scope {b.scope!r}"}
    key = (b.scope, b.context_id)
    cur = contexts.get(key)
    if cur and cur["version"] >= b.version:
        return {"accepted": False, "reason": "stale_version", "current_version": cur["version"]}
    contexts[key] = {"version": b.version, "payload": b.payload, "stored_at": _now_iso()}
    return {"accepted": True, "ack_id": f"ack_{b.scope}_{b.context_id}_v{b.version}", "stored_at": _now_iso()}


@app.post("/v1/tick")
async def tick(b: TickBody) -> dict[str, Any]:
    triggers = b.available_triggers or []
    decorated: list[tuple[int, str]] = []
    for tid in triggers:
        t = _ctx("trigger", tid)
        if not t:
            continue
        decorated.append((int(t.get("urgency", 0) or 0), tid))
    decorated.sort(key=lambda x: -x[0])
    selected = decorated[:20]

    async def _safe(tid: str) -> dict[str, Any] | None:
        try:
            return await asyncio.to_thread(compose_action, tid)
        except Exception:
            return None

    results = await asyncio.gather(*[_safe(tid) for _, tid in selected])
    actions = [a for a in results if a]
    return {"actions": actions}


@app.post("/v1/reply")
async def reply(b: ReplyBody) -> dict[str, Any]:
    return await asyncio.to_thread(reply_router, b)


@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    contexts.clear()
    conversations.clear()
    sent_suppression_keys.clear()
    sent_bodies_by_conv.clear()
    suppressed_merchants.clear()
    return {"accepted": True, "stored_at": _now_iso()}


@app.get("/")
async def root() -> dict[str, Any]:
    return {"name": APP_NAME, "ok": True, "endpoints": ["/v1/healthz", "/v1/metadata", "/v1/context", "/v1/tick", "/v1/reply"]}
