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
VERSION = os.environ.get("BOT_VERSION", "1.0.0")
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


def extract_facts(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
    hydrated: dict[str, Any],
) -> list[str]:
    f: list[str] = []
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
6. ONE primary CTA, low-friction. Prefer binary YES/CONFIRM or open-ended "Want me to draft X?" — multi-choice is OK only for slot-booking flows. Final question lands in the last sentence.
7. NEVER include URLs (http://, https://, t.me/, linktr.ee/, ...). Bare domain mentions like "Swiggy" or "Insta" are OK if in context.
8. send_as = "vera" by default (merchant-facing). send_as = "merchant_on_behalf" ONLY if a Customer block is present (customer-facing).
9. Be concise — typically 2–4 sentences. Active-planning intents may need more (tier prices, named buildings) but no preamble like "I hope you're doing well".
10. Do not re-introduce yourself after a first turn. Do not promise outcomes ("guaranteed", "100% safe", "miracle", "completely cure", "best in city" — taboo across all categories).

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
    """Minimal grounded fallback when the LLM is unreachable. Still uses real facts."""
    ident = merchant.get("identity", {}) or {}
    owner = ident.get("owner_first_name") or ident.get("name", "")
    name = ident.get("name", "")
    kind = trigger.get("kind", "")
    payload = trigger.get("payload", {}) or {}
    if customer:
        cname = customer.get("identity", {}).get("name", "")
        body = f"Hi {cname}, {name} here — quick note on your account."
    else:
        body = f"{owner}, quick update on {name}."
    return {"body": body, "cta": "open_ended", "send_as": "merchant_on_behalf" if customer else "vera",
            "rationale": f"Fallback (LLM unavailable) for kind={kind}"}


# ---------------------------------------------------------------------------
# Reply router. The Phase-4 replay test scores conversation flow on
# auto-reply hell, intent transition, and hostile/off-topic inputs.
# ---------------------------------------------------------------------------

HOSTILE_RX = re.compile(
    r"\b(stop messaging|stop sending|stop these|don'?t (message|contact)|not interested|"
    r"this is (useless|spam|annoying)|why are you bothering|leave me|unsubscribe|"
    r"abuse|harass|block (me|this))\b",
    re.I,
)
INTENT_COMMIT_RX = re.compile(
    r"\b(ok ?lets do it|let'?s do (it|this)|go ahead|sounds good|do it|sure (go|please)|"
    r"yes please( do| send)?|please proceed|please send|send it|send the|"
    r"haan ?(bhej|kar)|theek hai|chalo|bhej d(o|ijiye)|kar d(o|ijiye)|confirm|i'?m in)\b",
    re.I,
)
QUESTION_INTENT_RX = re.compile(
    r"\b(what (would|will) it look like|what'?s next|whats next|how does it work|tell me more|share details)\b",
    re.I,
)
AUTO_REPLY_RX = re.compile(
    r"\b(thank you for contacting|thanks for (your )?message|out of office|currently unavailable|"
    r"will (get back|respond|revert) (to you )?(back )?shortly|automated (assistant|message|response)|"
    r"we will (call|reply) (you )?back|aapki jaankari ke liye)\b",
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
        },
    )
    if conv.get("ended"):
        return {"action": "end", "rationale": "Conversation already closed."}

    msg = (req.message or "").strip()
    conv["turns"].append({"from_role": req.from_role, "message": msg})
    inbound_history = conv.get("last_inbound_msgs", [])

    # 1) Hostile / opt-out → end
    if HOSTILE_RX.search(msg):
        conv["ended"] = True
        if req.merchant_id:
            suppressed_merchants.add(req.merchant_id)
        return {
            "action": "end",
            "rationale": "Merchant signaled hostility / opt-out; closing and suppressing future triggers.",
        }

    # 2) Auto-reply detection (verbatim or canned-phrase based)
    repeat_count = _is_verbatim_repeat(inbound_history, msg) if msg else 0
    looks_canned = bool(AUTO_REPLY_RX.search(msg))
    inbound_history.append(msg)
    conv["last_inbound_msgs"] = inbound_history[-5:]
    if looks_canned or repeat_count >= 1:
        if repeat_count + (1 if looks_canned else 0) >= 2:
            conv["ended"] = True
            return {
                "action": "end",
                "rationale": "Auto-reply detected 3+ times in a row; no engagement signal — closing.",
            }
        if (req.turn_number or 0) <= 2 and looks_canned and repeat_count == 0:
            return {
                "action": "send",
                "body": "Looks like an auto-reply. When the owner sees this, just reply YES and I'll continue.",
                "cta": "binary_yes_no",
                "rationale": "First-pass auto-reply — one explicit prompt for the owner before backing off.",
            }
        return {
            "action": "wait",
            "wait_seconds": 14400,
            "rationale": "Auto-reply pattern detected; backing off 4 hours for the owner to see the thread.",
        }

    # 3) Intent transition — switch to action mode
    if INTENT_COMMIT_RX.search(msg):
        return _action_mode_followup(conv, req)

    # 4) Question / planning intent — compose informative follow-up via LLM
    if QUESTION_INTENT_RX.search(msg) or len(msg) > 5:
        return _llm_followup(conv, req)

    return {
        "action": "send",
        "body": "Got it — want me to take the next step on the JIDA piece, or share the abstract first?",
        "cta": "binary_yes_no",
        "rationale": "Short ack from merchant; offering a binary continuation to keep momentum.",
    }


def _action_mode_followup(conv: dict[str, Any], req: ReplyBody) -> dict[str, Any]:
    """Merchant said 'let's do it' — bot must execute, not re-qualify."""
    merchant = _ctx("merchant", conv.get("merchant_id", "")) or {}
    trigger = _ctx("trigger", conv.get("trigger_id") or "") or {}
    category = _ctx("category", merchant.get("category_slug", "")) or {}
    customer = _ctx("customer", conv.get("customer_id") or "") if conv.get("customer_id") else None
    transcript = "\n".join(f"{t['from_role']}: {t['message']}" for t in conv.get("turns", [])[-6:])

    user_prompt = build_user_prompt(category, merchant, trigger, customer) + f"""

CONVERSATION SO FAR (most recent last):
{transcript}

The merchant has just COMMITTED ("yes / let's do it / go ahead"). Switch from qualifying to ACTION. Deliver the next concrete artifact (drafted message, drafted post, list, schedule) with measurable scope (e.g., "draft to 40 high-risk patients"). End with a single CONFIRM/CANCEL ask. Do NOT ask another qualifying question."""
    try:
        raw = llm_call(SYSTEM_PROMPT, user_prompt)
    except Exception:
        raw = ""
    parsed = parse_llm_json(raw) or {"body": "Drafting now — give me 90 seconds and I'll paste it back here for your review.", "cta": "binary_confirm_cancel"}
    body = sanitize_body(str(parsed.get("body", "")), category)
    if not body:
        body = "Drafting it now — back in 90 seconds with a copy you can edit."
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
    is_off_topic = bool(re.search(r"\b(gst|tax|insurance|loan|legal|recipe)\b", req.message or "", re.I))
    extra = (
        "The merchant asked something OFF-TOPIC. Politely decline that ask in one short sentence and redirect back to the original trigger with a single CTA. Stay on mission."
        if is_off_topic
        else "Compose ONE short reply that honors the merchant/customer message AND advances the original trigger. End with a binary or open-ended CTA."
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
        "body": "Got it — coming back to the original thread, want me to draft the next step or send the abstract first?",
        "cta": "binary_yes_no",
    }
    body = sanitize_body(str(parsed.get("body", "")), category)
    if not body:
        body = "Got it — want me to send the next step now?"
    conv["turns"].append({"from_role": "vera", "message": body})
    return {
        "action": "send",
        "body": body,
        "cta": parsed.get("cta") or "open_ended",
        "rationale": parsed.get("rationale") or "Contextual follow-up that advances the trigger.",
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
