"""Trace the auto-reply state machine end-to-end through reply_router."""
import app as a


def fresh():
    a.conversations.clear()
    a.contexts.clear()


def fire(conv_id: str, msg: str, turn: int) -> dict:
    return a.reply_router(a.ReplyBody(
        conversation_id=conv_id,
        merchant_id="m_001_test",
        from_role="merchant",
        message=msg,
        turn_number=turn,
    ))


# --- 1. Auto-reply state machine: send -> wait -> end -> end ---
fresh()
auto = "Thank you for contacting our clinic. Our team will respond shortly."
seq = [fire("conv_auto", auto, t) for t in (2, 3, 4, 5)]
expected = ["send", "wait", "end", "end"]
got = [r.get("action") for r in seq]
print(f"auto-reply  expected={expected}  got={got}  {'OK' if got == expected else 'FAIL'}")

# --- 2. STOP bare -> end ---
fresh()
r = fire("conv_stop", "STOP", 2)
print(f"STOP        expected=end  got={r.get('action')}  {'OK' if r.get('action') == 'end' else 'FAIL'}")

# --- 3. Hostile sentence -> end ---
fresh()
r = fire("conv_host", "Stop messaging me. This is useless spam.", 2)
print(f"hostile     expected=end  got={r.get('action')}  {'OK' if r.get('action') == 'end' else 'FAIL'}")

# --- 4. After conv ends, any subsequent reply -> end ---
fresh()
fire("conv_post", "STOP", 2)
r = fire("conv_post", "actually wait", 3)
print(f"post-stop   expected=end  got={r.get('action')}  {'OK' if r.get('action') == 'end' else 'FAIL'}")

# --- 5. Empty body never returns send (would be -2 malformed) ---
# Action mode without LLM should still produce a non-empty body via the fallback.
fresh()
r = fire("conv_commit", "Got it doc — need help auditing my X-ray setup.", 2)
ok = r.get("action") == "send" and bool(r.get("body"))
print(f"commit-fallback  action={r.get('action')}  body_len={len(r.get('body') or '')}  {'OK' if ok else 'FAIL'}")
