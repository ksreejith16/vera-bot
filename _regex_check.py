"""Quick regex classifier sanity-check against the judge's actual messages."""
import app as a

cases = [
    ("STOP",                                                                                 "stop"),
    ("stop.",                                                                                "stop"),
    ("Stop messaging me. This is useless spam.",                                             "stop"),
    ("not interested",                                                                       "stop"),
    ("no thanks",                                                                            "stop"),
    ("Got it doc - need help auditing my X-ray setup. We have an old D-speed film unit.",    "commit"),
    ("yes please send the abstract",                                                         "commit"),
    ("Ok lets do it. What's next?",                                                          "commit"),
    ("haan bhej do",                                                                         "commit"),
    ("Yes please book me for Wed 5 Nov, 6pm.",                                               "slot"),
    ("book me for Thu 6pm",                                                                  "slot"),
    ("Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly.",   "auto"),
    ("Btw can you also help me with my GST filing?",                                         "off-topic"),
    ("Tell me more about it",                                                                "question"),
]

def classify(msg: str) -> str:
    """Mirror reply_router order so the test reflects real routing."""
    if a.STOP_BARE_RX.match(msg) or a.HOSTILE_RX.search(msg):
        return "stop"
    if a.AUTO_REPLY_RX.search(msg):
        return "auto"
    if a.SLOT_BOOK_RX.search(msg):
        return "slot"
    if a.OFF_TOPIC_RX.search(msg):
        return "off-topic"
    if a.INTENT_COMMIT_RX.search(msg):
        return "commit"
    if a.QUESTION_INTENT_RX.search(msg):
        return "question"
    return "fallback"

ok = 0
total = len(cases)
for msg, expected in cases:
    got = classify(msg)
    mark = "OK  " if got == expected else "FAIL"
    if got == expected:
        ok += 1
    print(f"{mark}  expected={expected:10s}  got={got:10s}  msg={msg[:70]}")
print(f"\n{ok}/{total} pass")
