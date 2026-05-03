"""Sanity-check the new quality gate + derived facts on a Dr. Meera fixture."""
import json
import sys
from pathlib import Path

# Windows console default cp1252 chokes on ₹ — switch stdout to utf-8 for this test only.
sys.stdout.reconfigure(encoding="utf-8")

import app as a

# Load the dentist category + a merchant from the seed dataset
ds = Path(__file__).parent.parent / "starter" / "dataset"
cat = json.loads((ds / "categories" / "dentists.json").read_text(encoding="utf-8"))
merchants = json.loads((ds / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
m = next(m for m in merchants if "drmeera" in m["merchant_id"].lower() or m.get("category_slug") == "dentists")

# A research-digest-shaped trigger
trg = {
    "id": "trg_test_research",
    "kind": "research_digest",
    "scope": "merchant",
    "source": "external",
    "merchant_id": m["merchant_id"],
    "urgency": 2,
    "payload": {"category": "dentists", "top_item_id": (cat.get("digest") or [{}])[0].get("id")},
}

print("=== DERIVED FACTS ===")
for line in a.derive_facts(cat, m, trg, None):
    print("  " + line)

print("\n=== QUALITY GATE ===")
expected_addressee = m.get("identity", {}).get("owner_first_name") or "Meera"
samples = [
    ("Dr. Meera, JIDA Oct 2026 p.14 dropped a 2,100-patient trial showing 3-month fluoride recall cuts caries 38% better in high-risk adults. Want me to pull the abstract + draft a patient-ed WhatsApp? Reply YES.", "should pass"),
    ("Hi, hope you're well. Just wanted to share something interesting we noticed.", "should fail (no number, no name)"),
    ("Dr. Meera, are you looking to focus on cleanings, whitening, or implants this quarter?", "should fail (multi-choice qualifier)"),
    ("Dr. Meera, quick check.", "should fail (too short)"),
]
for body, label in samples:
    ok, reason = a.passes_quality_gate(body, expected_addressee)
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}: {reason if not ok else 'ok'}")
