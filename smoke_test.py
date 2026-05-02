"""Push the official seed dataset into a running bot and fire a sample tick.

Usage (with the bot running on port 8080):
  python smoke_test.py
  python smoke_test.py --bot http://127.0.0.1:8080 --dataset ../starter/dataset
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib import request as urlrequest, error as urlerror


def post(url: str, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urlrequest.Request(url, data=body, method="POST",
                             headers={"Content-Type": "application/json"})
    try:
        resp = urlrequest.urlopen(req, timeout=30)
        return json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as e:
        return {"_error": f"HTTP {e.code}", "_body": e.read().decode("utf-8", errors="replace")}
    except Exception as e:
        return {"_error": str(e)}


def get(url: str) -> dict:
    try:
        resp = urlrequest.urlopen(url, timeout=10)
        return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return {"_error": str(e)}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def push_context(bot: str, scope: str, cid: str, payload: dict) -> bool:
    r = post(f"{bot}/v1/context", {
        "scope": scope, "context_id": cid, "version": 1,
        "payload": payload, "delivered_at": now_iso(),
    })
    if r.get("accepted"):
        return True
    print(f"  FAIL  {scope}/{cid}: {r}")
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bot", default="http://127.0.0.1:8080")
    parser.add_argument("--dataset", default=str(Path(__file__).parent.parent / "starter" / "dataset"))
    parser.add_argument("--trigger", default="trg_001_research_digest_dentists",
                        help="trigger id to test in /v1/tick")
    args = parser.parse_args()

    ds = Path(args.dataset)
    if not ds.exists():
        print(f"dataset not found: {ds}")
        return 1

    print(f"Bot:     {args.bot}")
    print(f"Dataset: {ds}")
    print()
    print(f"healthz: {get(args.bot + '/v1/healthz')}")
    print(f"metadata: {get(args.bot + '/v1/metadata')}")
    print()

    print("Pushing categories...")
    cats = sorted((ds / "categories").glob("*.json"))
    for f in cats:
        ok = push_context(args.bot, "category", f.stem, json.loads(f.read_text(encoding="utf-8")))
        if ok:
            print(f"  OK    category/{f.stem}")

    print("\nPushing merchants...")
    merchants = json.loads((ds / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    for m in merchants:
        ok = push_context(args.bot, "merchant", m["merchant_id"], m)
        if ok:
            print(f"  OK    merchant/{m['merchant_id']}")

    print("\nPushing triggers...")
    triggers = json.loads((ds / "triggers_seed.json") .read_text(encoding="utf-8"))["triggers"]
    for t in triggers:
        ok = push_context(args.bot, "trigger", t["id"], t)
        if ok:
            print(f"  OK    trigger/{t['id']} (kind={t.get('kind')}, urgency={t.get('urgency')})")

    customers_path = ds / "customers_seed.json"
    if customers_path.exists():
        print("\nPushing customers...")
        cdata = json.loads(customers_path.read_text(encoding="utf-8"))
        cust_list = cdata.get("customers") or cdata.get("customer") or []
        for c in cust_list:
            ok = push_context(args.bot, "customer", c["customer_id"], c)
            if ok:
                print(f"  OK    customer/{c['customer_id']}")

    print("\nhealthz after load:")
    print(json.dumps(get(args.bot + "/v1/healthz"), indent=2))

    print(f"\nFiring tick on '{args.trigger}'...")
    t0 = time.time()
    r = post(f"{args.bot}/v1/tick", {"now": now_iso(), "available_triggers": [args.trigger]})
    print(f"  tick latency: {(time.time() - t0) * 1000:.0f} ms")
    print(json.dumps(r, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
