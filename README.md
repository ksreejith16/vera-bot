# Vera bot — magicpin AI Challenge submission

Single-file FastAPI bot that implements the 5 endpoints required by the magicpin
Vera AI Challenge harness: `GET /v1/healthz`, `GET /v1/metadata`,
`POST /v1/context`, `POST /v1/tick`, `POST /v1/reply` (plus an optional
`POST /v1/teardown`).

The composition path:

1. `/v1/context` stores categories, merchants, customers, and triggers in memory,
   idempotent on `(scope, context_id, version)`.
2. `/v1/tick` looks up each available trigger, hydrates the trigger's payload
   references against the category's `digest` / `patient_content_library`, builds
   a `FACTS YOU MAY USE` block from the four contexts, and calls the configured
   LLM with `temperature=0`. Output is sanitized (URL strip, taboo strip,
   anti-repetition) before being returned.
3. `/v1/reply` runs a deterministic router first (hostile → end, auto-reply →
   wait/end, intent commitment → action mode, off-topic → polite redirect) and
   only calls the LLM for grounded follow-ups.

State is in-memory; the bot must not be restarted during the test window.

---

## How to run locally (Windows PowerShell)

```powershell
cd C:\Users\SRKONAB\Downloads\magicpin-ai-challenge\bot
python -m venv .venv
. .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Pick ONE provider. Gemini 2.5 Flash on the free tier is the default.
$env:LLM_PROVIDER = "gemini"
$env:LLM_MODEL    = "gemini-2.5-flash"
$env:GEMINI_API_KEY = "..."

uvicorn app:app --host 0.0.0.0 --port 8080
```

Smoke test in another shell:

```powershell
curl http://localhost:8080/v1/healthz
curl http://localhost:8080/v1/metadata
```

Push the official seed dataset and fire one tick:

```powershell
$ds = "..\starter\dataset"

# Push category contexts
Get-ChildItem "$ds\categories\*.json" | ForEach-Object {
  $payload = Get-Content $_.FullName -Raw
  $body = @{ scope="category"; context_id=([System.IO.Path]::GetFileNameWithoutExtension($_.Name)); version=1; payload=($payload | ConvertFrom-Json); delivered_at=(Get-Date).ToString("o") } | ConvertTo-Json -Depth 50
  Invoke-RestMethod -Method POST -Uri "http://localhost:8080/v1/context" -ContentType "application/json" -Body $body
}

# Push merchants
$merchants = (Get-Content "$ds\merchants_seed.json" -Raw | ConvertFrom-Json).merchants
foreach ($m in $merchants) {
  $body = @{ scope="merchant"; context_id=$m.merchant_id; version=1; payload=$m; delivered_at=(Get-Date).ToString("o") } | ConvertTo-Json -Depth 50
  Invoke-RestMethod -Method POST -Uri "http://localhost:8080/v1/context" -ContentType "application/json" -Body $body
}

# Push triggers
$triggers = (Get-Content "$ds\triggers_seed.json" -Raw | ConvertFrom-Json).triggers
foreach ($t in $triggers) {
  $body = @{ scope="trigger"; context_id=$t.id; version=1; payload=$t; delivered_at=(Get-Date).ToString("o") } | ConvertTo-Json -Depth 50
  Invoke-RestMethod -Method POST -Uri "http://localhost:8080/v1/context" -ContentType "application/json" -Body $body
}

# Tick on the dentists research-digest trigger
$tick = @{ now=(Get-Date).ToString("o"); available_triggers=@("trg_001_research_digest_dentists") } | ConvertTo-Json
Invoke-RestMethod -Method POST -Uri "http://localhost:8080/v1/tick" -ContentType "application/json" -Body $tick
```

---

## Score yourself with the official judge simulator

1. Open `..\starter\judge_simulator.py` and set the CONFIG section (top of file):
   ```python
   BOT_URL = "http://localhost:8080"
   LLM_PROVIDER = "anthropic"   # or openai / gemini / deepseek / groq / openrouter / ollama
   LLM_API_KEY  = "..."
   LLM_MODEL    = ""             # leave empty for the provider default
   TEST_SCENARIO = "all"         # or "full_evaluation" once warmup passes
   ```
2. With the bot running, run:
   ```powershell
   cd ..\starter
   python judge_simulator.py
   ```
3. Iterate on the prompt in `app.py` until the AVERAGE SCORE hits 40+/50. Pay
   attention to the printed reasons under each dimension — the simulator's
   feedback is the same shape the real judge will use.

---

## Deploy options (you need a public URL)

The bot is stateless across deploys but **stateful within a deploy** — do not let
the host restart it during the test window. Pick one path and stick with it.

### A) Render.com — hands-off, stable URL (recommended for 3-day eval window)
1. Push this `bot/` folder to a GitHub repo.
2. On render.com, "New" → "Blueprint" → point at the repo. Render auto-detects
   `render.yaml`. Keep the **Starter** plan (always-on; the free tier sleeps and
   will fail healthz).
3. Add the secret `ANTHROPIC_API_KEY` (or your chosen provider key) in the
   Render dashboard. The blueprint already lists the other env vars.
4. Render gives you `https://vera-bot-xxxx.onrender.com`. That's your submission
   URL.

### B) Fly.io — free always-on tier
```powershell
# install flyctl, then
fly auth login
fly launch --no-deploy --name vera-bot-<your-handle>
fly secrets set ANTHROPIC_API_KEY=sk-ant-...
fly deploy
```

### C) ngrok — fastest, but laptop must stay on for ~3 days
```powershell
# install ngrok, sign up (free), set authtoken
ngrok config add-authtoken <token>
# in one shell:
uvicorn app:app --host 0.0.0.0 --port 8080
# in another:
ngrok http 8080
# submit the https://xxxx.ngrok-free.app URL it prints
```

---

## Submitting

Open https://magicpin.com/vera/ai-challenge → "Apply now" → 4-step journey →
Step 4 form. Fields:

- Full name: *Sreejith Konabai*
- Email: *sreejithkonabai@gmail.com*
- Phone: *<your 10-digit number>*
- Submission URL: *<your public bot URL>* (no trailing slash needed)
- LinkedIn (optional)

After submission keep the bot live for ~3 days while the judge harness runs
adaptive scoring. Selected candidates hear back by 5 May 2026.

---

## What's deliberately defended in the architecture

- **No-fabrication prompt + FACTS block** → minimizes the -2 fabrication penalty
  and unlocks specificity scores.
- **Trigger payload hydration** → `top_item_id` resolves to the actual JIDA paper
  (title, source, page, trial_n), which is what makes outputs cite real sources.
- **Per-category voice taboos enforced post-hoc** → catches "guaranteed",
  "miracle", "cure" etc. even if the LLM slips.
- **URL stripping** → avoids the -3 per URL penalty.
- **Suppression-key dedup + per-conversation body de-duplication** → kills the
  -2 anti-repetition penalty.
- **Reply router checks hostile / auto-reply / intent-commitment BEFORE calling
  the LLM** → wins the Phase-4 replay test (auto-reply hell, intent transition,
  hostile/off-topic).
- **Concurrent LLM calls in `/v1/tick` via `asyncio.to_thread`** → avoids the 30s
  per-call timeout when multiple triggers fire in a single tick.
- **Trigger playbook hint per `kind`** → biases the LLM toward the message shape
  that scored 9–10 in the official case studies (e.g., active_planning_intent →
  deliver complete artifact, not more questions).
