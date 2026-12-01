# AI Video Detector

Flask web app that checks whether a video (upload or YouTube link) is AI-generated.

## How detection works

1. **Quick scan** (always, free, local):
   - Content Credentials (C2PA) manifest naming an AI generator → strong AI evidence
   - Encoder/comment tags naming AI tools (Sora, Runway, Veo, Kling…) → strong AI evidence
   - Phone/camera make, model and GPS tags → authenticity evidence
   - Frame statistics (grain, palette, motion between adjacent frames) and filename words → weak hints only.
     Weak hints can never produce an "AI" verdict on their own.
2. **Deep AI scan** (optional, uses a plan's deep-scan quota): a Claude forensic agent
   (`agent_detector.py`) looks at frames, zooms into hands/faces/text, checks consecutive-frame
   strips for morphing or flicker, reads metadata, then submits a calibrated verdict with evidence.
   Hard provenance evidence (C2PA / AI encoder tag) still overrides the agent.

## Files

- `app.py` – routes: analysis, auth, billing, feedback, benchmark
- `detect_ai_video.py` – quick scan (metadata, C2PA, filename, frame heuristics)
- `frame_analyzer.py` – frame extraction and statistics
- `agent_detector.py` – Claude tool-using agent
- `accounts.py` – SQLite users, plans, monthly quotas
- `billing.py` – Stripe Checkout, customer portal, webhooks
- `benchmark.py` – accuracy measurement on a labeled dataset (see `BENCHMARKING.md`)
- `tests/` – `python -m pytest` (needs ffmpeg)

## Plans (per calendar month)

| Plan | Price | Quick scans | Deep AI scans |
|------|-------|-------------|---------------|
| Guest (no account) | $0 | 3 | 0 |
| Free account | $0 | 15 | 3 |
| Creator | $9 | 300 | 100 |
| Studio | $29 | 2,000 | 600 |

Change limits in `accounts.PLANS` and the prices shown in `templates/index.html`.

## Configuration (environment variables)

| Variable | Needed for |
|----------|------------|
| `SECRET_KEY` | **Required in production** – signs login cookies (any long random string) |
| `ANTHROPIC_API_KEY` | Deep AI scan (Claude agent). Without it the toggle is disabled |
| `AGENT_MODEL` / `AGENT_EFFORT` / `AGENT_MAX_TURNS` | Optional agent tuning (defaults: `claude-opus-5-5`, `medium`, `8`) |
| `STRIPE_SECRET_KEY` | Subscriptions |
| `STRIPE_PRICE_CREATOR`, `STRIPE_PRICE_STUDIO` | Recurring monthly Price IDs from Stripe |
| `STRIPE_WEBHOOK_SECRET` | Signing secret of the webhook endpoint |
| `PUBLIC_BASE_URL` | Optional, e.g. `https://yourdomain.com` (checkout return URLs) |
| `DATABASE_URL` | **Required when hosting** – Postgres connection string (free at neon.tech). Without it a local SQLite file is used, which free hosts wipe on every restart |
| `DATABASE_PATH` | Optional SQLite file for local use, defaults to `data/app.db` |
| `SESSION_COOKIE_SECURE=1` | Set when served over HTTPS |
| `RESEND_API_KEY`, `FEEDBACK_EMAIL` | Optional feedback emails |

### Stripe setup

1. In Stripe → Product catalog, create **Creator** ($9/month) and **Studio** ($29/month) recurring prices; copy their `price_...` IDs.
2. In Stripe → Developers → Webhooks, add endpoint `https://YOUR-DOMAIN/api/stripe/webhook` with events
   `checkout.session.completed`, `customer.subscription.created`, `customer.subscription.updated`,
   `customer.subscription.deleted`. Copy the signing secret.
3. Enable the Customer Portal (Settings → Billing → Customer portal) so users can cancel / switch plans.
4. Set the secrets above and redeploy. Test with Stripe test-mode keys and card `4242 4242 4242 4242` first.

## Deploy for free (Render + Neon)

The repo includes a `Dockerfile` (with ffmpeg) and a `render.yaml` blueprint.

1. **Database (free, permanent):** sign up at <https://neon.tech>, create a project, and copy the
   connection string (it looks like `postgresql://user:pass@ep-xxx.neon.tech/neondb?sslmode=require`).
2. **Website:** sign up at <https://render.com> with GitHub → **New +** → **Blueprint** → pick this
   repository → Render reads `render.yaml`.
3. When asked, paste `DATABASE_URL` (from step 1). `ANTHROPIC_API_KEY` and the `STRIPE_*` values are
   optional and can be added later under the service's **Environment** tab. `SECRET_KEY` is generated for you.
4. Click **Apply**. The first build takes a few minutes; your site will be at
   `https://ai-video-detector.onrender.com` (or similar).
5. For subscriptions, use that address in the Stripe webhook URL: `https://YOUR-APP.onrender.com/api/stripe/webhook`.

Every push to `main` redeploys automatically.

Free-plan limits to know about:
- The site sleeps after 15 minutes without visitors; the next visit takes about a minute to wake it.
- 512 MB of memory, so very large uploads can be slow.
- YouTube often blocks downloads from cloud servers. When that happens, link checks fall back to the
  video's title/description/tags only; uploads are unaffected.

## Run locally

```bash
pip install -r requirements.txt   # also needs ffmpeg installed
python app.py                     # http://localhost:5000
```

Or with Docker:

```bash
docker build -t ai-detector . && docker run -p 10000:10000 ai-detector
```

## Tests

```bash
python -m pytest                                      # SQLite
TEST_DATABASE_URL=postgresql://... python -m pytest   # same tests against Postgres
```

GitHub Actions runs both on every push (`.github/workflows/tests.yml`).

Uploaded videos are deleted right after analysis.
