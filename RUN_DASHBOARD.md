# Running the dashboard

Two processes. Start the API first — the frontend is a thin view over it and
does no scoring of its own.

## 1. API (terminal 1)

```
python -m uvicorn src.api.main:app --port 8000
```

Check it: <http://127.0.0.1:8000/api/health> → `{"ok": true}`

## 2. Frontend (terminal 2)

```
npm run dev        # from the PROJECT ROOT -- delegates to frontend/
```

First time only: `npm run install:frontend`

`npm run dev` works from the project root *and* from `frontend/`. Running it
from the root used to fail with ENOENT because package.json lived only in
`frontend/`, which is a bad thing to discover mid-demo.

Open <http://localhost:5173>. Vite proxies `/api` to port 8000, so there is no
CORS story to explain and the frontend never needs the backend's host.

The API log prints one `timing` line per assessment (seconds per stage:
reddit, amazon_in, youtube_wait, sentiment, analysis, scoring). Use it to see
where a slow check spent its time. The NLP models load in the background when
the API starts (`TRUTHIFIED_WARMUP=0` turns that off), so the first check
after a restart doesn't pay for them.

## Deploying (one process)

```
SITE_URL=https://your-domain.example npm run build   # in frontend/
python -m uvicorn src.api.main:app --port 8000
```

When `frontend/dist` exists, the API serves the built site too, including
direct links to `/product/...` and `/methodology`. `SITE_URL` makes the
link-preview image URLs absolute and emits `sitemap.xml`.

`robots.txt` is always emitted and blocks `/product/`, `/browse` and `/api/`.
Opening a product page starts a live scrape, so crawlers must never follow
one. Product pages also send `X-Robots-Tag: noindex`.

`frontend/scripts/make_brand_images.py` regenerates the favicon and the
share image.

## If the frontend fails during the demo

**The API alone is a complete demonstration.** Every number the dashboard shows
comes from it, and it can be driven with a browser or curl:

```
curl "http://127.0.0.1:8000/api/search?q=boat rockerz 255 pro"
curl  http://127.0.0.1:8000/api/product/IN-BOAT-RKZ255PRO
curl "http://127.0.0.1:8000/api/product/IN-BOAT-RKZ255PRO/units?factor=f3"
```

`python demo.py --name "boat rockerz 255 pro"` is a third independent path and
returns the same score. That equality is asserted in `tests/test_api.py`.

## Products worth showing

| product | why |
|---|---|
| `boat rockerz 255 pro` | f3 fires — 22 of 75 units come from declared sponsored videos |
| `B002WBX7TQ` | has f4, so all available factors are populated |
| `IN-PTRON-BASSBUDSDUO` | refused: "Insufficient evidence" rendered as a first-class outcome, not an error |
