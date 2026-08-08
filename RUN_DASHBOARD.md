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
cd frontend
npm install        # first time only
npm run dev
```

Open <http://localhost:5173>. Vite proxies `/api` to port 8000, so there is no
CORS story to explain and the frontend never needs the backend's host.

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
