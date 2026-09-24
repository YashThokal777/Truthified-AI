import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import scoring, collection, chat, details, research

def build_app():
    app = FastAPI(title="Truthified AI", version="1.0")

    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
        allow_headers=["*"]
    )

    app.include_router(scoring.router)
    app.include_router(collection.router)
    app.include_router(chat.router)
    app.include_router(details.router)
    app.include_router(research.router)

    return app

app = None
try:
    app = build_app()
except ImportError:
    pass
