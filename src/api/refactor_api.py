import os

api_dir = r"c:\Users\Yash Thokal\OneDrive\Desktop\Truthified AI project\src\api"
main_path = os.path.join(api_dir, "main.py")

with open(main_path, "r", encoding="utf-8") as f:
    content = f.read()

# We know build_app starts around line 530 and ends around 922.
# Let's extract the exact blocks.

def extract_block(text, start_marker, end_marker=None):
    start_idx = text.find(start_marker)
    if start_idx == -1: raise ValueError(f"Could not find {start_marker}")
    if end_marker:
        end_idx = text.find(end_marker, start_idx)
        if end_idx == -1: raise ValueError(f"Could not find {end_marker}")
        return text[start_idx:end_idx]
    return text[start_idx:]

header = content[:content.find("def build_app():")]

assess_block = extract_block(content, '    def _assess(product_id: str, title: str, brand: Optional[str] = None):', '    @app.get("/api/product/{product_id}")')
# unindent assess_block
assess_block = "\n".join([line[4:] if line.startswith("    ") else line for line in assess_block.split("\n")])

footer = extract_block(content, 'def _product_payload')

# Write services.py
services_code = header + assess_block + "\n" + footer
# Remove the last part where `app = None \n try: ...` from services
services_code = services_code[:services_code.find('app = None\ntry:')]
with open(os.path.join(api_dir, "services.py"), "w", encoding="utf-8") as f:
    f.write(services_code)

print("Created services.py")

# Now let's create the routers.
health_search_resolve = extract_block(content, '    @app.get("/api/health")', '    def _assess(')
health_search_resolve = "\n".join([line[4:] if line.startswith("    ") else line for line in health_search_resolve.split("\n")])
health_search_resolve = health_search_resolve.replace('@app.', '@router.')

product_and_stream = extract_block(content, '    @app.get("/api/product/{product_id}")', '    @app.get("/api/product/{product_id}/summary")')
product_and_stream = "\n".join([line[4:] if line.startswith("    ") else line for line in product_and_stream.split("\n")])
product_and_stream = product_and_stream.replace('@app.', '@router.')

ai_summary_and_units = extract_block(content, '    @app.get("/api/product/{product_id}/summary")', '    @app.get("/api/product/{product_id}/ask")')
ai_summary = extract_block(ai_summary_and_units, '    @app.get("/api/product/{product_id}/summary")', '    @app.get("/api/product/{product_id}/units")')
ai_summary = "\n".join([line[4:] if line.startswith("    ") else line for line in ai_summary.split("\n")])
ai_summary = ai_summary.replace('@app.', '@router.')

product_units = extract_block(ai_summary_and_units, '    @app.get("/api/product/{product_id}/units")')
product_units = "\n".join([line[4:] if line.startswith("    ") else line for line in product_units.split("\n")])
product_units = product_units.replace('@app.', '@router.')

ask_and_recent = extract_block(content, '    @app.get("/api/product/{product_id}/ask")', '    return app')
ask_and_recent = "\n".join([line[4:] if line.startswith("    ") else line for line in ask_and_recent.split("\n")])
ask_and_recent = ask_and_recent.replace('@app.', '@router.')

ask_block = extract_block(ask_and_recent, '@router.get("/api/product/{product_id}/ask")', '@router.get("/api/session/recent")')
recent_block = extract_block(ask_and_recent, '@router.get("/api/session/recent")')

# Write routers/scoring.py
scoring_code = f"""
from fastapi import APIRouter, Query
from typing import Optional
from src.api.services import _assess, _product_payload, _assess_events

router = APIRouter()

{product_and_stream}
"""
with open(os.path.join(api_dir, "routers", "scoring.py"), "w", encoding="utf-8") as f:
    f.write(scoring_code.strip() + "\n")

# Write routers/collection.py
collection_code = f"""
from fastapi import APIRouter, Query
from typing import Optional
from src.api.services import _assess, _product_payload, EVIDENCE_KIND, PRIMARY_SOURCES, TAU_FAB, _ASSESS_CACHE, _ASSESS_CACHE_TTL_S

router = APIRouter()

{health_search_resolve}
{product_units}
{recent_block}
"""
with open(os.path.join(api_dir, "routers", "collection.py"), "w", encoding="utf-8") as f:
    f.write(collection_code.strip() + "\n")

# Write routers/chat.py
chat_code = f"""
from fastapi import APIRouter, Query
from typing import Optional
from src.api.services import _assess, _product_payload

router = APIRouter()

{ai_summary}
{ask_block}
"""
with open(os.path.join(api_dir, "routers", "chat.py"), "w", encoding="utf-8") as f:
    f.write(chat_code.strip() + "\n")

# Write main.py
new_main_code = f"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import scoring, collection, chat

def build_app():
    app = FastAPI(title="Truthified AI", version="1.0")
    
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
        allow_headers=["*"]
    )

    app.include_router(scoring.router)
    app.include_router(collection.router)
    app.include_router(chat.router)

    return app

app = None
try:
    app = build_app()
except ImportError:
    pass
"""
with open(main_path, "w", encoding="utf-8") as f:
    f.write(new_main_code.strip() + "\n")

print("Done refactoring API")
