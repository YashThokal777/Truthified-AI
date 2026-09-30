"""
src/api/main.py serving the built frontend (deploy-ready, 2026-09-24):
client-side routes fall back to index.html, API paths never do, product
pages carry a server-side noindex, and nothing outside dist is reachable.
"""

import pytest
from fastapi.testclient import TestClient

from src.api.main import build_app


@pytest.fixture
def client(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=root></div>", encoding="utf-8")
    (dist / "assets" / "app-abc123.js").write_text("console.log(1)", encoding="utf-8")
    (dist / "robots.txt").write_text("User-agent: *\nDisallow: /product/\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside dist", encoding="utf-8")
    return TestClient(build_app(frontend_dist=dist))


def test_deep_links_get_the_app(client):
    for path in ("/", "/methodology", "/browse", "/product/LIVE-x/research?title=Phone"):
        r = client.get(path)
        assert r.status_code == 200 and "id=root" in r.text, path


def test_product_and_browse_pages_are_noindex(client):
    assert client.get("/product/LIVE-x/overview?title=P").headers["x-robots-tag"] == "noindex, nofollow"
    assert client.get("/browse").headers["x-robots-tag"] == "noindex, nofollow"
    assert "x-robots-tag" not in client.get("/methodology").headers


def test_static_files_and_robots(client):
    assert client.get("/assets/app-abc123.js").text == "console.log(1)"
    assert "Disallow: /product/" in client.get("/robots.txt").text


def test_api_paths_never_fall_back(client):
    assert client.get("/api/no-such-endpoint").status_code == 404
    assert client.get("/api/session/recent").status_code == 200


def test_nothing_outside_dist(client):
    r = client.get("/..%2Fsecret.txt")
    assert "outside dist" not in r.text


def test_no_dist_no_frontend_routes(tmp_path):
    app = build_app(frontend_dist=tmp_path / "missing")
    assert TestClient(app).get("/methodology").status_code == 404
