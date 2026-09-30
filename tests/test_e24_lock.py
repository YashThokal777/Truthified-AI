"""E24's pre-registration lock and its underpowered path (no real data)."""

from unittest.mock import patch

from src.eval import e24_product_score as E24


def test_prereg_matches_its_lock():
    assert E24.prereg_hash() == E24.PREREG_SHA256


def test_edited_prereg_refuses_to_run(tmp_path, monkeypatch):
    edited = tmp_path / "prereg.md"
    edited.write_text(E24.PREREG.read_text(encoding="utf-8") + "\nsneaky edit\n", encoding="utf-8")
    monkeypatch.setattr(E24, "PREREG", edited)
    assert E24.main(["--verify-lock"]) == 2


def test_too_few_products_draws_no_conclusion(tmp_path, monkeypatch):
    monkeypatch.setattr(E24, "OUT_PATH", tmp_path / "e24.json")
    with patch.object(E24, "load_products", return_value=[("P1", "Some Phone 5")]), \
         patch.object(E24, "load_units", return_value={}), \
         patch.object(E24, "prepare", return_value={}):
        assert E24.main([]) == 0
    import json
    report = json.loads((tmp_path / "e24.json").read_text(encoding="utf-8"))
    assert report["outcome"] == "underpowered" and report["n_included"] == 0
