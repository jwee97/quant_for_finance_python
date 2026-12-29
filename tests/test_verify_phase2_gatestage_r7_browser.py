"""INDEPENDENT verification (gate stage round 7): in a real browser the Storage page's 'Back up everything' flow works in shadow (a zip is downloaded through the split backup + export routes) and is refused under a SYNTHETIC activation
record without any bytes reaching the page. One browser test at a time. NOT written by the implementer."""
from __future__ import annotations

import pytest

from src.dataplatform import gate
from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree
from tests.test_verify_phase2_gatestage_r3_browser import browser, live, rt  # noqa: F401
from tests.test_webapp_labauth_browser import _open
from tests.test_webapp_research_browser import open_tab

pytest.importorskip("playwright.sync_api")


def _goto_storage(pg):
    open_tab(pg, "data")
    pg.wait_for_selector("[data-role=storage] table.data", timeout=30_000)


def test_shadow_backup_button_downloads_a_zip(browser, rt):  # noqa: F811
    running, app, sec = rt
    pg = _open(browser, running)
    try:
        _goto_storage(pg)
        with pg.expect_download(timeout=60_000) as dl:
            pg.click("[data-role=storage] button:text-is('Back up everything')")
        assert dl.value.suggested_filename.startswith("quant-lab-backup-") and dl.value.suggested_filename.endswith(".zip")
        assert any("/api/storage/backup-download" in u for _m, u, _h, _b in pg.reqs)
    finally:
        pg.close()


def test_enforced_backup_button_is_refused_and_no_bytes_reach_the_page(browser, rt, tmp_path_factory, monkeypatch):  # noqa: F811
    running, app, sec = rt
    tree = tmp_path_factory.mktemp("act")
    make_activated_tree(tree)
    real = gate._activation
    monkeypatch.setattr(gate, "_activation", lambda root=None: real(tree if root is None else root))
    gate._ACTIVATION_CACHE.clear()
    pg = _open(browser, running)
    try:
        assert gate.current_mode()["source"] == "activation_record"
        _goto_storage(pg)
        downloads = []
        pg.on("download", lambda d: downloads.append(d))
        pg.click("[data-role=storage] button:text-is('Back up everything')")
        pg.wait_for_timeout(3000)
        assert downloads == []
        html = pg.content()
        assert "zip_base64" not in html and "UEsDB" not in html
        assert not any("/api/storage/backup-download" in u for _m, u, _h, _b in pg.reqs)         # the export route is not even requested when the backup route was refused
    finally:
        gate._ACTIVATION_CACHE.clear()
        pg.close()
