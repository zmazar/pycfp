from fastapi.testclient import TestClient

from pycfp.services import picks
from pycfp.web.app import app
from tests.test_picks import pick_set  # noqa: F401  (fixture)

client = TestClient(app)


def test_board_renders_and_actions(pick_set):  # noqa: F811
    sid, (g1, _g2) = pick_set
    r = client.get(f"/board/{sid}")
    assert r.status_code == 200 and "Bowl A" in r.text and "Regenerate picks" in r.text

    r = client.post(f"/board/{sid}/flip/{g1}")
    assert r.status_code == 200 and "flipped" in r.text

    r = client.post(f"/board/{sid}/move", data={"game_id": g1, "index": 0})
    assert r.status_code == 200
    top = picks.board(sid)[0]
    assert top.game_id == g1 and top.pinned

    r = client.post(f"/board/{sid}/lock-all", data={"locked": "true"})
    assert r.status_code == 200 and all(row.locked for row in picks.board(sid))
    r = client.post(f"/board/{sid}/flip/{g1}")  # locked: error banner, not a crash
    assert r.status_code == 200 and "locked" in r.text.lower()


def test_results_sets_and_home(pick_set):  # noqa: F811
    sid, _ = pick_set
    assert client.get(f"/results/{sid}").status_code == 200
    r = client.get("/sets")
    assert r.status_code == 200 and "test" in r.text
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/board/{sid}"


def test_refresh_preview_makes_no_calls(pick_set):  # noqa: F811
    from pycfp.ingest import budget

    sid, _ = pick_set
    before = budget.calls_this_month()
    r = client.get(f"/board/{sid}/refresh")
    assert r.status_code == 200 and "API call" in r.text
    assert budget.calls_this_month() == before


def test_board_date_order_keeps_confidence(pick_set):  # noqa: F811
    sid, _ = pick_set
    client = TestClient(app)  # own cookie jar, so the order cookie doesn't leak
    client.post(f"/board/{sid}/generate")
    by_conf = picks.board(sid)
    by_date = picks.board(sid, "date")
    assert {(r.game_id, r.confidence) for r in by_conf} == {
        (r.game_id, r.confidence) for r in by_date}
    dates = [r.start_date for r in by_date]
    assert dates == sorted(dates)
    r = client.get(f"/board/{sid}?order=date")
    assert r.status_code == 200 and 'data-order="date"' in r.text
    assert "order=date" in r.headers["set-cookie"]
    # HTMX actions keep the remembered order
    assert 'data-order="date"' in client.post(f"/board/{sid}/generate").text


def test_every_page_has_the_theme_toggle(pick_set):  # noqa: F811
    sid, _ = pick_set
    for path in (f"/board/{sid}", f"/results/{sid}", "/sets", "/factors"):
        html = client.get(path).text
        assert 'id="theme-toggle"' in html and '[data-theme="dark"]' in html, path
        # The saved theme is applied in <head>, before the stylesheet, so pages never flash.
        assert html.index('localStorage.getItem("theme")') < html.index("<style>"), path
