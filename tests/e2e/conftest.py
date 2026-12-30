"""docs/ をローカルで配信するための準備（テストのたびに空いているポートで立ち上げ、終わったら止める）。"""
import functools
import http.server
import pathlib
import socketserver
import threading

import pytest

DOCS = pathlib.Path(__file__).resolve().parents[2] / "docs"


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # 配信の記録は出さない
        pass


@pytest.fixture(scope="session")
def base_url():
    handler = functools.partial(_Quiet, directory=str(DOCS))
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        yield f"http://127.0.0.1:{port}/"
        httpd.shutdown()


@pytest.fixture
def page():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(locale="ja-JP", timezone_id="Asia/Tokyo",
                                      viewport={"width": 1400, "height": 900})
        pg = context.new_page()
        try:
            yield pg
        finally:
            context.close()
            browser.close()


@pytest.fixture
def browser_phone():
    """スマホ（指で押す画面）。幅を渡すと新しい画面を返す"""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        yield lambda width: browser.new_context(locale="ja-JP", timezone_id="Asia/Tokyo", viewport={"width": width, "height": 800}, has_touch=True, is_mobile=True).new_page()
        browser.close()
