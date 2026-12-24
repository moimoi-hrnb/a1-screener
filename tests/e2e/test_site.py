"""A1 判定ボードの画面テスト（E2E）。

docs/ をローカルで配信し、本物のブラウザ（Chromium）で開いて、人が見るのと同じ画面を確かめる。
サイトの中身は変えない。信用残（パスワード付き）の部分には触らない。

ローカルで動かす:
    pip install "playwright>=1.48" pytest
    python -m playwright install chromium
    python -m pytest tests/e2e -q
"""
import datetime as dt
import re

import pytest

MAX_AGE_DAYS = 7  # 年末年始・連休でも誤報しない幅（データの日付が今日から何日前まで許すか）
JST = dt.timezone(dt.timedelta(hours=9))


def _open(page, base_url, market):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base_url, wait_until="domcontentloaded")
    # 表の件数が出るまで待つ（データの読み込みが終わった合図）
    page.wait_for_function("() => /すべて\\s*\\d+/.test(document.querySelector('#counts')?.innerText || '')",
                           timeout=60_000)
    # 前回のタブを覚えていても関係ないように、市場のタブを必ず押す
    name, mark = ("米国株", "S&P500") if market == "us" else ("日本株", "データの日付")
    page.get_by_role("button", name=name, exact=True).click()
    page.wait_for_function(
        "m => (document.querySelector('#status')?.innerText || '').includes(m)", arg=mark, timeout=60_000)
    if market == "jp":
        page.wait_for_function("() => !/S&P500/.test(document.querySelector('#status')?.innerText || '')",
                               timeout=60_000)
    return errors


def _total(page):
    m = re.search(r"すべて\s*(\d+)", page.locator("#counts").inner_text())
    assert m, "件数の欄（すべて N）が見つからない"
    return int(m.group(1))


def _data_date(page):
    m = re.search(r"データの日付\s*(\d{4}-\d{2}-\d{2})", page.locator("#status").inner_text())
    assert m, "「データの日付」が見つからない"
    return dt.date.fromisoformat(m.group(1))


@pytest.mark.parametrize("market,min_total", [("jp", 1000), ("us", 500)])
def test_market_board(page, base_url, market, min_total):
    errors = _open(page, base_url, market)
    assert page.title() == "A1 判定ボード"
    assert _total(page) >= min_total, f"{market}: 銘柄数が少なすぎる（計算かデータの取得に失敗した可能性）"
    age = (dt.datetime.now(JST).date() - _data_date(page)).days
    assert 0 <= age <= MAX_AGE_DAYS, f"{market}: データの日付が {age} 日前のまま（更新が止まっている可能性）"
    # 表の見出しがあり、判定の列が並んでいる
    assert page.locator("#head").count() == 1
    assert "判定" in page.locator("#head").inner_text()
    assert not errors, f"{market}: ページのスクリプトでエラー: {errors[:3]}"


def test_theme_panel(page, base_url):
    errors = _open(page, base_url, "jp")
    page.locator("#gpbtn").click()
    page.wait_for_function("() => /テーマ・\\d+銘柄/.test(document.querySelector('#gp')?.innerText || '')",
                           timeout=30_000)
    n = len(re.findall(r"テーマ・\d+銘柄", page.locator("#gp").inner_text()))
    assert n >= 5, f"テーマ・業種の一覧が {n} 件しか出ていない"
    assert not errors, f"テーマ・業種でスクリプトのエラー: {errors[:3]}"


@pytest.mark.parametrize("market", ["jp", "us"])
def test_map_page(page, base_url, market):
    """地図（v155）：開く・種類を切り替える・丸を押すと中身が出る・閉じる。データがまだ無いときは、その旨が出る"""
    errors = _open(page, base_url, market)
    page.locator("#mpbtn").click()
    page.wait_for_selector("#mp svg.map text", timeout=30_000)
    if page.evaluate("() => !!MP.data"):
        for kind, least in (("テーマ", 10), ("業種", 15)):
            page.locator(f'#mp [data-v="{kind}"]').click()
            n = page.locator("#mp svg.map g.pt").count()
            assert n >= least, f"地図（{kind}）の丸が {n} 個しか出ていない"
        page.locator("#mp svg.map g.pt").first.click()
        page.wait_for_selector("#mp .sd .kv", timeout=5_000)
        # テーマから銘柄の地図へ（v156）
        page.locator("#mp [data-km]").click()
        assert page.evaluate("() => MP.hits.length") > 0, "テーマの銘柄の地図に丸が出ていない"
        # 丸の中心は、自分の区画の外に出ない（銘柄：縦の線と横の線で分かれる）
        page.locator('#mp [data-v="K"]').click()
        assert page.evaluate("() => MP.hits.length") > 0, "銘柄の地図に丸が出ていない"
        page.locator('#mp [data-sc="all"]').click()
        assert page.evaluate("() => MP.hits.length") >= 30, "全銘柄の地図に丸が出ていない"
        bad = page.evaluate("""() => MP.hits.filter(o => { const b = o.bz; return b && o.id !== MP.sel &&
            (o.cx < b[0] - 1 || o.cx > b[1] + 1 || o.cy < b[2] - 1 || o.cy > b[3] + 1); }).length""")
        assert bad == 0, f"区画の外にずれた丸が {bad} 個ある"
    else:
        assert "次の更新" in page.locator("#mp").inner_text()
    page.locator("#mp [data-x]").click()
    assert page.locator("#mp").is_hidden()
    assert not errors, f"地図でスクリプトのエラー: {errors[:3]}"


@pytest.mark.parametrize("width", [1400, 390], ids=["PC", "スマホ"])
@pytest.mark.parametrize("market", ["jp", "us"])
def test_map_labels_and_edges(page, base_url, market, width):
    """地図の丸：どれにも名前が出る。端の丸を選んでも、丸と右上の数字が図の外に切れない"""
    page.set_viewport_size({"width": width, "height": 900 if width > 500 else 844})
    _open(page, base_url, market)
    page.locator("#mpbtn").click()
    page.wait_for_selector("#mp svg.map text", timeout=30_000)
    if not page.evaluate("() => !!MP.data"):
        pytest.skip("地図のデータがまだ無い")
    # いちばん小さい丸（半径15、文字の入る幅は13.5）でも、すべての銘柄の名前が出る
    missing = page.evaluate("() => data.rows.map(r => r.name).filter(n => n && !mpTxt(n, 13.5)).slice(0, 5)")
    assert not missing, f"小さい丸で名前が出ない銘柄: {missing}"
    for kind in page.evaluate("() => [...document.querySelectorAll('#mp [data-v]')].map(b => b.dataset.v)"):
        page.locator(f'#mp [data-v="{kind}"]').click()
        blank = page.evaluate("() => [...document.querySelectorAll('#mp svg.map g.pt')].filter(g => !g.querySelector('text')).length")
        assert blank == 0, f"地図（{kind}）に名前の無い丸が {blank} 個ある"
        cut = page.evaluate("""() => { const el = document.querySelector('#mp svg.map'), W = el.clientWidth, H = el.clientHeight, bad = [];
            for (const id of MP.hits.map(o => o.id)) { MP.sel = id; mpDraw(); const o = MP.hits.find(z => z.id === id), b = o.r * .72 + 8.75;
              if (o.cx - o.r < 0 || o.cx + Math.max(o.r, b) > W || o.cy - Math.max(o.r, b) < 0 || o.cy + o.r > H) bad.push(o.n); }
            MP.sel = null; mpDraw(); return bad; }""")
        assert not cut, f"地図（{kind}）で選ぶと図の外に切れる丸: {cut[:5]}"


def test_footer_icon_and_private_data(page, base_url):
    _open(page, base_url, "jp")
    foot = page.locator("footer#foot").inner_text()
    assert "免責事項" in foot and "投資助言" in foot and "自身の責任" in foot, "最下部の免責事項が欠けている"
    icons = page.locator("link[rel*='icon']")
    assert icons.count() >= 1, "ページのアイコンが設定されていない"
    # 載せないと決めたデータ（日証金の貸借残）が画面に出ていない
    assert "日証金" not in page.locator("body").inner_text()


def test_mobile_width_renders(page, base_url):
    page.set_viewport_size({"width": 390, "height": 844})
    errors = _open(page, base_url, "jp")
    assert _total(page) >= 1000
    assert page.locator("#counts").is_visible()
    assert not errors
