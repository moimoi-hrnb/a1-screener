"""A1 判定ボードの画面テスト（E2E）。

docs/ をローカルで配信し、本物のブラウザ（Chromium）で開いて、人が見るのと同じ画面を確かめる。
サイトの中身は変えない。信用残（パスワード付き）の部分には触らない。

ローカルで動かす:
    pip install "playwright>=1.48" pytest
    python -m playwright install chromium
    python -m pytest tests/e2e -q
"""
import datetime as dt
import json
import re

import pytest
from conftest import DOCS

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


def _edit_us(page, change):
    """米国株のデータを、画面に渡す直前に書き換える（ファイルは変えない）"""
    def handle(route):
        res = route.fetch()
        data = res.json()
        change(data["marketInfo"])
        route.fulfill(response=res, json=data)
    page.route(re.compile(r"/data/us\.json"), handle)


def _fear(value, last, ok=1):
    def change(m):
        m["fear"], m["mktOK"] = value, ok
        m.pop("fearD", None)   # 日付が無い古いデータでも見分けられること
        m["fearLate"] = []     # 実物のデータは、早い更新のあと材料が未着のことがある（それで結果を変えない）
        m["series"]["fg"][-1] = last
    return change


def _old_day(value):
    """当日の行ごと無い：値も推移の最後も前の日の値で埋まり、日付だけが古い"""
    def change(m):
        m["fear"], m["fearD"], m["mktOK"] = value, "2020-01-06", 1
        m["series"]["fg"][-1] = value
    return change


def _no_series(m):
    m["fear"], m["mktOK"] = None, 1
    m["series"] = None


@pytest.mark.parametrize("change,text", [
    (_fear(None, None), "40以上かを確かめて"),       # まったく取れなかった
    (_fear(55.0, None), "40以上かを確かめて"),       # その日だけ無い（カードの値は前の日のもの）
    (_no_series, "40以上かを確かめて"),              # 推移のデータも無い
    (_fear(None, None, ok=0), "もともと見送り"),     # 地合い①が×の日
], ids=["全部なし", "その日だけなし", "推移もなし", "地合い×"])
def test_missing_fear_index_warns(page, base_url, change, text):
    """恐怖指数が取れなかった日は、米国株の画面に注意が出る。日本株に切り替えると消える"""
    _edit_us(page, change)
    errors = _open(page, base_url, "us")
    warn = page.locator("#fearwarn")
    assert warn.is_visible() and "取得できていません" in warn.inner_text() and text in warn.inner_text()
    card = page.locator("#status .card", has_text="恐怖指数（再現）").inner_text()
    assert "取得できず" in card and "買える" not in card
    page.get_by_role("button", name="日本株", exact=True).click()
    page.wait_for_function("() => !/S&P500/.test(document.querySelector('#status').innerText)", timeout=60_000)
    assert warn.is_hidden(), "日本株の画面に、米国株の注意が残っている"
    assert not errors


@pytest.mark.parametrize("value,held", [(45.0, False), (35.0, True)])
def test_fear_index_from_older_day_warns(page, base_url, value, held):
    """当日の値が無く前の日の値で判定した日は、「買える」と言い切らず、いつの値かを出す"""
    _edit_us(page, _old_day(value))
    errors = _open(page, base_url, "us")
    warn = page.locator("#fearwarn")
    assert warn.is_visible() and f"1/6 の値（{value}" in warn.inner_text()
    card = page.locator("#status .card", has_text="恐怖指数（再現）").inner_text()
    assert f"1/6 の値 {value}" in card and "買える" not in card
    assert ("前の日の値で見送り中" in card) == held
    # 検索で文字を打っても、同じ注意を書き直さない
    page.evaluate("""() => { window.nW = 0; new MutationObserver(m => { window.nW += m.length; })
        .observe(document.querySelector('#fearwarn'), {childList: true, subtree: true, characterData: true}); }""")
    page.locator("#q").press_sequentially("AAPL")
    page.wait_for_timeout(200)
    assert page.evaluate("() => window.nW") == 0
    assert not errors


@pytest.mark.parametrize("value,text", [(0.0, "0 見送り"), (39.4, "39 見送り"), (39.9, "40 見送り"), (40.0, "40 買える")])
def test_fear_index_present_has_no_warning(page, base_url, value, text):
    """値がある日は注意を出さない（0 を「値なし」と取り違えない）"""
    date = json.loads((DOCS / "data/us.json").read_text(encoding="utf-8"))["date"]
    _edit_us(page, lambda m: (_fear(value, value)(m), m.update(fearD=date)))
    errors = _open(page, base_url, "us")
    assert page.locator("#fearwarn").is_hidden()
    assert text in page.locator("#status .card", has_text="恐怖指数（再現）").inner_text()
    assert not errors


UD, HL = ["上げ・下げの出来高", "2026-01-06", 1], ["新高値・新安値の数", "2026-01-05", 2]
NV = ["上げ・下げの出来高", None, 250]


@pytest.mark.parametrize("fear,late,ok,shown,held", [
    (47.1, [UD], 1, False, True),    # 1日の遅れで40から遠い：カードだけ
    (46.9, [UD], 1, True, True), (33.1, [UD], 1, True, True),   # 40の前後7以内
    (32.9, [UD], 1, False, True),
    (70.0, [NV], 1, True, True),     # 値が1つも無い
    (70.0, [HL], 1, True, True),     # 2日以上古い
    (41.0, [UD], 0, True, True),     # 地合い①が×
    (41.0, [], 1, False, False),     # 遅れなし
])
def test_late_fear_inputs(page, base_url, fear, late, ok, shown, held):
    """材料が未着の日：カードに「確定前」。結果が変わりうるときだけ注意を出す"""
    date = json.loads((DOCS / "data/us.json").read_text(encoding="utf-8"))["date"]
    _edit_us(page, lambda m: (_fear(fear, fear, ok)(m), m.update(fearD=date, fearLate=late)))
    errors = _open(page, base_url, "us")
    warn = page.locator("#fearwarn")
    assert warn.is_visible() == shown
    if shown:
        t = warn.inner_text()
        assert late[0][0] + (f"は 1/{late[0][1][-1]} まで" if late[0][1] else "は値なし") in t
        assert ("もともと見送り" in t) == (not ok)
        assert ("40をまたぐ" in t) == bool(ok and late[0][2] == 1)
    card = page.locator("#status .card", has_text="恐怖指数（再現）").inner_text()
    assert ("確定前" in card) == held and ("見送り" if fear < 40 else "買える") in card.split("\n")[1]
    assert not errors


def test_star_sign_is_shown(page, base_url):
    """★ありの緑：★の付く合図（判定4以上）のメモに出る。★の無い合図には出ない"""
    seen = []

    def rows(route):
        res = route.fetch()
        data = res.json()
        # 実物の行を2つ借りて、★以外は同じ中身にする。その日の合図の有無で結果が変わらないように
        for r, star in zip(data["rows"][:2], (1, 0)):
            r.update(judge=5 if star else 4, star=star, fj=None, since=0, mcap=5000, secR3=0.9, mpA=1 if star else 5)
            seen.append(r["code"])
        route.fulfill(response=res, json=data)

    def rules(route):
        # サインは毎月選び直すので、★が採用された月の形に固定する
        res = route.fetch()
        data = res.json()
        for q in data["rules"]:
            q["sign"] = 1 if q["k"] == "star" else 0
        route.fulfill(response=res, json=data)

    page.route(re.compile(r"/data/jp\.json"), rows)
    page.route(re.compile(r"/data/sign_rules\.json"), rules)
    errors = _open(page, base_url, "jp")
    page.wait_for_function("() => !!(SGR && SGR.rules)", timeout=30_000)
    with_star, without = (page.locator("tr", has=page.get_by_text(c, exact=True)).locator("td.miss") for c in seen[:2])
    sign = with_star.locator("span[title^='良いサイン']", has_text="★あり")
    assert sign.count() == 1, "★の付く合図のメモに「★あり」が出ていない"
    green = page.evaluate("() => { const e = document.body.appendChild(document.createElement('i')); e.style.color = 'var(--good)'; return getComputedStyle(e).color; }")
    assert sign.evaluate("e => getComputedStyle(e).color") == green
    assert without.count() == 1 and "★あり" not in without.inner_text()
    assert not errors


def _color(page, var):
    return page.evaluate("""v => { const e = document.body.appendChild(document.createElement('i'));
        e.style.color = `var(${v})`; const c = getComputedStyle(e).color; e.remove(); return c; }""", var)


# (名前, 行の中身, 色が付くか)。since が None は値なし、"無し" は項目ごと無い
SIGN_ROWS = [
    ("合図の日の判定5", dict(judge=5, star=1, since=0), True),
    ("合図の日の判定4", dict(judge=4, star=0, since=0), True),
    ("合図の日・小型の見送り", dict(judge=4, star=0, since=0, mcap=500), True),   # 検証に入っている合図
    ("翌日も判定4", dict(judge=4, star=0, since=1), False),
    ("判定3", dict(judge=3, star=0, since=2), False),
    ("判定2", dict(judge=2, star=0, since=4), False),
    ("判定1", dict(judge=1, star=0, since=30), False),
    ("合図の日なのに判定1", dict(judge=1, star=0, since=0), False),
    ("since が null", dict(judge=4, star=0, since=None), False),
    ("since が無い", dict(judge=4, star=0, since="無し"), False),
    ("地合いの見送り", dict(judge=0, star=0, since=40, fj=4, fjR=2), False),
]


def test_sign_color_only_on_the_signal_day(page, base_url):
    """サインの色は、検証した場面（合図の日の判定4・5）だけ。ほかの行は同じ文字を色なしで出し、確かめていないと説明する"""
    codes = []

    def rows(route):
        res = route.fetch()
        data = res.json()
        for r, (_, change, _) in zip(data["rows"], SIGN_ROWS):
            r.update({"fj": None, "fjR": None, "mcap": 5000, "d25": 25.0, "vol": 3.0, "secR3": 0.5, "mpA": 5, "mdu": None, **change})
            if r["since"] == "無し":
                del r["since"]
            codes.append(r["code"])
        route.fulfill(response=res, json=data)

    def rules(route):
        res = route.fetch()
        data = res.json()
        stat = {"m": -1.0, "se": 0.3, "n": 3000}
        for q in data["rules"]:   # 良い（★）・悪い（25日線+20%超）・合図の日だけに出すもの（出来高2倍以上）を1つずつ
            q["sign"] = {"star": 1, "d25h": -1, "vol2": 1}.get(q["k"], 0)
            q["all"] = q["all"] or stat
        route.fulfill(response=res, json=data)

    page.route(re.compile(r"/data/jp\.json"), rows)
    page.route(re.compile(r"/data/sign_rules\.json"), rules)
    errors = _open(page, base_url, "jp")
    page.wait_for_function("() => !!(SGR && SGR.rules)", timeout=30_000)
    page.wait_for_selector("td.miss span:text-is('25日線+20%超')")
    red, green, plain = _color(page, "--neg"), _color(page, "--good"), _color(page, "--sub")
    assert len({red, green, plain}) == 3
    for code, (name, change, colored) in zip(codes, SIGN_ROWS):
        memo = page.locator("tr", has=page.get_by_text(code, exact=True)).locator("td.miss")
        assert memo.count() == 1, name
        far = memo.get_by_text("25日線+20%超", exact=True)
        assert far.count() == 1, f"{name}：文字が出ていない"
        tip, color = far.get_attribute("title"), far.evaluate("e => getComputedStyle(e).color")
        if colored:
            assert color == red and tip.startswith("悪いサイン") and "確かめていない" not in tip, name
        else:
            assert color == plain and "合図の日以外では確かめていない" in tip and "悪いサイン" not in tip, name
        # 「合図の日」の列は判定4・5が続くと「当日」と出るので、2日目からは色が無い理由を説明に出す
        assert ("最初に出てから1営業日" in tip) == (name == "翌日も判定4"), name
        # 合図の日の値で見るサインは、今までどおり合図の日より後には出さない
        assert memo.get_by_text("出来高2倍以上", exact=True).count() == (0 if change["since"] not in (0, None, "無し") else 1), name
        if change["star"]:
            assert memo.get_by_text("★あり", exact=True).evaluate("e => getComputedStyle(e).color") == green
    assert not errors


def test_sector_and_deviation_color_only_on_the_signal_day(page, base_url):
    """強い業種・弱い業種・乖離+2σ の色も、検証した場面（合図の日の判定4・5）だけ。ほかの行も文字は消さず、色なしで出す"""
    # 強い業種の行と弱い業種の行を、SIGN_ROWS の場面ごとに1つずつ
    cases = [(f"{name}・{text}", change, colored, text, sec, mdu, when) for name, change, colored in SIGN_ROWS
             for text, sec, mdu, when in (("強い業種", 0.9, 0, "今日"), ("弱い業種", 0.1, 2, "2日前"))]
    codes = []

    def rows(route):
        res = route.fetch()
        data = res.json()
        codes.clear()
        for r, (_, change, _, _, sec, mdu, _) in zip(data["rows"], cases):
            r.update({"fj": None, "fjR": None, "mcap": 5000, "mpA": 5, "secR3": sec, "mdu": mdu, **change})
            if r["since"] == "無し":
                del r["since"]
            codes.append(r["code"])
        route.fulfill(response=res, json=data)

    page.route(re.compile(r"/data/jp\.json"), rows)
    errors = _open(page, base_url, "jp")
    page.wait_for_selector("td.miss span:text-is('弱い業種')")
    red, green, plain = _color(page, "--neg"), _color(page, "--good"), _color(page, "--sub")
    assert len({red, green, plain}) == 3 and len(codes) == len(cases)
    wrong = []   # 全部の行を見てから、まとめて落とす
    for code, (name, change, colored, text, _, _, when) in zip(codes, cases):
        memo = page.locator("tr", has=page.get_by_text(code, exact=True)).locator("td.miss")
        assert memo.count() == 1, name
        for label, want in ((text, green if text == "強い業種" else red), (f"乖離+2σ {when}", red)):
            el = memo.get_by_text(label, exact=True)
            assert el.count() == 1, f"{name}：「{label}」の文字が出ていない"
            tip = el.get_attribute("title")
            color, weight = el.evaluate("e => [getComputedStyle(e).color, getComputedStyle(e).fontWeight]")
            if colored:
                ok = color == want and "検証" in tip and "確かめていない" not in tip
            else:
                ok = (color == plain and weight == "400" and "合図の日以外では確かめていないので、色は付けない" in tip
                      and "research/" not in tip and "undefined" not in tip)
            # 判定4・5が続く行は「合図の日」の列に「当日」と出るので、何日たったかも説明に出す
            if not ok or ("最初に出てから1営業日" in tip) != name.startswith("翌日も判定4"):
                wrong.append(f"{name}：{label} {color} {tip[:40]}")
    assert not wrong, f"{len(wrong)}件：" + " / ".join(wrong)
    # 判定の赤い点線は合図の日以外にも出るので、乖離率を確かめた範囲を説明に出す
    tips = page.locator(".badge.jw").evaluate_all("es => es.map(e => e.title)")
    assert tips and all("乖離率を確かめたのは合図の日だけ" in t for t in tips)
    assert not errors


def test_removed_candidates_in_old_rules_are_ignored(page, base_url):
    """候補から外した売買代金の2つが古い sign_rules.json に残っていても、画面は壊れず、メモにも出ない"""
    def rules(route):
        res = route.fetch()
        data = res.json()
        have = {q["k"] for q in data["rules"]}
        base = next(q for q in data["rules"] if q["all"])
        data["rules"] += [dict(base, k=k, name=n) for k, n in (("tv10", "売買代金 10億円以上"), ("tv1", "売買代金 1億円未満")) if k not in have]
        for q in data["rules"]:
            if q["k"] in ("tv10", "tv1"):
                q.update(sign=1, all=base["all"], per=base["per"])
        route.fulfill(response=res, json=data)

    page.route(re.compile(r"/data/sign_rules\.json"), rules)
    errors = _open(page, base_url, "jp")
    page.wait_for_function("() => !!(SGR && SGR.rules && SGR.rules.some(q => q.k === 'tv10' && q.sign))", timeout=30_000)
    memos = page.locator("td.miss").all_inner_texts()
    assert memos and not [t for t in memos if "売買代金10億" in t or "売買代金 10億" in t or "売買代金1億" in t or "売買代金 1億" in t]
    assert not errors


@pytest.mark.parametrize("market", ["jp", "us"])
def test_map_notes_say_what_was_checked(page, base_url, market):
    """地図の「図の読み方」：テーマは未検証、差が無かったという結論は日本株だけ、米国株の検証は根拠に使えない"""
    errors = _open(page, base_url, market)
    page.locator("#mpbtn").click()
    page.wait_for_selector("#mp svg.map text", timeout=30_000)
    kinds = page.evaluate("() => [...document.querySelectorAll('#mp [data-v]')].map(b => b.dataset.v)")
    assert {"テーマ", "業種", "K"} <= set(kinds)
    for kind in kinds:
        page.locator(f'#mp [data-v="{kind}"]').click()
        note = page.locator("#mp .nt").inner_text()
        assert ("検証したのは業種だけ。テーマは確かめていない" in note) == (kind in ("テーマ", "新テーマ")), kind
        assert "日米とも" not in note
        assert ("日本株では区画による一貫した差は無かった" in note) == (kind != "K"), kind
        assert ("今の売買代金の上位60銘柄で作ったため、検証の根拠に使えない" in note) == (kind != "K"), kind
    assert not errors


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


# ───── チャートの出来高の段（v158：TradingView の B24 と同じ）─────
def _chart(n, start=260101):
    c = [100 + (i % 7) for i in range(n)]
    return {"t": [start] * n, "o": c, "h": [x + 1 for x in c], "l": [x - 1 for x in c], "c": c, "v": [1000 + i for i in range(n)],
            "b": [None] * n}


def _open_chart(page, base_url, vb):
    """先頭の銘柄のチャートだけを作り物に差し替えて開く"""
    def route(r):
        d = _chart(250)
        if vb:
            d["vb"] = vb
        j = r.fetch().json()
        for k in j["charts"]:
            j["charts"][k] = d
        r.fulfill(json=j)
    page.route("**/data/jp_charts.json*", route)
    page.goto(base_url + "#jp")
    page.wait_for_selector("#body a[data-code]")
    a = page.locator("#body a[data-code]").first
    a.scroll_into_view_if_needed()
    a.hover()
    page.wait_for_selector("#chartpop .cwrap svg")
    page.wait_for_timeout(300)


def test_chart_volume_is_b24(page, base_url):
    one = {"k": "n" * 248 + "yp", "a": " " * 50 + "K" * 200, "m": [[249, "E"]], "r": 3.2, "n": [9, 2]}
    _open_chart(page, base_url, {"v": {**one, "h": [[60, 90, 2], [100, 120, 1]]}, "t": {**one, "r": 4.1, "h": [[100, 120, 1], [200, 205, 2], [240, 249, 3]]}, "w": [[200, 3], [249, 4]], "s": 4, "x": [34, 12.0]})
    pop = page.locator("#chartpop")
    assert pop.locator("rect.vb").count() == 250
    assert pop.locator("rect.vb").nth(249).get_attribute("fill") == "var(--vp)"
    assert pop.locator("rect.vb").nth(248).get_attribute("fill") == "var(--vy)"
    bg = lambda: [(e.get_attribute("data-k"), e.get_attribute("fill")) for e in pop.locator("rect.vbg").all()]  # noqa: E731
    assert bg() == [("1", "var(--good)"), ("2", "var(--neg)"), ("3", "var(--hot)")]   # 買い優勢・売り優勢・買われすぎ
    assert sorted(m.get_attribute("data-k") for m in pop.locator(".vmk").all()) == ["3", "4"]
    assert pop.locator("rect.vtk").count() == 2
    line = "() => [...document.querySelector('#chartpop .vtx').childNodes].filter(n => n.nodeName !== 'title').map(n => n.textContent).join('')"
    txt = page.evaluate(line)
    assert txt.startswith("売買代金 ") and "平均の4.1倍" in txt and "▼▼ 飛びつき注意" in txt, txt
    page.mouse.move(5, 5)
    page.evaluate("document.getElementById('volbtn').click()")
    assert "出来高" in page.locator("#volbtn").text_content()
    page.locator("#body a[data-code]").first.hover()
    page.wait_for_selector("#chartpop .vtx")
    txt = page.evaluate(line)
    assert txt.startswith("出来高 平均の3.2倍") and "▼▼ 飛びつき注意" in txt, txt
    assert bg() == [("2", "var(--neg)"), ("1", "var(--good)")]                         # 背景は、見ている棒のもの


@pytest.mark.parametrize("vb,word,color,tip", [
    (dict(h=[[240, 249, 1]], s=0, x=[3, 12.0]), "買い優勢", "var(--good)", "ほとんど変わらない"),
    (dict(h=[[240, 249, 2]], s=0, x=[-9, 12.0]), "売り優勢", "var(--neg)", "ほとんど変わらない"),
    (dict(h=[[240, 249, 3]], s=8, x=[34, 12.0]), "買われすぎ", "var(--hot)", "−4.8%"),
    (dict(h=[[240, 249, 3]], s=8, x=[34, 1.2]), "買われすぎ（参考）", "var(--hot)", "3億円未満"),
    (dict(h=[[240, 249, 3]], s=8, x=[34, 400.0]), "買われすぎ（参考）", "var(--hot)", "200億円以上"),
    (dict(h=[[240, 249, 3]], s=5, x=[34, 12.0]), "急増後", "var(--warn)", "−4.8%"),
    (dict(h=[[200, 240, 1]], s=0, x=[20, 12.0]), "平常", "var(--sub)", "買われすぎに近い"),
    (dict(h=[], s=1, x=None), "平常", "var(--sub)", "合図ではない"),          # 更新の前のデータ（細り）
])
def test_volume_word_matches_the_background(page, base_url, vb, word, color, tip):
    """出来高の見出しの言葉は、TradingView の B24 の札と同じ順（注意の形 → 買われすぎ → 買い優勢・売り優勢 → 平常）"""
    one = {"k": "n" * 250, "a": " " * 250, "m": [], "r": 1.2, "h": vb["h"], "n": [8, 2]}
    d = {"v": one, "t": one, "w": [], "s": vb["s"]}
    _open_chart(page, base_url, {**d, "x": vb["x"]} if vb["x"] else d)
    t = page.locator("#chartpop .vtx").first
    assert t.locator("tspan").evaluate("e => e.textContent") == word and t.locator("tspan").get_attribute("fill") == color
    assert tip in t.locator("title").evaluate("e => e.textContent")


def test_small_cap_signals_are_gray(page, base_url):
    """小型・★なしで見送った合図は灰色の ▲。同じ日に合図があれば合図だけ。週足・月足も同じ（v169）"""
    _pinned(page, base_url)
    r = page.evaluate("""() => { const t = XD.t, days = [t[120], t[180], t[240]]; XD.sg = [days[0]]; XD.sf = []; XD.sx = [days[0], days[1], days[2]];
      const s = chartSVG({judge: 0, close: 100}, XD, {levels: 1, dates: 'd', W: 580, H1: 300, H2: 60, gap: 18, fs: 10, sg: XD.sg, sf: XD.sf, sx: XD.sx});
      const e = document.createElement('div'); e.innerHTML = s; const tri = [...e.querySelectorAll('text')].filter(x => x.textContent.startsWith('▲'));
      const m = XD.m ? chartSVG({judge: 0, close: 100}, XD.m, {dates: 'm', W: 300, H1: 180, H2: 28, fs: 9, sg: [], sf: [], sx: XD.sx}) : null;
      return {gray: tri.filter(x => x.classList.contains('sgx')).map(x => [x.getAttribute('fill'), x.querySelector('title').textContent]), sig: tri.filter(x => !x.classList.contains('sgx')).length,
              month: m == null ? null : (m.match(/class="sgx"/g) || []).length}; }""")
    assert r["sig"] == 1
    assert len(r["gray"]) == 2 and all(f == "var(--sub)" and "★なし" in t for f, t in r["gray"]), r
    assert r["month"] in (2, 3), r


def test_chart_volume_before_the_first_update(page, base_url):
    """データに出来高の段がまだ無いとき（公開した直後）は、これまでの棒で出す"""
    _open_chart(page, base_url, None)
    assert page.locator("#chartpop rect.vb").count() == 0
    assert page.locator("#chartpop .cwrap svg").count() >= 1 and page.locator("#chartpop .vlg").count() == 0


def _open_margin(page, base_url, s, b, last=100, s4=None, vol=1_000_000):
    """先頭の銘柄を、売残 s・買残 b（1日の出来高は vol 株）の作り物にして開く。戻り値は（買うとき、持っているとき、チャートの段）"""
    days = [260101 + i for i in range(250)]

    def charts(r):
        d = _chart(250)
        d["t"], d["v"], d["c"] = days, [vol] * 250, [1000 + i * (1 if last > 100 else -1) for i in range(250)]
        d["mg"] = [[days[200], s if s4 is None else s4, b], [days[225], s if s4 is None else s4, b], [days[249], s, b]]
        j = r.fetch().json()
        for k in j["charts"]:
            j["charts"][k] = d
        r.fulfill(json=j)
    page.route("**/data/jp_charts.json*", charts)
    page.goto(base_url + "#jp")
    page.wait_for_selector("#body a[data-code]")
    page.wait_for_function("() => MGV && MGV.v && MGR && MGR.rules")
    a = page.locator("#body a[data-code]").first
    a.scroll_into_view_if_needed()
    a.hover()
    page.wait_for_selector("#chartpop .mgv")
    row = page.locator("#chartpop .mgv")
    hold = row.locator("[data-hold]")
    return row.locator("[data-buy]").get_attribute("data-buy"), hold.get_attribute("data-hold") if hold.count() else None, page.locator("#chartpop .mgph")


MARGIN = [   # 売残・買残・最後の値段・4週前の売残・出来高、合格が「避ける」だけのとき、ぜんぶ合格のとき
    (50_000, 500_000, 110, None, 1_000_000, ("nm", None), ("nm", "")),       # 売残も買残も軽い（v172 までの追い風。いまは「ふつう」）
    (100_000, 500_000, 110, None, 1_000_000, ("nm", None), ("ok", "")),      # 追い風の下の端（売残0.1日分・買残0.5日分）
    (190_000, 4_900_000, 110, None, 1_000_000, ("nm", None), ("ok", "")),    # 追い風の上の端の内側
    (200_000, 500_000, 110, None, 1_000_000, ("nm", None), ("nm", "")),      # 売残0.2日分は外
    (150_000, 490_000, 110, None, 1_000_000, ("nm", None), ("nm", "")),      # 買残0.5日分に届かない
    (150_000, 5_000_000, 110, None, 1_000_000, ("ng", None), ("ng", "ng")),  # 買残5日分は避けるが優先
    (1_000_000, 500_000, 110, None, 1_000_000, ("ng", None), ("ng", "ng")),  # 売残がちょうど1日分
    (0, 5_000_000, 110, None, 1_000_000, ("ng", None), ("ng", "ng")),        # 買残5日分・50日線の上
    (0, 5_000_000, 90, None, 1_000_000, ("ng", None), ("ng", "st")),         # 買残5日分・50日線の下
    (400_000, 500_000, 110, 200_000, 1_000_000, ("nm", None), ("su", "")),   # 売残の急増
    (400_000, 500_000, 110, None, 1_000_000, ("nm", None), ("nm", "")),
    (0, 500_000, 110, None, 1_000_000, ("nm", None), ("nm", "")),            # 売残0
    (50_000, 60_000, 110, None, 50_000, ("lo", None), ("lo", None)),         # 売買代金1億円未満は検証の対象外
]


def _margin_pass(page, on):
    """検証の合格・不合格を決めて返す（毎月の見直しで変わるので、テストでは固定する）"""
    def verdict(r):
        j = r.fetch().json()
        j["v"]["ng"]["pass"], j["v"]["ok"]["pass"] = True, on
        for k in ("stuck", "ng"):
            j["h"][k]["pass"] = on
        r.fulfill(json=j)

    def rules(r):
        j = r.fetch().json()
        for q in j["rules"]:
            if q["k"] == "su":
                q["sign"] = -1 if on else 0
        r.fulfill(json=j)
    page.route("**/data/margin_verdict.json*", verdict)
    page.route("**/data/margin_rules.json*", rules)


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("s,b,last,s4,vol,only,full", MARGIN)
def test_margin_verdict(page, base_url, s, b, last, s4, vol, only, full, on):
    _margin_pass(page, on)
    buy, hold, box = _open_margin(page, base_url, s, b, last, s4, vol)
    assert (buy, hold) == (full if on else only)
    fills = {box.locator("rect.mgbg").nth(i).get_attribute("fill") for i in range(box.locator("rect.mgbg").count())}
    assert fills == {"ok": {"var(--good)"}, "ng": {"var(--neg)"}, "su": {"var(--warn)"}}.get(buy, set())
    assert box.locator("path.mgst").count() == (1 if hold == "st" else 0)
    assert "合言葉" not in box.inner_text()


@pytest.mark.parametrize("on", [False, True])
def test_credit_words_are_the_same_everywhere(page, base_url, on):
    """チャートの判定・絞り込み・判定のメモ・列・おすすめが、同じ判定と同じ言葉。使わない判定は設定にも出ない"""
    _margin_pass(page, on)
    _board(page, base_url)
    page.locator('.chip[data-j="all"]').click()
    page.locator("#fbtn").click()
    opts = page.evaluate("() => [...mvf.options].map(o => o.value)")
    assert opts == ["", "xng", "nm", *(["ok", "su"] if on else []), "ng"]
    n = {}
    for v in opts:
        page.locator("#mvf").select_option(v)
        n[v] = len(_codes(page))
        if v and v != "xng":
            assert page.evaluate("v => [...ROWS.values()].every(r => mgV(mgX(r)).k === v)", v)
    assert n["xng"] + n["ng"] == n[""] and n["ng"] > 5 and n["nm"] > 5
    page.locator("#mvf").select_option("ng")
    assert page.evaluate("() => { const C = Object.fromEntries(cols().map(c => [c.k, c])); return [...ROWS.values()].every(r => C.missCode.f(r).includes('信用 避ける')); }")
    page.locator("#allc").click()
    assert page.evaluate("() => { const c = cols().find(c => c.k === 'mgv'); return [...ROWS.values()].every(r => c.f(r).includes('>避ける<')); }")
    page.locator("#mvf").select_option("xng")
    assert page.evaluate("() => { const C = Object.fromEntries(cols().map(c => [c.k, c])); return ![...ROWS.values()].some(r => C.missCode.f(r).includes('信用 避ける')); }")
    assert not page.evaluate("() => /需給|売重|売残重/.test(document.getElementById('body').innerHTML)")


def test_old_margin_choice_moves_to_the_new_one(page, base_url):
    page.add_init_script("""localStorage.setItem('a1my', JSON.stringify({jp: [{n: '前の', b: 'pos', v: {mgf: 'nsh'}, p: ['', '', ''], k: 'judge', d: -1}], us: []}))""")
    _board(page, base_url)
    page.locator('.chip[data-j="my0"]').click()
    assert page.evaluate("() => [mvf.value, mgf.value]") == ["xng", ""]
    page.locator('.tab[data-m="us"]').click()
    page.wait_for_function("() => data && mkt === 'us' && document.querySelector('#body a[data-code]')")
    assert page.evaluate("() => mvf.value") == ""


def test_margin_history_is_adjusted_for_splits(page, base_url):
    """過去の信用残は当時の株数。分割の前の分だけ、今の株数に直す（1:2 と 1:3 が重なる）"""
    _board(page, base_url)
    got = page.evaluate("""() => spAdj([['210331', 10, 100], ['210401', 10, 100], ['230928', 10, null], ['231002', 10, 100]], [['2021-04-01', 2], ['2023-09-28', 3]])""")
    assert got == [["210331", 60, 600], ["210401", 30, 300], ["230928", 10, None], ["231002", 10, 100]]


def test_margin_height_stays_the_same(page, base_url):
    """銘柄を送っても、過去10年分に差し替わっても、信用残の段の高さは同じ"""
    page.goto(base_url + "#jp")
    page.wait_for_selector("#body a[data-code]")
    page.wait_for_function("() => MGV && MGV.v && MGR && MGR.rules")
    hs = page.evaluate("""async () => {
      const cs = await loadCharts('jp'), L = data.rows.filter(r => r.mg && cs[r.code] && (cs[r.code].mg || []).length > 1).slice(0, 12), o = new Set();
      const show = c => showPop({dataset: {code: c}, href: '#', closest: () => null}, {clientX: 300, clientY: 100});
      const h = () => o.add(document.querySelector('#chartpop .mgph').getBoundingClientRect().height);
      for (const r of L) { await show(r.code); h(); }
      JQ.key = 1;
      for (const [i, r] of L.slice(0, 4).entries()) { const t = cs[r.code].t;
        JQ.cache[r.code] = new Promise(ok => setTimeout(() => ok(t.filter((_, j) => j % 5 === 0).map(x => [x, r.mg.s, r.mg.b])), i % 2 ? 700 : 0));
        const p = show(r.code); await new Promise(ok => setTimeout(ok, 550)); h(); await p; h(); }
      return [...o]; }""")
    assert len(hs) == 1 and hs[0] > 100, hs


@pytest.mark.parametrize("width,touch", [(1440, False), (920, False), (390, True), (360, True)])
def test_chart_legends_are_one_line(page, base_url, width, touch):
    """出来高と信用残の凡例は1行で、はみ出さない。「？」で説明が開き、もう一度押すと閉じる"""
    ctx = page.context.browser.new_context(viewport={"width": width, "height": 844}, has_touch=touch, is_mobile=touch)
    page = ctx.new_page()
    page.goto(base_url + "#jp")
    page.wait_for_selector("#body a[data-code]")
    page.wait_for_function("() => MGV && MGV.v && MGR && MGR.rules")
    page.evaluate("""async () => { const cs = await loadCharts('jp'), r = data.rows.find(r => r.mg && cs[r.code] && cs[r.code].vb && cs[r.code].vb.s != null && (cs[r.code].mg || []).length > 1);
      for (const k of 'vt') { const q = cs[r.code].vb[k]; q.h = q.h || [[200, 249, 1]]; q.n = q.n || [7, 1]; }   // 背景の凡例も出した形で測る
      await showPop({dataset: {code: r.code}, href: '#', closest: () => null}, {clientX: 300, clientY: 100}); }""")
    got = page.evaluate("() => [...document.querySelectorAll('#chartpop .lg1')].map(e => [e.offsetHeight < 22, e.scrollWidth <= e.clientWidth])")
    assert got == [[True, True], [True, True]]
    # 日足の凡例も1行で、値段の段と出来高の段のあいだにある。信用残の題の行（申込日・日数・出典）は出さない
    day = page.evaluate("""() => { const e = document.querySelector('#chartpop .dayw .cld'), b = e.getBoundingClientRect(), r = [...document.querySelectorAll('#chartpop .dayw svg > rect')].slice(0, 2).map(x => x.getBoundingClientRect());
      return [e.scrollWidth <= e.clientWidth, b.top >= r[0].bottom - 2, b.bottom <= r[1].top + 2]; }""")
    assert day == [True, True, True]
    assert "申込分" not in page.locator("#chartpop").inner_text()
    # 信用の判定は1行。どの組み合わせでも、判定も理由も切れない
    cut = page.evaluate("""async () => { const cs = await loadCharts('jp'), bad = [], seen = new Set();
      for (const r of data.rows) { const d = cs[r.code]; if (!d || !d.mg || !r.mg) continue; const v = mgV(mgX(r)); const k = v && v.k + v.hk + v.hs; if (!v || seen.has(k)) continue; seen.add(k);
        await showPop({dataset: {code: r.code}, href: '#', closest: () => null}, {clientX: 300, clientY: 100});
        const e = pop.querySelector('.mgv'), w = e.querySelector('.mgw'); if (e.offsetHeight > 20 || e.scrollWidth > e.clientWidth || w.scrollWidth > w.clientWidth) bad.push(e.innerText); }
      return [seen.size >= 3, bad]; }""")
    assert cut == [True, []]
    if touch:
        page.locator("#chartpop .mgl .lgq").tap()
        assert page.locator("#chartpop .lgf:visible").count() == 2 and page.locator("#chartpop .lg1:visible").count() == 0
        page.locator("#chartpop .lgf .lgq").last.tap()
        assert page.locator("#chartpop .lgf:visible").count() == 0
    assert page.locator("#foot details .lgr").count() == 2
    ctx.close()


def _codes(page):
    return page.evaluate("() => [...document.querySelectorAll('#body a[data-code]')].map(a => a.dataset.code)")


def _board(page, base_url, market="jp"):
    page.goto(base_url + "#" + market)
    page.wait_for_selector("#body a[data-code]")
    if market == "jp":
        page.wait_for_function("() => MGV && MGV.v && MGR && MGR.rules")


def test_favorites_are_kept_and_listed(page, base_url):
    _board(page, base_url)
    code = _codes(page)[1]
    page.locator(f'#body .fv[data-f="{code}"]').click()
    assert page.locator("#favchip").inner_text().strip() == "お気に入り 1"
    # 見送りの銘柄も登録できて、絞り込み条件に関係なく出る
    skip = page.evaluate("() => FAVR.find(r => r.judge === 0 && !r.fj).code")
    page.evaluate("c => favToggle(c)", skip)
    page.reload()
    page.wait_for_selector("#body a[data-code]")
    page.locator("#favchip").click()
    assert set(_codes(page)) == {code, skip}
    # 外してもその場では行が残り、もう一度押すと戻る。画面を切り替えると消える
    page.locator(f'#body .fv[data-f="{skip}"]').click()
    assert page.locator("#favchip").inner_text().strip() == "お気に入り 1" and len(_codes(page)) == 2
    page.locator('.chip[data-j="all"]').click()
    page.locator("#favchip").click()
    assert _codes(page) == [code]


def test_favorites_show_what_changed(page, base_url):
    """データの日付が進んだときに、前に見た日からの変化を出す。同じ日に開き直しても消えない"""
    now = {"date": None, "judge": {}}

    def route(r):
        res = r.fetch()
        data = res.json()
        data["date"] = now["date"] or data["date"]
        for x in data["rows"]:
            if x["code"] in now["judge"]:
                x["judge"], x["star"], x["mcap"] = now["judge"][x["code"]], 0, 99999
        r.fulfill(response=res, json=data)
    page.route(re.compile(r"/data/jp\.json"), route)
    now.update(date="2030-01-07", judge={"7203": 2, "6758": 1})
    _board(page, base_url)
    page.evaluate("() => { favToggle('7203'); favToggle('6758'); }")
    page.reload()
    page.wait_for_selector("#body a[data-code]")
    assert "変化" not in page.locator("#favchip").inner_text().strip()
    now.update(date="2030-01-08", judge={"7203": 4, "6758": 1})
    for _ in range(2):
        _board(page, base_url)
        page.reload()
        page.wait_for_selector("#body a[data-code]")
        assert page.locator("#favchip").inner_text().strip() == "お気に入り 2（変化 1）"
    page.locator("#favchip").click()
    assert page.locator(".fch").all_inner_texts() == ["判定 2→4（1/7から）"]
    assert _codes(page)[0] == "7203"
    # 次の日に変わっていなければ消える
    now.update(date="2030-01-09")
    page.reload()
    page.wait_for_selector("#body a[data-code]")
    assert page.locator("#favchip").inner_text().strip() == "お気に入り 2"


@pytest.mark.parametrize("on,want", [(True, ["信用 追い風→避ける", None, "信用 手放しを検討", "信用 避ける→ふつう", "信用 ふつう→追い風"]),
                                     (False, ["信用 ふつう→避ける", None, None, "信用 避ける→ふつう", None])])
def test_favorites_credit_change(page, base_url, on, want):
    """使わなくなった判定（追い風・手放し）で覚えていた分は「ふつう」とみなし、偽の知らせを出さない"""
    _margin_pass(page, on)
    _board(page, base_url)
    got = page.evaluate("""() => { FAV.jp['7203'] = {y: '', s: {topix: {p: {d: '2000-01-01', j: 1, f: 0, m: ''}, c: {d: data.date, j: 1, f: 0, m: ''}}}}; const t = FAV.jp['7203'].s.topix;
      return [['ok|', 'ng|ng'], ['nm|', 'wk|'], ['ng|ng', 'ng|st'], ['ng|st', 'nm|'], ['nm|', 'ok|']].map(([a, b]) => { t.p.m = a; t.c.m = b; const q = favDiff('7203'); return q && q.t; }); }""")
    assert got == want


def test_favorites_import_and_copy(page, base_url):
    _board(page, base_url)
    page.locator("#favchip").click()
    page.locator("#favio").click()
    page.locator("#favtx").fill("###半導体,TSE:7203,8035.T\nＡＡＰＬ BRK-B 7203 9999 <b>x</b>")
    page.locator("#favadd").click()
    page.wait_for_function("() => document.querySelector('#favbar .fbm').textContent.includes('登録しました')")
    msg = page.locator("#favbar .fbm").inner_text()
    assert "日本株 2・米国株 2" in msg and "9999" in msg and "<B>X</B>" in msg
    assert set(page.evaluate("() => favText().split(',')")) == {"TSE:7203", "TSE:8035", "NASDAQ:AAPL", "NYSE:BRK.B"}
    assert set(_codes(page)) == {"7203", "8035"}
    page.locator('.tab[data-m="us"]').click()
    page.wait_for_function("() => data && data.market === 'us' && document.querySelector('#body a[data-code]')")
    assert set(_codes(page)) == {"AAPL", "BRK.B"}


@pytest.mark.parametrize("raw", ["{", "[]", '{"jp":5}', '{"jp":{"<img>":{},"7203":null,"8035":{"s":{"topix":1}}}}'])
def test_favorites_survive_broken_storage(page, base_url, raw):
    err = []
    page.on("pageerror", lambda e: err.append(str(e)))
    page.goto(base_url + "#jp")
    page.evaluate("t => localStorage.setItem('a1fav', t)", raw)
    page.reload()
    page.wait_for_selector("#body a[data-code]")
    page.locator("#favchip").click()
    assert not err and set(_codes(page)) <= {"7203", "8035"}


def test_margin_verdict_is_the_same_in_table_and_chart(page, base_url):
    """表（お気に入りの変化のもと）とチャートで、信用の判定が食い違わない。平均の出来高（v20）が入ったデータで確かめる"""
    def rows(r):
        res = r.fetch()
        data = res.json()
        cs = r.request.frame.page.context.request.get(base_url + "data/jp_charts.json").json()["charts"]
        for x in data["rows"]:
            d = cs.get(x["code"])
            if d:
                x["v20"] = round(sum(d["v"][-20:]) / 20)
        r.fulfill(response=res, json=data)
    page.route(re.compile(r"/data/jp\.json"), rows)
    _board(page, base_url)
    n, bad = page.evaluate("""async () => { const cs = await loadCharts('jp'), bad = []; let n = 0;
      for (const r of data.rows) { const d = cs[r.code]; if (!d || !d.mg || !r.mg || !r.v20) continue; const v = mgV(mgX(r)), h = mgUSVG(d, 600, 10, null), g = k => (h.match(new RegExp('data-' + k + '="(\\\\w*)"')) || [])[1];
        if (!v || !h) continue; n++; if (g('buy') !== v.k || (mgHo() ? g('hold') : v.hk) !== v.hk) bad.push([r.code, v.k + '/' + v.hk, g('buy') + '/' + g('hold')]); }
      return [n, bad]; }""")
    assert n > 50 and not bad, bad


def test_volume_marks_do_not_overlap(page, base_url):
    """印が続いても重ならない。印のある日は細い線で全部残り、いちばん新しい足の印は必ず出る"""
    one = {"k": "n" * 250, "a": " " * 50 + "K" * 200, "m": [[200, "Y"], [231, "E"]], "r": 3.2}
    days = [[100, 3], [101, 4], [102, 3], [104, 3], [200, 1], [230, 4], [231, 4], [247, 4], [249, 3]]
    _open_chart(page, base_url, {"v": one, "t": one, "w": days, "h": [], "s": 3})
    got = page.evaluate("""() => { const b = [...document.querySelectorAll('#chartpop .dayw .vmk')].map(e => [e.dataset.k, e.querySelector('title').textContent, e.getBoundingClientRect()]).sort((x, y) => x[2].left - y[2].left);
      return [b.map(x => x[0]), b.every((x, i) => !i || b[i - 1][2].right <= x[2].left + .5)]; }""")
    assert got == [["4", "1", "4", "3"], True]
    assert page.locator("#chartpop .dayw rect.vtk").count() == 8


@pytest.mark.parametrize("width", [360, 390])
def test_phone_header_and_chart_title_are_one_line(page, base_url, width):
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(base_url + "#jp")
    page.wait_for_selector("#body a[data-code]")
    tabs = page.evaluate("() => [...document.querySelectorAll('.tab,.themeb')].map(e => { const r = e.getBoundingClientRect(); return [r.height, r.right]; })")
    assert all(h < 40 and right <= width - 8 for h, right in tabs), tabs
    assert page.evaluate("() => document.documentElement.scrollWidth") <= width


def test_table_fits_a_laptop_screen(page, base_url):
    """1440px の画面で、合図の日や ADR が右の固定の列に隠れない"""
    page.set_viewport_size({"width": 1440, "height": 900})
    page.route("**/*_live.json*", lambda r: r.abort())   # 場中は「今」の列が増えるので、出ていないときで確かめる
    page.route("**/us_ext.json*", lambda r: r.abort())   # 「時間外」の列も同じ
    for market in ("jp", "us"):
        page.goto(base_url + "#" + market)
        page.reload()
        page.wait_for_selector("#body a[data-code]")
        page.wait_for_timeout(500)
        assert page.evaluate("() => { const t = document.querySelector('.tablewrap'); return t.scrollWidth - t.clientWidth; }") <= 2


@pytest.mark.parametrize("market", ["jp", "us"])
def test_chart_shows_the_same_verdict_and_numbers_as_the_table(page, base_url, market):
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(base_url + "#" + market)
    page.wait_for_selector("#body a[data-code]")
    if market == "jp":
        page.wait_for_function("() => MGV && MGV.v && MGR && MGR.rules")
    got = page.evaluate("""async m => { const cs = await loadCharts(m), C = {}, txt = h => { const e = document.createElement('div'); e.innerHTML = h; return e.innerText; }, bad = [], top = new Set(); let n = 0;
      cols().forEach(c => C[c.k] = c);
      for (const r of FAVR.filter(r => cs[r.code]).slice(0, 40)) { n++;
        await showPop({dataset: {code: r.code}, href: '#', closest: () => null}, {clientX: 300, clientY: 100});
        const q = s => pop.querySelector(s), j = q('.stj'), last = q('.stm').lastElementChild;
        if (q('.stj .badge').textContent !== txt(C.judge.f(r)) || q('.stm').textContent !== txt(C.missCode.f(r))) bad.push([r.code, 'verdict']);
        const v = [...pop.querySelectorAll('.stv')].map(e => e.textContent); if (v[0] !== txt(C.wStage.f(r)) || v[5] !== txt(C.rs.f(r))) bad.push([r.code, 'numbers']);
        if (last && last.getBoundingClientRect().right > j.getBoundingClientRect().right + 1) bad.push([r.code, 'memo cut']);
        if (q('.stg').scrollWidth > q('.stg').clientWidth + 1) bad.push([r.code, 'numbers cut']);
        top.add(Math.round(q('.cwrap').getBoundingClientRect().top - pop.getBoundingClientRect().top)); }
      return [n > 5, bad, top.size]; }""", market)
    assert got == [True, [], 1]


@pytest.mark.parametrize("w,h", [(360, 740), (390, 844), (844, 390)])
def test_chart_status_on_phone(page, base_url, w, h):
    ctx = page.context.browser.new_context(viewport={"width": w, "height": h}, has_touch=True, is_mobile=True)
    pg = ctx.new_page()
    pg.goto(base_url + "#jp")
    pg.wait_for_selector("#body a[data-code]")
    got = pg.evaluate("""async () => { const cs = await loadCharts('jp'), top = new Set(), bad = [];
      for (const r of [...ALLR.values()].filter(r => cs[r.code]).slice(0, 25)) { await showPop({dataset: {code: r.code}, href: '#', closest: () => null}, {clientX: 100, clientY: 100}); pop.scrollTop = 0;
        top.add(Math.round(pop.querySelector('.cwrap').getBoundingClientRect().top - pop.getBoundingClientRect().top));
        if (!pop.classList.contains('land')) for (const e of pop.querySelectorAll('.sti:not(.stn)')) if (e.scrollWidth > e.clientWidth + 1) bad.push([r.code, e.innerText]);
        if (pop.classList.contains('land') && pop.scrollHeight > pop.clientHeight + 1) bad.push([r.code, 'scroll']); }
      return [top.size, bad]; }""")
    ctx.close()
    assert got == [1, []]


def test_ranking_and_map_use_the_adjusted_verdict(page, base_url):
    """小型★なしで見送りに直した銘柄は、表に出ていなくても（ランキング・地図から開いても）「見送り（参考）」で出る"""
    code = page.request.get(base_url + "data/jp_charts.json").json()["charts"].keys().__iter__().__next__()

    def small(r):
        res = r.fetch()
        data = res.json()
        for x in data["rows"]:
            if x["code"] == code:
                x.update(judge=4, star=0, mcap=300, since=0, mpA=0, starB=0, starC=0)
        r.fulfill(response=res, json=data)
    page.route(re.compile(r"/data/jp\.json"), small)
    page.goto(base_url + "#jp")
    page.wait_for_selector("#body a[data-code]")
    page.locator('.chip[data-j="1"]').click()   # 表に出ていない状態にする
    assert page.evaluate("c => !ROWS.has(c) && ALLR.get(c).judge === 4", code)
    page.evaluate("async c => { await showPop({dataset: {code: c}, href: '#', closest: () => null}, {clientX: 300, clientY: 100}); }", code)
    assert page.locator("#chartpop .stj .badge.jh").count() == 1
    assert page.evaluate("c => (r => r.judge === 0 && r.fj === 4)(mpSig().find(r => r.code === c))", code)


def _pinned(page, base_url, w=1440, h=790):
    page.set_viewport_size({"width": w, "height": h})
    page.add_init_script("localStorage.setItem('a1pin', '1')")
    page.goto(base_url + "#jp")
    page.wait_for_selector("#body a[data-code]")
    page.evaluate("""async () => { const cs = await loadCharts('jp'), r = data.rows.find(r => cs[r.code] && (cs[r.code].mg || []).length > 5 && cs[r.code].w && cs[r.code].m && cs[r.code].t.length === 250);
      await showPop({dataset: {code: r.code}, href: '#', closest: () => null}, {clientX: 300, clientY: 100}); }""")


def test_crosshair_points_to_the_same_day_everywhere(page, base_url):
    """日足のどの日に乗せても、ほかの段は同じ日、週足・月足はその日を含む足に縦線が出る。週足・月足に乗せると、日足はその期間の帯になる"""
    _pinned(page, base_url)
    bad = page.evaluate("""() => { const bad = [], S = [...pop.querySelectorAll('svg[data-x]')], q = s => JSON.parse(s.dataset.x), D = XD.t, W = XD.w.t, M = XD.m.t, day = pop.querySelector('.dayw svg');
      const at = (s, i) => { const o = q(s), R = s.getBoundingClientRect(), k = R.width / s.viewBox.baseVal.width; return [R.left + (o.a + (i - o.f) * o.s) * k, R.top + 20]; };
      const bar = s => { const o = q(s), l = s.querySelector('g.xh line'); return l ? Math.round((+l.getAttribute('x1') - o.a) / o.s) + o.f : null; };
      for (const i of [0, 1, 60, 123, 200, 240, 249]) { xhDraw(day, ...at(day, i)); const t = D[i];
        for (const s of S) { const o = q(s), b = bar(s); if (o.k === 'd') { if (b !== (i < o.f ? null : i)) bad.push(['d', i, b]); }
          else if (o.k === 'w') { if (!(W[b] >= t && (b === 0 || W[b - 1] < t))) bad.push(['w', t, W[b]]); } else if (M[b] !== Math.floor(t / 100)) bad.push(['m', t, M[b]]); } }
      const wk = S.find(s => q(s).k === 'w'), n = W.length - 5; xhDraw(wk, ...at(wk, n)); const o = q(day), x = day.querySelector('g.xh .xb'), a = Math.round((+x.getAttribute('x') + o.s / 2 - o.a) / o.s), c = Math.round(+x.getAttribute('width') / o.s);
      if (!(D[a] > W[n - 1] && D[a - 1] <= W[n - 1] && D[a + c - 1] <= W[n] && D[a + c] > W[n])) bad.push(['band', D[a], c]);
      return bad; }""")
    assert bad == []


def test_crosshair_follows_the_mouse_and_clears(page, base_url):
    _pinned(page, base_url)
    box = page.locator("#chartpop .dayw svg").bounding_box()
    page.mouse.move(box["x"] + box["width"] * .5, box["y"] + 60)
    page.wait_for_function("() => pop.querySelectorAll('.dayw g.xh line').length === 2")
    assert page.locator("#chartpop .cside g.xh").count() == 2
    page.mouse.move(5, 5)
    page.wait_for_function("() => !pop.querySelector('g.xh')")


@pytest.mark.parametrize("w,h", [(1440, 790), (1470, 836), (1440, 900)])
def test_pinned_chart_fits_the_screen(page, base_url, w, h):
    """チャート固定のとき、信用残・月足まで縦に動かさずに見える"""
    _pinned(page, base_url, w, h)
    assert page.evaluate("() => pop.scrollHeight - pop.clientHeight") <= 1


def test_favorite_by_key_while_flipping_charts(page, base_url):
    """固定中：→ で送りながら F・Enter で登録と解除。入力欄・Cmd+F・押しっぱなしでは動かない"""
    page.add_init_script("localStorage.setItem('a1pin', '1')")
    page.goto(base_url + "#jp")
    page.wait_for_selector("#body a[data-code]")
    page.wait_for_load_state("networkidle")   # あとから届くデータの描き直しで、知らせの文字が消えないように
    codes = _codes(page)
    page.locator("#body a[data-code]").first.click()   # 押したリンクに残っていても、Enter はお気に入りになる
    page.wait_for_selector("#chartpop .fvb")
    fav = lambda: set(page.evaluate("() => Object.keys(FAV.jp)"))
    page.keyboard.press("Enter")
    assert fav() == {codes[0]} and "入れました（1銘柄）" in page.locator("#chartpop .pmsg").inner_text()
    page.keyboard.press("ArrowRight")
    page.wait_for_function("c => pop.dataset.code === c && pop.querySelector('.cwrap')", arg=codes[1])
    assert page.locator("#chartpop .fvb").get_attribute("aria-pressed") == "false"
    page.keyboard.press("f")
    assert fav() == set(codes[:2]) and page.locator("#chartpop .fvb").get_attribute("aria-pressed") == "true"
    page.evaluate("() => document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Process', code: 'KeyF', bubbles: true, cancelable: true}))")   # 日本語入力のまま
    assert fav() == {codes[0]}
    page.evaluate("""() => { for (const o of [{metaKey: true}, {ctrlKey: true}, {repeat: true}]) document.dispatchEvent(new KeyboardEvent('keydown', {key: 'f', code: 'KeyF', bubbles: true, cancelable: true, ...o})); }""")
    assert fav() == {codes[0]}
    page.locator("#q").focus()
    page.keyboard.type("f")
    assert fav() == {codes[0]}
    # お気に入りの一覧の中で外しても、次の銘柄へ送れる
    page.evaluate("cs => { cs.forEach(c => isFav(c) || favToggle(c)); }", codes[:3])
    page.locator("#q").fill("")
    page.locator("#favchip").click()
    page.locator("#body a[data-code]").first.click()
    first = _codes(page)
    page.keyboard.press("f")
    page.keyboard.press("ArrowRight")
    page.wait_for_function("c => pop.dataset.code === c", arg=first[1])
    assert len(fav()) == 2


@pytest.mark.parametrize("width", [360, 390])
def test_favorite_button_on_phone_chart(page, base_url, width):
    ctx = page.context.browser.new_context(viewport={"width": width, "height": 800}, has_touch=True, is_mobile=True)
    pg = ctx.new_page()
    pg.goto(base_url + "#jp")
    pg.wait_for_selector("#body a[data-code]")
    pg.locator("#body a[data-code]").first.tap()
    pg.wait_for_selector("#chartpop .cwrap")
    pg.locator("#chartpop .tbar .fvb").tap()
    assert pg.evaluate("() => Object.keys(FAV.jp).length") == 1 and pg.locator("#chartpop .tbar .fvb").get_attribute("aria-pressed") == "true"
    box = [b.bounding_box() for b in pg.locator("#chartpop .tbar > *").all()]
    assert all(a["x"] + a["width"] <= b["x"] + 1 for a, b in zip(box, box[1:])) and box[-1]["x"] + box[-1]["width"] <= width - 6
    ctx.close()


def test_favorite_heart_is_red_and_position_is_shown(page, base_url):
    page.add_init_script("localStorage.setItem('a1pin', '1')")
    page.goto(base_url + "#jp")
    page.wait_for_selector("#body a[data-code]")
    color = lambda sel: page.evaluate("s => getComputedStyle(document.querySelector(s)).color", sel)
    codes = _codes(page)
    page.locator("#body a[data-code]").first.click()
    page.wait_for_selector("#chartpop .cwrap")
    assert page.locator("#chartpop .ppos").inner_text() == f"1 / {len(codes)}"
    for theme, red in (("dark", "rgb(255, 77, 94)"), ("light", "rgb(225, 29, 72)")):
        page.evaluate("t => { document.documentElement.dataset.theme = t; }", theme)
        assert color("#chartpop .fvb .fvh") != red and color(f'#body .fv[data-f="{codes[0]}"]') != red
        page.keyboard.press("Enter")
        assert color("#chartpop .fvb .fvh") == red and color(f'#body .fv[data-f="{codes[0]}"]') == red and color("#favchip .fvc") == red
        page.keyboard.press("Enter")
    page.keyboard.press("ArrowLeft")
    assert "最初の銘柄" in page.locator("#chartpop .pmsg").inner_text()


def test_favorite_change_is_shown_on_chart(page, base_url):
    _board(page, base_url)
    page.evaluate("""async () => { const cs = await loadCharts('jp'), c = FAVR.find(r => cs[r.code]).code; favToggle(c); const t = FAV.jp[c].s.topix; t.p = {...t.c, d: '2000-01-04', j: 9, f: 0};
      await showPop({dataset: {code: c}, href: '#', closest: () => null}, {clientX: 300, clientY: 100}); }""")
    assert page.locator("#chartpop .stf").inner_text().startswith("判定 9→") and "1/4から" in page.locator("#chartpop .stf").inner_text()


# ───────────── v170：「おすすめ」 ─────────────
def _recommend(page, base_url, market, rows):
    """本物の行を元に、値だけ替えた銘柄を並べて「おすすめ」を押す"""
    _board(page, base_url, market)
    page.evaluate("""([rows, jp]) => { const b = data.rows.find(r => r.mg && r.tv > 5) || data.rows[0];
      data.rows = rows.map((x, i) => { const r = {...b, code: 'T' + i, judge: 4, fj: null, star: 0, mcap: 5000, mpA: 5, mpB: 5, wStage: 2, adr: 3, atrx: 4, secR3: 0.5, d25: 5, up: 3, vol: 2, close: 100, tv: 100, v20: 1e6, ...x};
        if (jp) { const a = av20(r); r.mg = {...b.mg, s: a * (x.sd ?? 0.2), b: a * (x.bd ?? 2), s4: null}; } return r; }); render(); }""", [rows, market == "jp"])
    page.locator('#purp [data-rp="sw"]').click()
    return _codes(page)


def test_recommend_jp(page, base_url):
    rows = [{"adr": 4}, {"adr": 2.6}, {"star": 1, "adr": 5}, {"sd": 0.05, "bd": 0.5, "adr": 6},           # 0〜3 残る
            {"mpA": 0, "mpB": 0}, {"adr": 8}, {"atrx": 10}, {"up": 10}, {"vol": 5}, {"sd": 1.1}, {"bd": 5.5},  # 4〜10 外す
            {"mpA": 0, "mpB": 2, "adr": 7.9}, {"judge": 3}, {"mcap": 500}]                                    # 11 残る（雲だけ上向き）、12・13 は候補でない
    assert _recommend(page, base_url, "jp", rows) == ["T2", "T1", "T0", "T3", "T11"]   # ★ → ADR が 2.5 に近い（信用の追い風は順番に使わない）
    assert page.locator('#purp [data-rp="sw"]').inner_text() == "スイング 5"
    bar = page.locator("#recbar").inner_text()
    assert "買う候補 12 のうち、おすすめ 5" in bar and "外した候補 7" in bar
    page.locator("#recbar summary").click()
    assert "2023年からは" in page.locator("#recbar details").inner_text()
    li = page.locator("#recbar li").all_inner_texts()
    assert len(li) == 7 and "月足が上向きでない" in li[0] and "信用 避ける" in li[5] and "信用 避ける" in li[6]
    assert page.locator("#tvc").inner_text() == "TradingViewへ（5）"


def test_recommend_us(page, base_url):
    rows = [{"atrx": 3}, {"atrx": 9}, {"atrx": 12, "up": 15, "vol": 9}, {"adr": 9}, {"wStage": 3}, {"mpA": 0, "mpB": 0}]
    assert _recommend(page, base_url, "us", rows) == ["T2", "T1", "T0"]
    assert "ATR倍が高い順" in page.locator("#recbar").inner_text()


def test_recommend_ignores_filters_and_says_when_empty(page, base_url):
    page.set_viewport_size({"width": 390, "height": 844})
    codes = _recommend(page, base_url, "jp", [{"adr": 9}, {"adr": 3}])
    assert codes == ["T1"]
    page.locator("#fbtn").click()
    page.locator('#fbox [data-ft="c"]').click()            # スマホは種類のボタンで切り替える
    page.locator("#adf").select_option("g5")
    assert "「おすすめ」では絞り込みを使いません" in page.locator("#fact").inner_text()
    assert _codes(page) == ["T1"]
    page.evaluate("() => { data.rows[1].adr = 9; render(); }")
    assert _codes(page) == [] and "おすすめに合う銘柄はありません" in page.locator("#body").inner_text()
    assert page.locator("#recbar details").get_attribute("open") is not None and page.locator("#recbar li").count() == 2
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    page.locator('.chip[data-j="pos"]').click()
    assert page.locator("#recbar").is_hidden()


# ───────────── v171：「自分の条件」 ─────────────
def test_my_conditions_save_recall_and_delete(page, base_url):
    _recommend(page, base_url, "jp", [{"adr": 3, "rs": 95}, {"adr": 3, "rs": 40}, {"adr": 9, "rs": 95}, {"judge": 1, "rs": 95}])
    page.locator('.chip[data-j="pos"]').click()
    before = _codes(page)
    page.locator("#myadd").click()
    assert page.locator("#fbox").is_visible() and page.locator("#myb").input_value() == "rec"
    page.locator("#rsf").select_option("g90") if page.locator('#rsf option[value="g90"]').count() else page.locator("#rsf").select_option("90")
    assert _codes(page) == ["T0"]                       # おすすめの条件＋RS
    page.locator("#myn").fill("<b>強い</b>")
    page.locator("#mysv").click()
    chip = page.locator('.chip[data-j="my0"]')
    assert chip.inner_text() == "<b>強い</b> 1" and page.locator("#myf").is_hidden()
    page.locator('.chip[data-j="pos"]').click()          # 出ると、元の絞り込みに戻る
    assert _codes(page) == before and page.locator("#rsf").input_value() == "" and page.locator("#mybar").is_hidden()
    chip.click()                                          # 1回押すだけで呼び出せる
    assert _codes(page) == ["T0"] and page.locator("#tvc").inner_text() == "TradingViewへ（1）"
    page.locator("#myed").click()
    page.locator("#myb").select_option("all")
    assert _codes(page) != ["T0"] and "まだ保存していません" in page.locator("#myt").inner_text()
    page.locator("#mycx").click()                         # やめると保存した形に戻る
    assert _codes(page) == ["T0"]
    page.locator('#purp [data-rp="sw"]').click()        # おすすめは影響を受けない
    assert _codes(page) == ["T0", "T1"]
    chip.click(); page.locator("#myed").click(); page.locator("#mydl").click()
    assert page.locator("#mydl").inner_text() == "もう一度押すと削除"
    page.locator("#mydl").click()
    assert page.locator('.chip[data-j="my0"]').inner_text() == "＋ 追加" and _codes(page) == before


def test_my_conditions_ten_per_market_and_survive_reload(page, base_url):
    page.set_viewport_size({"width": 390, "height": 844})
    _board(page, base_url, "jp")
    for i in range(10):
        page.locator("#myadd").click()
        page.locator("#myb").select_option("pos")
        page.locator('#fbox [data-ft="c"]').click()
        page.locator("#adf").select_option(index=i % 3 + 1)
        page.locator('#head th[data-k="up"]').click()
        page.locator("#myn").fill(f"条件{i + 1}")
        page.locator("#mysv").click()
    assert page.locator("#myadd").count() == 0
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    want = _codes(page)
    page.reload()
    page.wait_for_selector("#body a[data-code]")
    page.locator('.chip[data-j="my9"]').click()
    assert _codes(page) == want and page.evaluate("() => [sortKey, adf.selectedIndex]") == ["up", 1]
    page.locator('.tab[data-m="us"]').click()             # 市場ごとに別。移ると絞り込みは残さない
    page.wait_for_function("() => data && mkt === 'us' && document.querySelector('#body a[data-code]')")
    assert page.locator("#myadd").count() == 1 and page.locator("#adf").input_value() == "" and page.evaluate("() => sel") == "pos"


def test_my_conditions_broken_storage_is_ignored(page, base_url):
    page.add_init_script("""localStorage.setItem('a1my', '{"jp":[null,5,{"n":"x","b":"??","v":{"adf":"zzz","rsf":9},"p":"q"}],"us":3}')""")
    _board(page, base_url, "jp")
    page.locator('.chip[data-j="my0"]').click()
    assert page.locator("#mybar").is_visible()


# ───────────── v172：目的別の「おすすめ」 ─────────────
def _purpose(page, k):
    page.locator(f'#purp [data-rp="{k}"]').click()
    return _codes(page)


def test_purpose_presets_jp(page, base_url):
    base = {"judge": 0, "h52": 0.8, "d25": 2, "tvr": 1, "r20": 5, "secR3": 0.5, "mCloud": 2, "up": 1}
    rows = [{**base, "tv": 100, "adr": 5}, {**base, "tv": 900, "adr": 7}, {**base, "tv": 99, "adr": 9}, {**base, "tv": 500, "adr": 3.9},         # 0〜3 スキャ：0・1
            {**base, "h52": 0.5, "tv": 5}, {**base, "h52": 0.5, "tv": 9}, {**base, "h52": 0.5, "up": 3}, {**base, "h52": 0.5, "adr": 2.9},   # 4〜7 デイトレ：4・5
            {**base, "judge": 1, "h52": 0.96, "adr": 2, "vol": 1.2, "d25": 3}, {**base, "judge": 1, "h52": 0.96, "adr": 2, "vol": 0.6, "d25": 1},   # 8・9 中期・長期
            {**base, "judge": 1, "h52": 0.96, "adr": 2, "bd": 6}, {**base, "judge": 1, "h52": 0.96, "adr": 2, "mcap": 299},   # 10・11 信用が重い・小さい
            {**base, "h52": 0.96, "adr": 2, "d25": 9}, {**base, "h52": 0.96, "adr": 2, "mCloud": 1}, {**base, "judge": 1, "h52": 0.96, "adr": 2, "atrx": 10}]   # 12 長期だけ・13 雲の中・14 伸びすぎ
    assert _recommend(page, base_url, "jp", rows) == []
    got = _purpose(page, "sc")
    assert got[0] == "T1" and "T0" in got and "T2" not in got and "T3" not in got
    assert _purpose(page, "dy") == ["T5", "T4"]
    assert "前日の高値を超えたら" in page.locator("#recbar").inner_text()
    assert _purpose(page, "md") == ["T9", "T8"]
    assert _purpose(page, "lg") == ["T12", "T8", "T9"]
    assert page.locator('#purp [data-rp="lg"]').inner_text() == "長期 3" and page.locator("#tvc").inner_text() == "TradingViewへ（3）"
    assert page.locator('#purp [aria-pressed="true"]').all_inner_texts() == ["長期 3"]


def test_purpose_buttons_are_visible_without_a_click(page, base_url):
    """6つの目的は、開いてすぐ見えて、1回押すだけで銘柄が並ぶ。数字は押したあとの銘柄数と同じ"""
    for w in (1280, 390):
        page.set_viewport_size({"width": w, "height": 844})
        _board(page, base_url, "jp")
        t = page.locator("#purp button").all_inner_texts()
        assert [x.split(" ")[0] for x in t] == ["スキャルピング", "デイトレ", "スイング", "押し目", "中期", "長期"] and page.locator("#recchip").count() == 0
        for i, k in enumerate(["sc", "dy", "sw", "pb", "md", "lg"]):
            assert page.locator(f'#purp [data-rp="{k}"]').is_visible()
            n = len(_purpose(page, k))
            assert int(t[i].split(" ")[1]) == n or n >= 100
        assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
        page.locator('.chip[data-j="pos"]').click()
        assert page.locator('#purp [aria-pressed="true"]').count() == 0


def test_purpose_excludes_stopped_price(page, base_url):
    """買収などで値段が止まった銘柄（ADR 0.6%未満）は、中期・長期に出ない"""
    b = {"judge": 1, "h52": 0.96, "d25": 1, "tvr": 1, "r20": 5, "secR3": 0.9, "mCloud": 2, "up": 0, "vol": 1, "atrx": 2}
    for m in ("jp", "us"):
        _recommend(page, base_url, m, [{**b, "adr": 0.59, "mcap": 5000}, {**b, "adr": 0.6, "mcap": 5000}])
        assert _purpose(page, "md") == ["T1"] and _purpose(page, "lg") == ["T1"]


def test_swing_drops_negative_boost(page, base_url):
    """スイング：後押し点がマイナスの候補は外し、理由を出す。検証（dn1）が不合格なら外さない"""
    rows = [{"adr": 3, "secR3": .5, "d25": 5, "sd": .25}, {"adr": 3, "secR3": .1, "d25": 5, "sd": .25}]
    for ok, want in ((True, ["T0"]), (False, ["T0", "T1"])):
        page.goto("about:blank")
        page.unroute_all()
        _margin_pass(page, True)
        _boost(page, True, True, ok)
        _recommend(page, base_url, "jp", rows)
        page.wait_for_function("() => BST && BST.t")
        assert _codes(page) == want
        assert page.locator("#recbar li").all_inner_texts() == (["T1 " + page.evaluate("() => data.rows[1].name") + "：後押し −1（弱い業種（下位40%））"] if ok else []) or page.locator("#recbar details").get_attribute("open") is None


def test_purpose_presets_us(page, base_url):
    base = {"judge": 0, "h52": 0.8, "d25": 2, "tvr": 1, "r20": 5, "secR3": 0.9, "mCloud": 2, "mcap": 50, "fjR": None}
    rows = [{**base, "h52": 0.96, "r20": 3}, {**base, "h52": 0.96, "r20": 9}, {**base, "h52": 0.96, "secR3": 0.59}, {**base, "h52": 0.96, "mcap": 9},
            {**base, "judge": 1, "atrx": 2}, {**base, "judge": 1, "atrx": 6}, {**base, "judge": 0, "fj": 4, "fjR": 1, "atrx": 1}, {**base, "judge": 0, "fj": 4, "fjR": 2}]
    _recommend(page, base_url, "us", rows)
    assert _purpose(page, "md") == ["T1", "T0"]
    assert _purpose(page, "lg") == ["T5", "T4", "T6"]      # 恐怖指数だけの見送りは入れる。地合いの見送りは入れない


def test_purpose_preset_as_base_of_my_condition(page, base_url):
    """長期を見ているときにMy setting の「＋ 追加」→ 範囲は長期。390px でも横にはみ出さない"""
    page.set_viewport_size({"width": 390, "height": 844})
    _board(page, base_url, "jp")
    page.locator('#purp [data-rp="sw"]').click()
    codes = _purpose(page, "lg")
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    page.locator("#myadd").click()
    assert page.locator("#myb").input_value() == "r-lg" and _codes(page) == codes
    page.locator("#mysv").click()
    assert page.locator('.chip[data-j="my0"]').inner_text() == f"My setting 1 {len(codes)}"


# ───────────── v182：判定の複数選択 ─────────────
@pytest.mark.parametrize("width", [1280, 390])
def test_judge_multi_select(page, base_url, width):
    """判定は複数選べて、足した分だけ銘柄が出る。もう一度押すと外れ、全部外すと「見送り以外」に戻る"""
    page.set_viewport_size({"width": width, "height": 844})
    _recommend(page, base_url, "jp", [{"judge": 4, "star": 1}, {"judge": 4}, {"judge": 3}, {"judge": 2}, {"judge": 1}, {"judge": 0}])
    j = lambda k: page.locator(f'#counts [data-j="{k}"]')
    on = lambda: page.locator('#counts [aria-pressed="true"]').evaluate_all("a => a.map(e => e.dataset.j).join('')")
    j(5).click()
    assert _codes(page) == ["T0"] and on() == "5" and "複数選べます" in page.locator("#counts").inner_text()
    j(4).click()
    assert _codes(page) == ["T0", "T1"] and on() == "54"
    j(1).click()
    assert _codes(page) == ["T0", "T1", "T4"] and page.locator("#tvc").inner_text() == "TradingViewへ（3）"
    j(4).click()
    assert _codes(page) == ["T0", "T4"] and on() == "51"
    j(5).click(); j(1).click()
    assert on() == "" and page.evaluate("() => sel") == "pos" and len(_codes(page)) == 5
    j(0).click(); j("all").click()                          # ほかのボタンを押すと、判定の選択は消える
    assert on() == "" and len(_codes(page)) == 6
    j(3).click()
    assert _codes(page) == ["T2"]
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


def test_judge_multi_select_keeps_on_market_change(page, base_url):
    """市場を替えても選んだ判定は残る。米国株に無い「5 本命」は外す"""
    _board(page, base_url, "jp")
    for k in (5, 4, 3):
        page.locator(f'#counts [data-j="{k}"]').click()
    page.locator('.tab[data-m="us"]').click()
    page.wait_for_function("() => data && mkt === 'us' && data.rows[0].sym.indexOf('TSE') < 0 && document.querySelector('#counts [data-j=\"4\"]')")
    assert page.locator('#counts [aria-pressed="true"]').evaluate_all("a => a.map(e => e.dataset.j).join('')") == "43"


# ───────────── v184：絞り込み条件の並び ─────────────
@pytest.mark.parametrize("market,width,cols", [("jp", 1300, 4), ("us", 1300, 3), ("jp", 900, 2), ("jp", 390, 1), ("us", 390, 1)])
def test_filter_panel_layout(page, base_url, market, width, cols):
    """種類ごとの列にそろう：列の数・同じ列の欄の左右の端・はみ出しなし。米国株では使えない「信用」「市場」は出ない"""
    page.set_viewport_size({"width": width, "height": 900})
    _board(page, base_url, market)
    page.locator("#fbtn").click()
    g = page.evaluate("""() => [...document.querySelectorAll('#fbox .fgp')].filter(e => e.offsetParent).map(e => ({x: Math.round(e.getBoundingClientRect().left),
        s: [...e.querySelectorAll('select')].filter(q => q.offsetParent).map(q => { const b = q.getBoundingClientRect(); return [Math.round(b.left), Math.round(b.right), Math.round(b.height)].join(); })}))""")
    assert len({q["x"] for q in g}) == cols
    assert all(len(set(q["s"])) == 1 for q in g)
    w = {int(q["s"][0].split(",")[1]) - int(q["s"][0].split(",")[0]) for q in g}
    assert max(w) - min(w) <= 1                              # どの列も欄の幅が同じ
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    if market == "us":
        assert page.locator("#sg").is_hidden() and page.locator("#mvf").is_hidden() and page.locator('#fbox [data-ft="d"]').is_hidden()
    if cols == 1:
        assert len(g) == 1 and page.locator("#ix").is_visible() and page.locator("#adf").is_hidden()
        page.locator('#fbox [data-ft="c"]').click()
        assert page.locator("#adf").is_visible() and page.locator("#ix").is_hidden()


def test_filter_active_row(page, base_url):
    """使っている条件は、たたんでいても表の上に出る。× で1つずつ、「すべて外す」でまとめて外せる。銘柄数は前と後"""
    _recommend(page, base_url, "jp", [{"adr": 3, "rs": 95}, {"adr": 9, "rs": 95}, {"adr": 3, "rs": 40}])
    page.locator('.chip[data-j="pos"]').click()
    assert page.locator("#fact").is_hidden()
    page.locator("#fbtn").click()
    page.locator("#rsf").select_option("90"); page.locator("#adf").select_option("l8")
    page.locator("#fbtn").click()
    assert page.locator("#fbox").is_hidden() and _codes(page) == ["T0"]
    assert page.locator("#fact b").inner_text() == "3 → 1銘柄" and page.locator("#fbtn").inner_text() == "絞り込み条件 ▸ 2"
    assert page.locator("#fact button").all_inner_texts() == ["RS：90以上×", "ADR%：8未満（検証で有利）×", "すべて外す"]
    page.locator('#fact [data-fx="rsf"]').click()
    assert sorted(_codes(page)) == ["T0", "T2"] and page.locator("#rsf").input_value() == ""
    page.locator('#fact [data-fx="*"]').click()
    assert len(_codes(page)) == 3 and page.locator("#fact").is_hidden()
    page.evaluate("() => { secPick = data.rows[0].sector || '化学'; render(); }")      # ランキングで選んだ業種も同じ所に出て、外せる
    assert "業種：" in page.locator("#fact").inner_text() and "業種・テーマ：業種" not in page.locator("#fact").inner_text()
    page.locator('#fact [data-fx="secf"]').click()
    assert page.evaluate("() => secPick") == "" and len(_codes(page)) == 3


# ───────────── v185：VCS 80以上・縮みのあとの上抜け ─────────────
def test_vcs_filter_and_breakout_tag(page, base_url):
    # v193：絞り込みは今日の値で見る（直近10日の最大で見ていたため、今日は80未満の銘柄が並んでいた）
    _recommend(page, base_url, "jp", [{"vcs10": 85, "vcs": 80, "vb": None}, {"vcs10": 75, "vcs": 40, "vb": [0, 75]}, {"vcs10": 90, "vcs": 30, "vb": [3, 90]}, {"vcs10": 72, "vcs": 72, "vb": None}])
    page.locator('.chip[data-j="pos"]').click()
    page.locator("#fbtn").click()
    for v, want in (("g40", ["T0", "T1", "T3"]), ("g70", ["T0", "T3"]), ("g80", ["T0"]), ("l40", ["T2"]), ("br0", ["T1"]), ("br5", ["T1", "T2"])):
        page.locator("#vcf").select_option(v)
        assert sorted(_codes(page)) == want, v
    t = page.locator("#vcf option").all_inner_texts()
    assert [x for x in t if "有利" in x] == ["縮んだあと今日上に抜けた・上昇中（検証で有利）"]
    tag = page.locator("#body .ipt")
    assert sorted(tag.all_inner_texts()) == ["縮み→上抜け 3日前", "縮み→上抜け 今日"]
    page.locator("#vcf").select_option("br0")
    assert "good" in page.locator("#body .ipt").get_attribute("style")
    page.goto("about:blank")
    _board(page, base_url, "us")
    v = page.evaluate("() => [...vcf.options].map(o => o.value)")
    assert "g80" in v and "br0" not in v and not [x for x in page.evaluate("() => [...vcf.options].map(o => o.text)") if "有利" in x]


# ───────────── v193：絞り込みの点検 ─────────────
def _between(n, a, b):
    return n is not None and a <= n <= b


def _num(k, lo=None, hi=None):
    return lambda r: r.get(k) is not None and (lo is None or r[k] >= lo) and (hi is None or r[k] < hi)


def _mg(f):
    return lambda r: bool(r.get("mg")) and f(999 if r["mg"].get("r") is None else r["mg"]["r"])


# 画面の式とは別に書いた答え。条件名に書いてあるとおりに、データをそのまま読む
FILTERS = {
    "rsf": {"95": _num("rs", 95), "90": _num("rs", 90), "80": _num("rs", 80), "l80": _num("rs", None, 80)},
    "adf": {"g0.6": _num("adr", 0.6), "l8": _num("adr", None, 8), "2_5": _num("adr", 2, 5), "2_3": _num("adr", 2, 3), "3_8": _num("adr", 3, 8), "g5": _num("adr", 5)},
    "atf": {"l10": _num("atrx", None, 10), "l2": _num("atrx", None, 2), "7_10": _num("atrx", 7, 10), "g2": _num("atrx", 2), "l4": _num("atrx", None, 4), "4_7": _num("atrx", 4, 7), "g7": _num("atrx", 7)},
    "dvf": {"l15": _num("d25", None, 15), "l10": _num("d25", None, 10), "g15": _num("d25", 15), "g10": _num("d25", 10), "l50": _num("d25", None, 50)},
    "vcf": {"g40": _num("vcs", 40), "g60": _num("vcs", 60), "g70": _num("vcs", 70), "g80": _num("vcs", 80), "l40": _num("vcs", None, 40),
            "br0": lambda r: bool(r.get("vb")) and r["vb"][0] == 0, "br5": lambda r: bool(r.get("vb")) and r["vb"][0] <= 5},
    "wsf": {"2": lambda r: r["wStage"] == 2, "12": lambda r: r["wStage"] in (1, 2), "n2": lambda r: r["wStage"] != 2, "1": lambda r: r["wStage"] == 1, "3": lambda r: r["wStage"] == 3, "4": lambda r: r["wStage"] == 4},
    "mpf": {"u13": lambda r: _between(r["mpA"], 1, 3), "u46": lambda r: _between(r["mpA"], 4, 6), "u712": lambda r: _between(r["mpA"], 7, 12), "u13p": _num("mpA", 13), "u": _num("mpA", 1), "d": lambda r: r["mpA"] == 0,
            "o": lambda r: (r["mpA"] or 0) >= 1 or (r["mpB"] or 0) >= 1},
    "utf": {"1": lambda r: r.get("ut") == 1, "0": lambda r: r.get("ut") == 0},
    "wvf": {**{k: (lambda r, n=int(k): bool(r.get("wv")) and r["wv"][0] == n) for k in "012345"}, "6": lambda r: bool(r.get("wv")) and r["wv"][0] in range(6, 200, 2), "7": lambda r: bool(r.get("wv")) and r["wv"][0] in range(7, 201, 2),
            "3a": lambda r: bool(r.get("wv")) and r["wv"][0] == 3 and r["wv"][4] == 0, "3b": lambda r: bool(r.get("wv")) and r["wv"][0] == 3 and r["wv"][4] == 1,
            "3c": lambda r: bool(r.get("wv")) and r["wv"][0] == 3 and r["wv"][4] == 1 and r["wv"][6] in range(6)},
    "hlf": {"u": lambda r: bool(r.get("hl")) and r["hl"][0] == 1 and r["hl"][4] == 0, "u2": lambda r: bool(r.get("hl")) and r["hl"][0] == 1 and r["hl"][4] == 0 and r["hl"][1] >= 2,
            "ua": lambda r: bool(r.get("hl")) and r["hl"][0] == 1, "d": lambda r: bool(r.get("hl")) and r["hl"][0] == -1},
    "mcf": {"u13": lambda r: r["mCloud"] == 2 and _between(r["mcN"], 1, 3), "u46": lambda r: r["mCloud"] == 2 and _between(r["mcN"], 4, 6), "u7": lambda r: r["mCloud"] == 2 and _between(r["mcN"], 7, 9999),
            "u": lambda r: r["mCloud"] == 2, "m": lambda r: r["mCloud"] == 1, "d": lambda r: r["mCloud"] == 0},
    "htf": {"n": lambda r: not (r.get("ht") or 0) > 0 and not r.get("jf"), "2": lambda r: r.get("ht") == 2, "12": lambda r: r.get("ht") in (1, 2), "jx": lambda r: bool(r.get("jf"))},
    "mgf": {"l1": _mg(lambda x: x < 1), "1_3": _mg(lambda x: 1 <= x < 3), "3_10": _mg(lambda x: 3 <= x < 10), "g10": _mg(lambda x: x >= 10), "bwd": lambda r: bool(r.get("mg")) and (r["mg"].get("bw") or 0) < 0},
}


@pytest.mark.parametrize("market", ["jp", "us"])
def test_every_number_filter_matches_data(page, base_url, market):
    """数字の絞り込みを全部1つずつ選び、本物のデータから別に数えた銘柄と同じか確かめる"""
    _board(page, base_url, market)
    rows = page.evaluate("() => data.rows")
    seen = page.evaluate("""ids => { const o = {}; for (const id of ids) { const e = document.getElementById(id); o[id] = {}; for (const v of [...e.options].map(x => x.value).filter(Boolean)) { e.value = v; sel = 'all'; render(); o[id][v] = [...ROWS.keys()].map(String); } e.value = ''; } render(); return o; }""", list(FILTERS))
    for fid, opts in seen.items():
        for v, got in opts.items():
            assert set(got) == {str(r["code"]) for r in rows if FILTERS[fid][v](r)}, f"{fid} {v}"


def test_filter_shows_its_column_and_hidden_rows(page, base_url):
    # 使っている絞り込みの数字の列を出す。判定で隠れている銘柄の数を知らせ、押すと出す
    rows = [{"vcs": 85, "vcs10": 90, "judge": 0}, {"vcs": 95, "vcs10": 95, "judge": 0}, {"vcs": 10, "vcs10": 88, "judge": 4}]
    _recommend(page, base_url, "jp", rows)
    page.locator('.chip[data-j="pos"]').click()
    heads = lambda: page.evaluate("() => [...document.querySelectorAll('#head th')].map(t => t.dataset.k)")   # noqa: E731
    assert "vcs" not in heads()
    page.locator("#fbtn").click()
    page.locator("#vcf").select_option("g80")
    h = heads()
    assert h[h.index("atrx") + 1] == "vcs"
    assert page.locator("#body .empty").count() == 1 and "2銘柄あります" in page.locator("#body .shall").inner_text()
    assert "見送りなども入れる（2銘柄）" in page.locator("#fact").inner_text()
    page.locator("#body .shall").click()
    assert sorted(_codes(page)) == ["T0", "T1"] and page.locator("#fact .fal").count() == 0
    page.locator('#head th[data-k="vcs"]').click()
    assert _codes(page) == ["T1", "T0"]
    page.locator("#fact .fcl").click()
    assert "vcs" not in heads()
    page.locator('.chip[data-j="pos"]').click()   # 検索でも、見送りの銘柄があることを知らせる
    page.fill("#q", "T1")
    page.locator("#body .shall").click()
    assert _codes(page) == ["T1"]


def test_higher_low_filter(page, base_url):
    # v194：安値の切り上げ。[向き, 続いた回数, 谷から何日目, 谷の安値, 割ったか]
    rows = [{"hl": [1, 1, 8, 90.5, 0]}, {"hl": [1, 3, 12, 91, 0]}, {"hl": [1, 2, 20, 105, 1]}, {"hl": [-1, 0, 6, 80, 0]}, {"hl": None}]
    _recommend(page, base_url, "jp", [{"vcs": 85, "mpA": 0, "mpB": 3 if i != 1 else 0, **r} for i, r in enumerate(rows)])
    page.locator('.chip[data-j="pos"]').click()
    page.locator("#fbtn").click()
    for v, want in (("u", ["T0", "T1"]), ("u2", ["T1"]), ("ua", ["T0", "T1", "T2"]), ("d", ["T3"])):
        page.locator("#hlf").select_option(v)
        assert sorted(_codes(page)) == want, v
    page.locator("#hlf").select_option("ua")
    c = page.locator('#head th[data-k="hlS"]')
    assert c.count() == 1
    c.click()
    assert _codes(page) == ["T1", "T0", "T2"]             # 続いた回数の多い順、割ったものは後ろ
    n = page.evaluate("() => [...document.querySelectorAll('#head th')].findIndex(t => t.dataset.k === 'hlS')")
    assert [x.strip().replace("\n", "") for x in page.locator(f"#body td:nth-child({n + 1})").all_inner_texts()] == ["▲3回", "▲", "▲2回割れ"]
    # 3つの条件（VCS 80以上・安値切り上げ・月足が上向き）を一緒に選べる
    page.locator("#hlf").select_option("u")
    page.locator("#vcf").select_option("g80")
    page.locator("#mpf").select_option("o")
    assert _codes(page) == ["T0"]
    page.evaluate("() => { data.rows.forEach((r, i) => { r.ut = i ? 1 : 0; }); render(); }")   # 上昇トレンド
    page.locator("#utf").select_option("1")
    assert _codes(page) == []
    page.locator("#utf").select_option("0")
    assert _codes(page) == ["T0"]


def test_wave_filter(page, base_url):
    # v196：第何波か。[第何波か, 起点の谷から何日目, 谷の安値, 前の高値, 超えたか, 押しの深さ%, 超えて何日目]
    rows = [[1, 7, 90, None, 0, None, None], [2, 20, 90, 110, 0, None, None], [3, 6, 100, 110, 0, 50, None], [3, 12, 100, 110, 1, 40, 6], [4, 30, 100, 120, 0, None, None], [5, 8, 112, 120, 1, 30, 0], [8, 9, 90, 120, 0, None, None], [9, 9, 90, 120, 0, 20, None], [0, None, None, None, 0, None, None], None, [3, 12, 100, 110, 1, 40, 5]]
    _recommend(page, base_url, "jp", [{"wv": w} for w in rows])
    page.locator('.chip[data-j="pos"]').click()
    page.locator("#fbtn").click()
    want = {"1": [0], "2": [1], "3": [2, 3, 10], "3a": [2], "3b": [3, 10], "3c": [10], "4": [4], "5": [5], "6": [6], "7": [7], "0": [8]}
    assert page.evaluate("() => [...document.querySelectorAll('#wvf option')].map(o => o.value).filter(Boolean).sort()") == sorted(want)
    for v, w in want.items():
        page.locator("#wvf").select_option(v)
        assert sorted(_codes(page)) == sorted(f"T{i}" for i in w), v
    page.locator("#wvf").select_option("3")
    page.evaluate("() => { data.rows = data.rows.filter(r => r.code !== 'T10'); render(); }")
    page.locator('#head th[data-k="wvS"]').click()
    assert _codes(page) == ["T3", "T2"]
    n = page.evaluate("() => [...document.querySelectorAll('#head th')].findIndex(t => t.dataset.k === 'wvS')")
    cell = page.locator(f"#body td:nth-child({n + 1})")
    assert [x.strip().replace("\n", "") for x in cell.all_inner_texts()] == ["第3波超え6日", "第3波"]
    tip = cell.nth(1).locator("[title]").first.get_attribute("title")
    assert "1回目の切り上げの谷 100" in tip and "前の高値 110" in tip and "まだ終値で超えていない" in tip and "50%" in tip
    page.locator("#wvf").select_option("")
    assert page.locator('#head th[data-k="wvS"]').count() == 0


def test_signal_day_is_only_in_all_columns(page, base_url):
    # v194：「合図の日」はふだんの表に出さず、「すべての列」とチャートの題に出す
    _recommend(page, base_url, "jp", [{"since": 0}])
    has = lambda: page.locator('#head th[data-k="since"]').count()   # noqa: E731
    assert has() == 0
    assert "合図" in page.evaluate("() => stOf(FAVR[0]).j") and "当日" in page.evaluate("() => stOf(FAVR[0]).j")
    page.locator("#allc").click()
    assert has() == 1


def test_empty_message_is_visible_on_phone(browser_phone, base_url):
    pg = browser_phone(375)
    _board(pg, base_url, "us")
    pg.fill("#q", "zzzzzz")
    pg.wait_for_selector("#body .empty > div")
    b = pg.locator("#body .empty > div").bounding_box()
    assert b["x"] >= 0 and b["x"] + b["width"] <= 375


# ───────────── v183：IPO と IPO base ─────────────
IPO_ROWS = [{"ld": "2026-11-02", "ipo": {"s": "base", "n": 30, "pv": 110, "k": "h", "len": 20, "d": 0.3, "gap": 0.1, "lo": 77}},
            {"ld": "2026-11-02", "ipo": {"s": "out", "n": 30, "ago": 2, "dt": "2026-12-24", "pv": 98, "k": "k", "len": 15, "d": 0.2, "x0": 0.01, "x": 0.02, "lo": 80}},
            {"ld": "2026-11-02", "ipo": {"s": "base", "n": 30, "pv": 104, "k": "k", "len": 12, "d": 0.18, "gap": 0.04, "lo": 85}},
            {"ld": "2026-11-02", "ipo": {"s": "out", "n": 30, "ago": 2, "dt": "2026-12-24", "pv": 90, "k": "h", "len": 15, "d": 0.2, "x0": 0.01, "x": 0.11, "lo": 80}},
            {"ld": "2026-11-02", "ipo": {"s": "broken", "n": 30, "d": 0.55}}, {"ld": "2026-12-22", "ipo": {"s": "new", "n": 4}}, {"ld": None, "ipo": None}]


@pytest.mark.parametrize("market,width", [("jp", 1280), ("us", 390)])
def test_ipo_chip_and_states(page, base_url, market, width):
    """「IPO」を押すと上場1年以内だけ。買いやすい順に並び、状態で絞れる。色は検証で差があった日本株だけ"""
    page.set_viewport_size({"width": width, "height": 844})
    _recommend(page, base_url, market, IPO_ROWS)
    assert page.locator("#ipobar").is_hidden() and page.locator("#ipochip").inner_text() == "IPO 6"
    page.locator("#ipochip").click()
    assert _codes(page) == ["T1", "T2", "T0", "T5", "T3", "T4"]
    t = page.locator("#ipobar button").all_inner_texts()
    assert t == ["すべて 6", "買える範囲 1", "買いポイントの近く 1", "もみ合い中 1", "もみ合いの前 1", "上抜け済み 1", "崩れ 1"]
    tag = page.locator("#body .ipt")
    assert tag.first.inner_text() == "IPO base 上抜け +2.0%" and "good" in (tag.first.get_attribute("style") or "") if market == "jp" else not tag.first.get_attribute("style")
    page.locator('#ipobar [data-ip="nr"]').click()
    assert _codes(page) == ["T2"] and page.locator("#tvc").inner_text() == "TradingViewへ（1）"
    assert ("+4.0%" if market == "jp" else "良くならなかった") in page.locator("#ipobar").inner_text()
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    page.locator('.chip[data-j="pos"]').click()
    assert page.locator("#ipobar").is_hidden()


def test_ipo_chip_hidden_without_data(page, base_url):
    _recommend(page, base_url, "jp", [{"ipo": None}])
    assert page.locator("#ipochip").count() == 0


# ───────────── v174：信用の平均建値と含み損益 ─────────────
def _with_cost(page, pb, ps, sell=100_000, buy=500_000):
    """最後の値段 1,249円・1日の出来高 100万株の銘柄に、信用の平均建値を入れる"""
    days = [int(f"25{m:02d}{d:02d}") for m in range(1, 13) for d in range(1, 29)][-250:]

    def charts(r):
        d = _chart(250)
        d["t"], d["v"], d["c"] = days, [1_000_000] * 250, [1000 + i for i in range(250)]
        d["mg"] = [[days[200], sell, buy], [days[215], sell, buy, ps, pb], [days[248], sell, buy, ps, pb], [days[249], sell, buy, ps, pb]]
        j = r.fetch().json()
        for k in j["charts"]:
            j["charts"][k] = d
        r.fulfill(json=j)

    def rows(r):
        j = r.fetch().json()
        for x in j["rows"]:
            if x.get("mg"):
                x["mg"].update(s=sell, b=buy, pb=pb, ps=ps)
                x.update(close=1249, v20=1_000_000, tv=12.5)
        r.fulfill(json=j)
    page.route("**/data/jp_charts.json*", charts)
    page.route(re.compile(r"/data/jp\.json"), rows)


@pytest.mark.parametrize("pb,sell,red", [(1561.25, 100_000, False), (1561.25, 1_000_000, True), (1300, 1_000_000, False)])
def test_margin_cost_in_chart_and_table(page, base_url, pb, sell, red):
    """含み損20%（避けるでなければ色なし、避けるなら赤）、含み損4%は避けるでも色なし。表とチャートで同じ"""
    _margin_pass(page, False)
    _with_cost(page, pb, 1135.45, sell)
    _board(page, base_url)
    want = "−20%" if pb > 1500 else "−4%"
    page.evaluate("""async () => { const r = data.rows.find(r => r.mg && r.mg.pb); await showPop({dataset: {code: r.code}, href: '#', closest: () => null}, {clientX: 300, clientY: 100}); }""")
    box = page.locator("#chartpop .mgph").inner_text() + "".join(page.locator("#chartpop .mgph svg text").all_text_contents())
    assert f"平均 {pb:,.0f}円（{want}）" in box and "平均 1,135円（−10%）" in box
    assert ("買い方の含み損 20%" in box) == red
    cell = page.evaluate("() => { allCols = true; const r = data.rows.find(r => r.mg && r.mg.pb); return cols().find(c => c.k === 'mgpl').f(r); }")
    assert want in cell and ("--neg" in cell) == red


def test_margin_cost_filter(page, base_url):
    _margin_pass(page, False)
    _with_cost(page, 1561.25, 1135.45, 1_000_000)
    _board(page, base_url)
    page.locator('.chip[data-j="all"]').click()
    page.locator("#fbtn").click()
    n = {}
    for v in ("", "x10", "l10", "ng10", "p"):
        page.locator("#plf").select_option(v)
        n[v] = len(_codes(page))
    assert n["l10"] == n["ng10"] > 100 and n["x10"] + n["l10"] == n[""] and n["p"] == 0


def test_margin_without_cost_still_works(page, base_url):
    """平均建値がまだ無いデータ（金額の公表前・計算し直す前）でも、今までどおり出る"""
    _margin_pass(page, False)
    buy, hold, box = _open_margin(page, base_url, 1_000_000, 500_000, 110)
    assert buy == "ng" and "平均" not in "".join(box.locator("svg text").all_text_contents()) and page.locator("#chartpop .mgavg").count() == 0


# ───────────── v175：買残と売残を同じ目盛りで重ねる ─────────────
@pytest.mark.parametrize("sell,buy", [([100_000, 300_000, 900_000], [300_000, 300_000, 300_000]), ([0, 0, 5_000], [90_000_000, 80_000_000, 70_000_000])])
def test_margin_lines_share_one_scale(page, base_url, sell, buy):
    """同じ株数は同じ高さ。多いほうが上に来る。売残0や桁違いでも枠からはみ出さない"""
    _margin_pass(page, False)
    days = [int(f"25{m:02d}{d:02d}") for m in range(1, 13) for d in range(1, 29)][-250:]

    def charts(r):
        d = _chart(250)
        d["t"], d["v"], d["c"] = days, [9_000_000] * 250, [1000] * 250
        d["mg"] = [[days[k], a, b] for k, a, b in zip((243, 246, 249), sell, buy)]
        j = r.fetch().json()
        for k in j["charts"]:
            j["charts"][k] = d
        r.fulfill(json=j)
    page.route("**/data/jp_charts.json*", charts)
    _board(page, base_url)
    a = page.locator("#body a[data-code]").first
    a.scroll_into_view_if_needed()
    a.hover()
    page.wait_for_selector("#chartpop .mgv")
    y = page.evaluate("() => ['mglb', 'mgls'].map(c => [...document.querySelectorAll('#chartpop .mgph line.' + c)].flatMap((e, i) => i ? [+e.getAttribute('y2')] : [+e.getAttribute('y1'), +e.getAttribute('y2')]))")
    assert [len(v) for v in y] == [3, 3] and all(20 < q < 76 for v in y for q in v)
    for b, s_, yb, ys in zip(buy, sell, *y):
        assert abs(yb - ys) < .2 if b == s_ else (yb < ys) == (b > s_)


@pytest.mark.parametrize("pb,ps", [(1020, 980), (0, 980), (1020, 0), (1020, 99_999)])
def test_both_margin_cost_lines_on_day_chart(page, base_url, pb, ps):
    """日足に買・売の平均建値の線。無い側・株価の枠から外れる側は、線も見出しも出さない"""
    _margin_pass(page, False)
    days = [int(f"25{m:02d}{d:02d}") for m in range(1, 13) for d in range(1, 29)][-250:]

    def charts(r):
        j = r.fetch().json()
        d = _chart(250)
        d.update(t=days, v=[9_000_000] * 250, o=[1000] * 250, h=[1100] * 250, l=[900] * 250, c=[1000] * 250, mg=[[days[k], 100_000, 200_000, ps, pb] for k in (243, 246, 249)])
        for k in j["charts"]:
            j["charts"][k] = d
        r.fulfill(json=j)
    page.route("**/data/jp_charts.json*", charts)
    _board(page, base_url)
    a = page.locator("#body a[data-code]").first
    a.scroll_into_view_if_needed()
    a.hover()
    page.wait_for_selector("#chartpop .mgv")
    y = page.evaluate("() => ['mgavg', 'mgavs'].map(c => [...document.querySelectorAll('#chartpop line.' + c)].map(e => +e.getAttribute('y2')))")
    txt = "".join(page.locator("#chartpop svg text").all_text_contents())
    assert (len(y[0]) > 0) == ("― 買 1,020" in txt) == (pb > 0)
    assert (len(y[1]) > 0) == ("― 売 980" in txt) == (ps == 980)
    if y[0] and y[1]:
        assert y[0][-1] < y[1][-1]   # 高い値段ほど上


@pytest.mark.parametrize("w", [1440, 820, 390])
def test_margin_numbers_in_one_line(page, base_url, w):
    """買残と売残の数字は同じ行。重ならず、段からはみ出さない。何日分は必ず残る"""
    page.set_viewport_size({"width": w, "height": 900})
    _margin_pass(page, False)
    _with_cost(page, 1561.25, 1135.45, 12_345_600)
    _board(page, base_url)
    page.evaluate("""async () => { const r = data.rows.find(r => r.mg && r.mg.pb); await showPop({dataset: {code: r.code}, href: '#', closest: () => null}, {clientX: 100, clientY: 100}); }""")
    q = page.evaluate("""() => { const t = [...document.querySelectorAll('#chartpop .mgt')], b = t.map(e => e.getBBox()), v = t[0].ownerSVGElement.querySelector('rect').getBBox();
        return {y: t.map(e => e.getAttribute('y')), gap: b[1].x - b[0].x - b[0].width, over: b[1].x + b[1].width - v.x - v.width, t: t.map(e => e.textContent)}; }""")
    assert len(q["y"]) == 2 and q["y"][0] == q["y"][1] and q["gap"] > 6 and q["over"] < 1, q
    assert q["t"][0].startswith("買残") and q["t"][1].startswith("売残") and all("日分" in t for t in q["t"]), q
    if w == 1440:
        assert all("平均" in t for t in q["t"]), q


def test_estimated_cost_before_disclosure(page, base_url):
    """公表前（2026-09-25 より前）の平均建値は、推定として点線で出す。実際の数字がある日は推定を使わず、分割があれば値段を割って今の株数にそろえる"""
    _margin_pass(page, False)
    days = [int(f"26{m:02d}{d:02d}") for m in range(1, 13) for d in range(1, 29)][-250:]

    def charts(r):
        j = r.fetch().json()
        d = _chart(250)
        d.update(t=days, v=[9_000_000] * 250, o=[1000] * 250, h=[1100] * 250, l=[900] * 250, c=[1000] * 250, mg=[[days[k], 100_000, 200_000, 0, 0] for k in (243, 246)] + [[days[249], 100_000, 200_000, 990, 1010]])
        for k in j["charts"]:
            j["charts"][k] = d
        r.fulfill(json=j)
    page.route("**/data/jp_charts.json*", charts)
    page.route("**/data/jp_splits.json*", lambda r: r.fulfill(json={"s": {}}))
    _board(page, base_url)
    q = page.evaluate("""async (days) => {
        const z = days.filter((_, i) => i % 5 === 0 || i > 240).map(t => [t, 50000, 100000]), real = new Set([days[243], days[246]]);
        const a = {r: [[days[243], 1960, 2040], [days[246], 1960, 2040]], e: z.filter(q => q[0] < days[240]).map(q => [q[0], 1920, 2080])};
        const K = await crypto.subtle.generateKey({name: 'AES-GCM', length: 256}, false, ['encrypt', 'decrypt']);
        const enc = async o => { const g = await new Response(new Blob([JSON.stringify(o)]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer(), iv = crypto.getRandomValues(new Uint8Array(12));
            const c = new Uint8Array(await crypto.subtle.encrypt({name: 'AES-GCM', iv}, K, g)); return btoa([...iv, ...c].map(x => String.fromCharCode(x)).join('')); };
        const f0 = window.fetch, tz = await enc(z), ta = await enc(a);
        window.fetch = (u, o) => String(u).includes('/jqm-jp/') ? Promise.resolve(new Response(String(u).includes('/a_') ? ta : tz)) : f0(u, o);
        SPL = Promise.resolve(new Proxy({}, {get: () => [['2026-12-28', 2]]})); JQ.key = K; JQ.state = 'ok';
        const code = data.rows[0].code; await loadCharts('jp'); await showPop({dataset: {code}, href: '#', closest: () => null}, {clientX: 300, clientY: 100});
        const svg = document.querySelector('#chartpop path.mgavge').ownerSVGElement, nums = c => (svg.querySelector('path.' + c).getAttribute('d').match(/[\\d.]+ [\\d.]+/g) || []).map(p => p.split(' ').map(Number));
        return {b: nums('mgavge'), s: nums('mgavse'), real: [...svg.querySelectorAll('line.mgavg')].map(e => [+e.getAttribute('x1'), +e.getAttribute('y1')]), txt: [...svg.querySelectorAll('text')].map(e => e.textContent).join('|')}; }""", days)
    assert len(q["b"]) > 40 and len(q["s"]) > 40
    assert max(p[0] for p in q["b"]) <= q["real"][0][0] + .2, "推定は最初の実際の日まで"
    assert "― 買 1,010" in q["txt"] and "点線＝推定" in q["txt"]
    yb, ys, yr = q["b"][0][1], q["s"][0][1], q["real"][0][1]
    assert yb < yr < ys, "2080÷2=1040 > 1020 > 960（値段が高いほど上）"


def test_no_estimate_without_password(page, base_url):
    """合言葉なしでは、推定は出ない"""
    _margin_pass(page, False)
    _with_cost(page, 1561.25, 1135.45, 100_000)
    _board(page, base_url)
    page.evaluate("""async () => { const r = data.rows.find(r => r.mg && r.mg.pb); await showPop({dataset: {code: r.code}, href: '#', closest: () => null}, {clientX: 300, clientY: 100}); }""")
    assert page.locator("#chartpop .mgavge, #chartpop .mgest").count() == 0


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_margin_sides_have_one_color(page, base_url, theme):
    """買い方・売り方の色は、日足の平均建値の線・見出し・信用の段の線・数字で同じ（v178）。良い・悪いの緑と赤は使わない"""
    _margin_pass(page, False)
    _with_cost(page, 1020, 980, 100_000)
    _board(page, base_url)
    q = page.evaluate("""async th => { document.documentElement.dataset.theme = th; const cs = await loadCharts('jp'), code = data.rows.find(r => cs[r.code] && r.mg && r.mg.pb).code, d = cs[code], n = d.c.length;
        d.c = d.c.map(() => 1000); d.o = d.c; d.h = d.c.map(() => 1100); d.l = d.c.map(() => 900); d.mg = [n - 6, n - 3, n - 1].map(i => [d.t[i], 100000, 300000, 980, 1020]);
        await showPop({dataset: {code}, href: '#', closest: () => null}, {clientX: 300, clientY: 100});
        const col = (s, p) => [...new Set([...document.querySelectorAll('#chartpop ' + s)].map(e => getComputedStyle(e)[p]))], v = k => { const e = document.createElement('i'); e.style.color = `var(${k})`; document.body.append(e); return getComputedStyle(e).color; };
        const t = [...document.querySelectorAll('#chartpop .mgt')].map(e => getComputedStyle(e).fill);
        return {b: [...col('line.mgavg', 'stroke'), ...col('tspan.mgavg', 'fill'), ...col('line.mglb', 'stroke'), t[0]], s: [...col('line.mgavs', 'stroke'), ...col('tspan.mgavs', 'fill'), ...col('line.mgls', 'stroke'), t[1]], mb: v('--mb'), ms: v('--ms'), gr: [v('--good'), v('--neg')]}; }""", theme)
    assert q["b"] == [q["mb"]] * 4 and q["s"] == [q["ms"]] * 4 and q["mb"] != q["ms"]
    assert not {q["mb"], q["ms"]} & set(q["gr"])


def test_margin_zones_are_named(page, base_url):
    """信用の段の背景：避ける＝赤、追い風＝緑、どちらでもない時期は色なし。広い帯には言葉も入り、凡例・見出しと同じ言葉（v179）"""
    _margin_pass(page, True)
    _board(page, base_url)
    q = page.evaluate("""async () => { const cs = await loadCharts('jp'), code = data.rows.find(r => cs[r.code] && r.mg).code, d = cs[code], n = d.t.length;
        d.v = d.t.map(() => 1000000); d.mv = null; d.c = d.t.map(() => 1000); d.mg = [];
        for (let i = 60; i < n; i += 4) d.mg.push([d.t[i], i < 120 ? 1500000 : i < 180 ? 50000 : 150000, 900000]);
        await showPop({dataset: {code}, href: '#', closest: () => null}, {clientX: 300, clientY: 100});
        const b = [...document.querySelectorAll('#chartpop .mgbg')].map(e => [e.getAttribute('fill'), +e.getAttribute('x'), +e.getAttribute('width')]);
        return {b, t: [...document.querySelectorAll('#chartpop .mgbl')].map(e => e.textContent), lg: document.querySelector('#chartpop .mgph').parentElement.textContent, l: [MGVL.ng[0], MGVL.ok[0]]}; }""")
    assert [x[0] for x in q["b"]] == ["var(--neg)", "var(--good)"] and q["t"] == q["l"] == ["避ける", "追い風"]
    assert q["b"][0][1] + q["b"][0][2] < q["b"][1][1], "あいだの「ふつう」の時期は色なし"


# ───────────── v180：後押し点 ─────────────
def _boost(page, up=True, dn=True, dn1=False):
    def f(r):
        j = r.fetch().json()
        j["t"]["up"]["pass"], j["t"]["dn"]["pass"] = up, dn
        j["t"]["dn1"]["pass"] = dn1
        r.fulfill(json=j)
    page.route("**/data/boost.json*", f)


def test_boost_points_definition(page, base_url):
    """定義は src/research_combo2.py の⑤と同じ。信用が「避ける」・買う候補でない・信用の数字が無いときは付けない"""
    _margin_pass(page, True)
    _board(page, base_url)
    got = page.evaluate("""() => { const b = {...data.rows.find(r => r.mg && r.tv > 5), judge: 4, fj: null, cap: null, star: 0, secR3: 0.5, d25: 5, mpA: 3, mpB: 3, close: 100, tv: 100, v20: 1e6};
      const f = (x, sd = 0.25, bd = 2) => { const r = {...b, ...x}, a = av20(r); r.mg = {...b.mg, s: a * sd, b: a * bd, s4: null}; const q = bstP(r); return q && q.p; };
      return [f({}), f({star: 1}), f({secR3: 0.6}), f({}, 0.1, 0.5), f({}, 0.15, 0.4), f({}, 0.3), f({}, 0), f({secR3: 0.39}), f({secR3: 0.4}), f({d25: 15}), f({mpA: 0, mpB: 0}), f({mpA: 0, mpB: 1}),
              f({star: 1, secR3: 0.9}, 0.15), f({secR3: 0.1, d25: 30, mpA: 0, mpB: 0}, 0.5), f({star: 1}, 1), f({star: 1}, 0.2, 5), f({judge: 3}), (() => { const r = {...b, mg: null}; return bstP(r); })()]; }""")
    assert got == [0, 1, 1, 1, 0, -1, -1, -1, 0, -1, -1, 0, 3, -4, None, None, None, None]


@pytest.mark.parametrize("up", [True, False])
def test_boost_button_in_recommend(page, base_url, up):
    """おすすめの「後押し +1以上だけ」。押すと絞れ、覚える。検証で不合格なら、ボタンも色も出ない"""
    _margin_pass(page, True)
    _boost(page, up, up)
    rows = [{"adr": 2.6, "secR3": .5, "d25": 5, "sd": .25, "since": 0}, {"adr": 3, "secR3": .9, "d25": 5, "sd": .25, "since": 0}, {"adr": 4, "secR3": .1, "d25": 20, "sd": .25, "since": 0}, {"star": 1, "adr": 5, "secR3": .5, "d25": 5, "sd": .25, "since": 0}]
    assert _recommend(page, base_url, "jp", rows) == ["T3", "T0", "T1", "T2"]
    page.wait_for_function("() => BST && BST.t")
    memo = page.evaluate("() => data.rows.map(r => { const d = document.createElement('div'); d.innerHTML = supAlert(r); const e = d.querySelector('.bst'); return [e.textContent, e.style.color]; })")
    assert [m[0] for m in memo] == ["後押し 0", "後押し +1", "後押し −2", "後押し +1"]
    assert [m[1] for m in memo] == (["", "var(--good)", "var(--warn)", "var(--good)"] if up else [""] * 4)
    b = page.locator("#bstbtn")
    assert b.count() == int(up)
    if not up:
        return
    assert "2／4" in b.inner_text()
    b.click()
    assert _codes(page) == ["T3", "T1"] and page.locator('#purp [data-rp="sw"]').inner_text() == "スイング 2" and page.locator("#bstbtn").get_attribute("aria-pressed") == "true"
    assert page.evaluate("() => localStorage.getItem('a1bst')") == "1"
    page.locator('#purp [data-rp="lg"]').click()
    assert page.locator("#bstbtn").count() == 0
    page.locator('#purp [data-rp="sw"]').click()
    page.locator("#bstbtn").click()
    assert len(_codes(page)) == 4
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


# ───────────── v186：対数目盛り・時間外 ─────────────
def test_price_axis_is_logarithmic(page, base_url):
    _board(page, base_url)
    got = page.evaluate("""() => { const n = 30, c = Array.from({length: n}, (_, i) => 100 * Math.pow(2, i / 10)), z = {c, o: c, h: c, l: c, v: c.map(() => 1), t: c.map((_, i) => 240101 + i)};
      const e = document.createElement('div'); e.innerHTML = chartSVG({code: 'x'}, z, {dates: 'd'}); const s = e.querySelector('svg'), q = JSON.parse(s.dataset.x).p;
      const mid = [...s.querySelectorAll('rect[stroke]')].map(r => +r.getAttribute('y') + +r.getAttribute('height') / 2);
      const g = [...s.querySelectorAll('line.pgl')].map(l => [+l.nextElementSibling.textContent.replace(/,/g, ''), xhVal(q, +l.getAttribute('y1'))]);
      return {step: mid.slice(1).map((y, i) => mid[i] - y), g, back: xhVal(q, mid[10])}; }""")
    assert max(got["step"]) - min(got["step"]) < 0.01      # 同じ％の上げは同じ高さ
    assert abs(got["back"] / 200 - 1) < 0.01               # 十字の値段も同じ目盛り
    assert 3 <= len(got["g"]) <= 7 and all(abs(a / b - 1) < 0.005 for a, b in got["g"]), got["g"]


def test_axis_ticks_for_any_range(page, base_url):
    _board(page, base_url)
    bad = page.evaluate("""() => { const bad = []; for (const lo of [3.2, 47, 980, 1234, 52000]) for (const k of [1.04, 1.1, 1.3, 1.8, 2.6, 4, 9, 40, 300]) for (const H of [90, 150, 300]) {
      const t = logTicks(lo, lo * k, H, 10), y = v => Math.log(v / lo) / Math.log(k) * H; if (t.length < 2 || t.length > 7 || t.some((v, i) => v < lo || v > lo * k || (i && y(v) - y(t[i - 1]) < 12))) bad.push([lo, k, H, t]); } return bad; }""")
    assert bad == []


def test_us_extended_hours(page, base_url):
    import json
    import time
    st = {"d": "2099-01-05", "s": "pre", "j": "1/5 20:10", "e": time.time() + 3600, "p": {}}
    page.route("**/us_live.json*", lambda r: r.abort())
    page.route("**/us_ext.json*", lambda r: r.fulfill(status=200, headers={"access-control-allow-origin": "*"}, body=json.dumps(st)))
    page.set_viewport_size({"width": 1440, "height": 900})
    _board(page, base_url, "us")
    code = _codes(page)[0]
    st["p"] = {code: [123.4, 5.6]}
    page.reload()
    page.wait_for_selector('th:has-text("時間外")')
    assert "プレ 1/5 20:10" in page.locator('th:has-text("時間外")').first.inner_text()
    assert "+5.6" in page.locator(f'#body tr:has(a[data-code="{code}"])').first.inner_text()
    # 期限を過ぎた・通常取引が始まった → 出さない。日本株には出さない
    assert page.evaluate("() => { const e = EXT.e; EXT.e = 1; const a = extNow(); EXT.e = e; LIVE.us = {d: EXT.d, t: '09:40', p: {}}; const b = extNow(); LIVE.us = null; return [a, b, !!extNow()]; }") == [None, None, True]
    page.goto(base_url + "#jp")
    page.reload()
    page.wait_for_selector("#body a[data-code]")
    page.wait_for_timeout(500)
    assert page.locator('th:has-text("時間外")').count() == 0


def test_pts_link_only_for_japan(page, base_url):
    _open_chart(page, base_url, None)
    a = page.locator("#chartpop .ptsl")
    assert a.get_attribute("href").startswith("https://finance.yahoo.co.jp/quote/") and a.get_attribute("rel") == "noopener"
    assert page.evaluate("() => { const m = mkt; mkt = 'us'; const v = ptsA({code: 'NVDA'}); mkt = m; return v + ptsA({code: '^N225'}); }") == ""


@pytest.mark.parametrize("width", [360, 390])
def test_phone_chart_bar_has_pts_and_fits(browser_phone, base_url, width):
    pg = browser_phone(width)
    pg.goto(base_url + "#jp")
    pg.wait_for_selector("#body a[data-code]")
    pg.locator("#body a[data-code]").first.tap()
    pg.wait_for_selector("#chartpop .tbar .ptsl")
    r = pg.evaluate("() => { const b = document.querySelector('#chartpop .tbar'), k = [...b.children].map(e => e.getBoundingClientRect()); return [b.scrollWidth - b.clientWidth, Math.max(...k.map(x => x.right)), Math.max(...k.map(x => x.height)), k.every((x, i) => !i || k[i - 1].right <= x.left + .5)]; }")
    assert r[0] <= 1 and r[1] <= width and r[2] < 45 and r[3], r


def test_lines_stay_inside_the_price_pane(page, base_url):
    _board(page, base_url)
    ok = page.evaluate("""() => { const n = 60, c = Array.from({length: n}, () => 1000), b = c.map((_, i) => 50 + i), z = {c, o: c, h: c.map(v => v * 1.1), l: c.map(v => v / 1.1), v: c, b, t: c.map((_, i) => 240101 + i)};
      const e = document.createElement('div'); e.innerHTML = chartSVG({code: 'x'}, z, {dates: 'd'}); const p = e.querySelector('polyline[stroke-width="2"]'), g = p.closest('g[clip-path]');
      return !!g && !!e.querySelector(g.getAttribute('clip-path').slice(4, -1)); }""")
    assert ok


@pytest.mark.parametrize("width", [1440, 390])
def test_my_setting_sits_next_to_recommendations(page, base_url, width):
    """My setting（自分の条件）は、おすすめと同じ行の右（スマホは次の行）。10個保存してもはみ出さない"""
    page.add_init_script("""localStorage.setItem('a1my', JSON.stringify({jp: [...Array(10)].map((_, i) => '高値の近くで強い' + i).map(n => ({n, b: 'pos', v: {}, p: [], k: 'judge', d: -1})), us: []}))""")
    page.set_viewport_size({"width": width, "height": 844})
    _board(page, base_url)
    assert page.locator("#counts [data-j^=my]").count() == 0 and page.locator("#purp .myg [data-j^=my]").count() == 10
    a, b = page.locator('#purp [data-rp="sc"]').bounding_box(), page.locator("#purp .myg .pl").bounding_box()
    assert (abs(a["y"] + a["height"] / 2 - b["y"] - b["height"] / 2) < 4 and b["x"] > a["x"]) if width == 1440 else b["y"] > a["y"] + a["height"] - 1
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


def test_monthly_filters_can_be_combined_with_or(page, base_url):
    """月足パラボリックと月足雲：既定は「かつ」、選べば「または」。片方だけのときは「または」でも普通に絞る。保存もできる"""
    _recommend(page, base_url, "jp", [{"mpA": 2, "mpB": 2, "mpC": 2, "mCloud": 2, "mcN": 2}, {"mpA": 2, "mpB": 2, "mpC": 2, "mCloud": 0, "mcN": 2}, {"mpA": 0, "mpB": 0, "mpC": 0, "mCloud": 2, "mcN": 3}, {"mpA": 0, "mpB": 0, "mpC": 0, "mCloud": 1, "mcN": 1}])
    page.locator('.chip[data-j="pos"]').click()
    page.locator("#fbtn").click()
    page.locator("#mmf").select_option("or")
    assert len(_codes(page)) == 4 and page.locator("#fact").is_hidden()      # 何も選んでいなければ効かない
    page.locator("#mpf").select_option("u13")
    assert sorted(_codes(page)) == ["T0", "T1"] and "月足の2つ" not in page.locator("#fact").inner_text()
    page.locator("#mcf").select_option("u13")
    assert sorted(_codes(page)) == ["T0", "T1", "T2"]
    assert "月足の2つ：どちらか（または）×" in page.locator("#fact button").all_inner_texts()
    page.locator("#myadd").click()
    page.locator("#myb").select_option("pos")
    page.locator("#mysv").click()
    page.locator('.chip[data-j="pos"]').click()
    page.locator('#fact [data-fx="mmf"]').click()                           # 外すと「かつ」に戻る
    assert _codes(page) == ["T0"]
    page.locator('#fact [data-fx="*"]').click()
    assert len(_codes(page)) == 4 and page.locator("#mmf").input_value() == ""
    page.locator('.chip[data-j="my0"]').click()
    assert sorted(_codes(page)) == ["T0", "T1", "T2"] and page.locator("#mmf").input_value() == "or"


def test_chart_titles_say_logarithmic(page, base_url):
    _open_chart(page, base_url, None)
    page.wait_for_selector("#chartpop .lgt", state="attached")
    assert any(t.startswith("日足 1年 対数") for t in page.locator("#chartpop .dayw text").all_text_contents())
    ov = page.evaluate("""() => { const b = [...document.querySelectorAll('#chartpop .dayw text')].map(e => [e.textContent, e.getBoundingClientRect()]), t = b.find(x => x[0].startsWith('日足')), c = b.find(x => x[0].startsWith('信用の平均')); return c ? c[1].left - t[1].right : 1; }""")
    assert ov > 0


def test_new_version_notice(page, base_url):
    """開いたままの画面に、新しい版が出たことを知らせる。同じ版・古い版では出さない"""
    _board(page, base_url)
    now = int(page.locator('meta[name="a1-version"]').get_attribute("content"))
    for v, shown in ((now, False), (now - 1, False), (now + 1, True)):
        page.unroute_all()
        body = f'<meta name="a1-version" content="{v}">'
        page.route(base_url, lambda r: r.fulfill(status=200, content_type="text/html", body=body))
        page.evaluate("async () => { VT = 0; await verChk(); }")
        assert page.locator("#newv").is_visible() == shown
    page.unroute_all()
    page.locator("#newv").click()
    page.wait_for_selector("#body a[data-code]")
    page.wait_for_function("() => document.getElementById('newv').hidden")


@pytest.mark.parametrize("m", ["jp", "us"])
def test_momentum_pullback_preset(page, base_url, m):
    """押し目（Momentum Pullback）：run.py の mpb が付いた銘柄だけ。有利とは書かない。My setting の範囲にも選べる"""
    _recommend(page, base_url, m, [{"mpb": 1, "tv": 5}, {"tv": 50}, {"mpb": 1, "tv": 90, "judge": 0}, {"mpb": 1, "mcap": 299 if m == "jp" else 3}])
    want = ["T2", "T0"] if m == "jp" else ["T2", "T3", "T0"]
    got = _purpose(page, "pb")
    assert sorted(got) == sorted(want) and got[0] in ("T2", "T3")
    t = page.locator("#recbar").inner_text()
    assert "oratnek" in t and "有利とは確かめられていません" in t and "スイング用" in t
    page.locator("#myadd").click()
    assert page.locator("#myb").input_value() == "r-pb"


def test_short_position_caution_needs_password(page, base_url):
    """空売り残高の注意（v191）：合言葉なしでは出ない。開くと4%以上だけに印が付き、絞り込みもでき、閉じると消える"""
    v = [[-2.8, 41]] * 4
    page.route("**/data/short_verdict.json*", lambda r: r.fulfill(json={"asof": "2026-12-30", "cut": 4, "pass": True, "u60": v, "all60": [-2.8, -2.9, -2.7, -2.4], "a1": {"w": [[1.0, 48, 900]] * 4, "ex": [[2.6, 54, 9000]] * 4}, "rec": {}}))
    _board(page, base_url)
    assert page.locator("#body .ssw").count() == 0
    q = page.evaluate("""async () => { const L = [...document.querySelectorAll('#body a[data-code]')].map(a => a.dataset.code), T = data.rows.filter(r => L.includes(String(r.code)) && r.tv >= 1).map(r => String(r.code));
        ssvLoad(); await new Promise(o => setTimeout(o, 300)); JQ.state = 'ok'; JQ.key = {}; SS = {d: '2026-12-29', s: {[T[0]]: [5.3, 3, 4.1], [T[1]]: [3.9, 2, 3]}}; render();
        const m = [...document.querySelectorAll('#body .ssw')], o = {n: m.length, t: m[0].textContent, tip: m[0].title, row: m[0].closest('tr').querySelector('a[data-code]').dataset.code, want: T[0]};
        const e = document.getElementById('ssf'); o.opts = e.options.length; e.value = 'w'; render(); o.only = [...document.querySelectorAll('#body a[data-code]')].map(a => a.dataset.code);
        e.value = 'xw'; render(); o.ex = [...document.querySelectorAll('#body a[data-code]')].map(a => a.dataset.code).includes(T[0]); e.value = ''; render();
        document.getElementById('jqbtn').onclick(); o.after = document.querySelectorAll('#body .ssw').length; o.lock = e.options.length; return o; }""")
    assert q["n"] == 1 and q["t"] == "空売り残高 5.3%" and q["row"] == q["want"]
    assert "3社分" in q["tip"] and "undefined" not in q["tip"] and "NaN" not in q["tip"]
    assert q["opts"] == 3 and set(q["only"]) == {q["want"]} and not q["ex"]
    assert q["after"] == 0 and q["lock"] == 1

# ───────────── v192：朝の型・上がりすぎ・相場全体の急落 ─────────────
ASA_ROWS = [{"asa": "A", "tv": 20, "judge": 0}, {"asa": "BC", "tv": 300, "judge": 0}, {"asa": None, "tv": 900}, {"asa": "D", "tv": 50, "d25": 76}]


@pytest.mark.parametrize("width", [1280, 390])
def test_morning_types_chip(page, base_url, width):
    """「朝の型」を押すと、型が付いた銘柄だけ。売買代金の大きい順。型で絞れ、有利とは書かず、色も付けない"""
    page.set_viewport_size({"width": width, "height": 844})
    _recommend(page, base_url, "jp", ASA_ROWS)
    assert page.locator("#asabar").is_hidden() and page.locator("#asachip").inner_text() == "朝の型 3"
    page.locator("#asachip").click()
    assert _codes(page) == ["T1", "T3", "T0"]
    assert page.locator("#asabar button").all_inner_texts() == ["すべて 3", "連想 1", "方向待ち 1", "節目 1", "投げ 1", "連れ安 0"]
    assert all(not e.get_attribute("style") for e in page.locator("#body .ast").all())
    page.locator('#asabar [data-as="B"]').click()
    t = page.locator("#asabar").inner_text()
    assert _codes(page) == ["T1"] and "有利とは確かめられていません" in t and "はっきり不利" in t and "見送る" in t
    assert page.locator("#body .ast").inner_text() == "朝：方向待ち・節目"
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    page.locator('.chip[data-j="pos"]').click()
    assert page.locator("#asabar").is_hidden()


def test_morning_types_filter_and_market(page, base_url):
    """絞り込みでも選べて My setting に入る。米国株には出ない"""
    _recommend(page, base_url, "jp", ASA_ROWS)
    page.evaluate("() => { sel = 'all'; const e = document.getElementById('asf'); e.value = 'C'; render(); }")
    assert _codes(page) == ["T1"]
    assert page.evaluate("() => MYF.includes('asf') && myTake().v.asf") == "C"
    page.evaluate("() => { document.getElementById('asf').value = 'any'; render(); }")
    assert sorted(_codes(page)) == ["T0", "T1", "T3"]
    page.evaluate("() => { document.getElementById('asf').value = ''; document.getElementById('dvf').value = 'l50'; render(); }")
    assert sorted(_codes(page)) == ["T0", "T1", "T2"]
    page.evaluate("() => { document.getElementById('dvf').value = ''; render(); }")
    page.locator("#asachip").click()
    page.get_by_role("button", name="米国株", exact=True).click()
    page.wait_for_function("() => /S&P500/.test(document.querySelector('#status').innerText)", timeout=60_000)
    assert page.locator("#asachip").count() == 0 and page.locator("#asabar").is_hidden() and page.locator("#crwarn").is_hidden()


def test_overheated_caution(page, base_url):
    _recommend(page, base_url, "jp", [{"d25": 76.2, "since": 3}, {"d25": 49.9}, {"d25": 80, "tv": 0.5}])
    page.locator('.chip[data-j="pos"]').click()
    m = page.locator("#body .hox")
    assert m.count() == 1 and m.inner_text() == "上がりすぎ ＋76%" and "warn" in m.get_attribute("style")


@pytest.mark.parametrize("d25,hit,last,text,cls", [
    (-0.8, False, {"d": "2026-11-06", "n": 35, "r": 5.4}, "前回 11/6：35/60営業日目・+5.4%", ""), (-8.4, False, None, "もうすぐ", "near"),
    (-12.0, True, {"d": "2026-12-30", "n": 0, "r": None}, "12勝4敗", "hit"), (-12.0, True, {"d": "2026-12-21", "n": 7, "r": 1.0}, "12/21 から続いている", "hit"),
    (2.06, False, {"d": "2026-01-06", "n": 61, "r": 9.0}, "25日線から +2.1%", "")])
def test_crash_notice(page, base_url, d25, hit, last, text, cls):
    """相場全体の急落：ふだんは1行。近づくと「もうすぐ」、条件を満たした日だけ買いの知らせ"""
    page.set_viewport_size({"width": 390, "height": 844})
    _board(page, base_url)
    page.evaluate("c => { data.crash = c; render(); }", {"date": "2026-12-30", "close": 57000, "d25": d25, "hit": hit, "need": 54321.4, **({"last": last} if last else {})})
    w = page.locator("#crwarn")
    t = w.inner_text()
    assert w.is_visible() and text in t and (w.get_attribute("class") or "") == cls
    assert ("54,321円以下" in t) == (not hit) and not re.search("NaN|null|undefined", t) and "61/60" not in t
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    page.evaluate("() => { delete data.crash; render(); }")
    assert w.is_hidden()


def test_breakout_price_is_not_hidden_by_chart_title(page, base_url):
    # v197：高値抜け・指値の線が上の端に近いと、値段が「日足 1年」の題の下に隠れていた
    _board(page, base_url, "jp")
    n, bad = page.evaluate("""async () => { const cs = (await (await fetch('data/jp_charts.json')).json()).charts, bad = []; let n = 0;
      for (const r of [...ALLR.values()].filter(r => cs[r.code] && (r.judge === 1 || r.judge === 2)).slice(0, 60)) {
        await showPop({dataset: {code: r.code}, href: '#', closest: () => null}, {clientX: 100, clientY: 60});
        const t = [...document.querySelectorAll('#chartpop .dayw svg text')], h = t.filter(e => e.classList.contains('hll')).map(e => e.getBoundingClientRect()), d = t.find(e => e.textContent.startsWith('日足')).getBoundingClientRect();
        for (const a of h) { n++; if (Math.min(a.right, d.right) - Math.max(a.left, d.left) > 2 && Math.min(a.bottom, d.bottom) - Math.max(a.top, d.top) > 4) bad.push(r.code); } }
      return [n, bad]; }""")
    assert n > 0 and bad == []
