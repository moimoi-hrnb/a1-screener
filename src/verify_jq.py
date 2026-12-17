"""v149：信用残（J-Quants・過去10年）を本物の合言葉で確かめる（Actions の Secrets の TAISYAKU_PASS を使う）。
このリポジトリは公開なので、ログには件数・日付の範囲・成否だけを出し、残高の数字は出さない。

1. jqm-jp の 7203.txt など数銘柄を復号し、形（[日付, 売残, 買残] の並び）・件数・期間を確かめる
2. 生データの控え（_raw.txt）を復号し、日数を確かめる（キャッシュが消えたときに戻せるか）
3. 公開サイトを Playwright で開き、合言葉を入れて「🔓」になるか、7203 の信用残の段が J-Quants の過去分で描かれるか
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jquants_margin import _aes  # noqa: E402

SITE = os.environ.get("SITE", "https://moimoi-hrnb.github.io/a1-screener/")
ok_all = True


def check(name, cond, info=""):
    global ok_all
    print(("OK " if cond else "NG ") + name + (f"：{info}" if info else ""), flush=True)
    ok_all &= bool(cond)


def dec(A, txt):
    b = base64.b64decode(txt)
    pt = A.decrypt(b[:12], b[12:], None)
    try:
        pt = gzip.decompress(pt)
    except OSError:
        pass
    return json.loads(pt)


def main():
    A = _aes()
    check("合言葉（TAISYAKU_PASS）がある", A is not None)
    if not A:
        sys.exit(1)
    subprocess.run(["git", "fetch", "-q", "origin", "jqm-jp"], check=True)
    files = subprocess.run(["git", "ls-tree", "--name-only", "origin/jqm-jp"], capture_output=True, text=True).stdout.split()
    codes = [f[:-4] for f in files if re.fullmatch(r"\d{4}\.txt", f)]
    check("銘柄のファイルの数", len(codes) > 3000, f"{len(codes)}銘柄")
    for c in ["7203", "6758", "9984", "8306", codes[len(codes) // 2]]:
        if c not in codes:
            check(f"{c} のファイル", False, "無い")
            continue
        txt = subprocess.run(["git", "show", f"origin/jqm-jp:{c}.txt"], capture_output=True, text=True).stdout
        try:
            z = dec(A, txt)
        except Exception as e:  # noqa: BLE001
            check(f"{c} の復号", False, type(e).__name__)
            continue
        pts = z if isinstance(z, list) else z.get("d") or z.get("w") or []
        shape = all(isinstance(p, list) and len(p) >= 3 and re.fullmatch(r"\d{6}", str(p[0])) for p in pts[:50])
        ds = sorted(str(p[0]) for p in pts)
        check(f"{c} の復号と形", shape and len(pts) > 300, f"{len(pts)}件・20{ds[0][:2]}/{ds[0][2:4]}〜20{ds[-1][:2]}/{ds[-1][2:4]}" if ds else "0件")
    for k in ("_ix_topix", "_ix_n225"):   # v151：指数の信用残（構成銘柄の合計）
        if f"{k}.txt" not in files:
            check(f"{k} がある", False)
            continue
        z = dec(A, subprocess.run(["git", "show", f"origin/jqm-jp:{k}.txt"], capture_output=True, text=True).stdout)
        ds = sorted(str(p[0]) for p in z)
        check(f"{k} の復号と形", len(z) > 300 and all(len(p) == 3 for p in z), f"{len(z)}件・20{ds[0][:2]}/{ds[0][2:4]}〜20{ds[-1][:2]}/{ds[-1][2:4]}")
    if "_raw.txt" in files:
        txt = subprocess.run(["git", "show", "origin/jqm-jp:_raw.txt"], capture_output=True, text=True).stdout
        try:
            js = dec(A, txt)
            ks = sorted(js)
            check("生データの控え（_raw.txt）", len(ks) > 500, f"{len(ks)}日・{ks[0]}〜{ks[-1]}")
        except Exception as e:  # noqa: BLE001
            check("生データの控え（_raw.txt）の復号", False, type(e).__name__)
    else:
        check("生データの控え（_raw.txt）がある", False)

    # 3. 公開サイト
    from playwright.sync_api import sync_playwright
    pw = os.environ["TAISYAKU_PASS"]
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1440, "height": 1000})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)[:120]))
        pg.goto(SITE + "#jp", wait_until="networkidle")
        pg.wait_for_timeout(3000)
        pg.click("#jqbtn")
        pg.fill("#jqpw", pw)
        pg.click("#jqok")
        pg.wait_for_timeout(4000)
        st = pg.evaluate("JQ.state")
        check("サイトで合言葉を入れると開く", st == "ok", f"状態 {st}・ボタン「{pg.inner_text('#jqbtn')}」")
        r = pg.evaluate("""async()=>{
          document.querySelectorAll('.chip').forEach(c=>{if(c.dataset.j==='all') c.click();});
          const q=document.getElementById('q')||document.querySelector('input[type=search]'); if(q){q.value='7203'; q.dispatchEvent(new Event('input'));}
          await new Promise(r=>setTimeout(r,1500));
          const a=document.querySelector('a[data-code="7203"]'); if(!a) return {err:'行が無い'};
          await showPop(a,{}); await new Promise(r=>setTimeout(r,6000));
          const p=document.querySelector('.mgph'); if(!p) return {err:'信用残の段が無い'};
          const t=p.innerText, m=t.match(/(\\d+)日分（(\\d{4})\\/(\\d+)\\/(\\d+)〜）/);
          return {jq:t.includes('J-Quants'), n:m?+m[1]:null, from:m?m[2]+'/'+m[3]:null, dots:p.querySelectorAll('circle').length, bg:p.querySelectorAll('rect[fill-opacity]').length};
        }""")
        check("7203 の信用残の段が J-Quants の過去分で描かれる", r.get("jq") and (r.get("n") or 0) >= 40,
              f"{r.get('n')}点・{r.get('from')}〜・点 {r.get('dots')}・背景 {r.get('bg')}" if "err" not in r else r["err"])
        check("サイトのスクリプトのエラー", not errs, "; ".join(errs))
        b.close()
    print("ALL OK" if ok_all else "SOME NG", flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
