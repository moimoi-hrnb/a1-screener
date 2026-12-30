"""空売り残高の合計（0.5%以上の報告の合計、発行済み株式数に対する％）を、サイトで使う形にする（v191）。
元は JPX の無料の公開ファイル（src/jpx_free.py がためたもの）。JPX の規約で再配布できないので、合言葉（信用残の過去10年と同じ）で暗号化し、
ブランチ jpx-free の ss.txt に置く。サイトは合言葉を開いた人のブラウザの中でだけ読む。平文・ログ・docs/ に銘柄ごとの数字を出さない。
足し方は検証 src/research_jq.py の shorts() と同じ（片方だけ変えない）：報告者ごとに最後の報告を使い、0.5%未満になったら0、250営業日動きが無いものは外す
形：{"d": 公表日, "s": {銘柄コード: [合計％, 報告者の数, 20営業日前の合計％（履歴が足りない間は null）]}}"""
from __future__ import annotations

import base64
import gzip
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALT = b"a1-screener-taisyaku-v1"
LIFE, BACK = 250, 20


def rows(R):
    """JPX の Excel の行 → [(計算日, コード, 報告者, 割合％)]"""
    out = []
    for r in R:
        if len(r) < 12 or str(r[1])[:2] != "20" or r[2] is None:
            continue
        try:
            v = float(r[10])
        except (TypeError, ValueError):
            continue
        out.append((str(r[1])[:10], str(r[2]).split(".")[0][:4], "|".join(str(r[i] or "").strip() for i in (5, 7, 9)), v))
    return out


def total(D, at):
    """D {公表日: 行}、at：日の番号 → {コード: [合計, 人数]}"""
    days, last = sorted(D), {}
    for i, d in enumerate(days[:at + 1]):
        for _, c, w, v in sorted(rows(D[d]), key=lambda q: q[0]):
            last[(c, w)] = (i, v)
    mx = max((v for _, v in last.values()), default=0)
    k = 100 if mx < 1.5 else 1     # 割合（0.005）で入っているときは％に
    out = {}
    for (c, _), (i, v) in last.items():
        if v * k >= .5 - 1e-9 and at - i < LIFE:
            t = out.setdefault(c, [0.0, 0])
            t[0] += v * k
            t[1] += 1
    return out


def make(D):
    n = len(D) - 1
    a, b = total(D, n), total(D, n - BACK) if n - BACK >= LIFE - 1 else None   # 履歴が足りない間は、前の合計は出さない（少なく出るため）
    return {"d": sorted(D)[-1], "s": {c: [round(t, 2), k, None if b is None else round(b.get(c, [0])[0], 2)] for c, (t, k) in sorted(a.items())}}


def enc(obj, pw):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=SALT, iterations=200_000).derive(pw.encode("utf-8"))
    iv = os.urandom(12)
    return base64.b64encode(iv + AESGCM(key).encrypt(iv, gzip.compress(json.dumps(obj, separators=(",", ":")).encode("utf-8")), None)).decode("ascii")


if __name__ == "__main__":
    D = json.load(gzip.open(os.path.join(ROOT, "build", "jpxfree", "short_pos.json.gz"), "rt", encoding="utf-8"))
    o = make(D)
    if len(o["s"]) < 200:
        sys.exit(f"銘柄が少なすぎる {len(o['s'])}")
    open(sys.argv[1], "w").write(enc(o, os.environ["TAISYAKU_PASS"]))
    print("short_pub", o["d"], "銘柄", len(o["s"]), "4%以上", sum(v[0] >= 4 for v in o["s"].values()))
