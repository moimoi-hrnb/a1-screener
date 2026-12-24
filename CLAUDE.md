# A1 スクリーナー（A1 判定ボード）

TradingView の Pine「A1」と同じ判定を Python で再現し、日本株・米国株の一覧を Web サイトに出す。
計算も公開も GitHub Actions が行い、サイトは `docs/` の静的ファイルだけで動く。

## 構成（WHAT）
- `src/run.py` … 計算の入口。`docs/data/<市場>.json` を書く。判定の式は `src/a1calc.py`
- `docs/data/<市場>_map.json` … 「地図」のデータ（業種・テーマの強さ×資金の向き、13週分）。`run.py` の `map_data` が書く。根拠は `research/map_summary.md`
- `src/need_update.py` … 定期実行のとき、更新が必要な市場だけを選ぶ
- `docs/index.html` … サイト本体（1ファイル）。`docs/data/` はサイトが読むデータ
- `src/themes_*.py`・`margin_*.py`・`edinet_*.py`・`live.py` … テーマ、信用残、大量保有報告書、場中の値段の取り込み
- `src/research_*.py` と `research/` … 検証のスクリプトと結果。結論は `research/*.md` を読む
- `tests/e2e/` … サイトの画面テスト
- `.github/workflows/update.yml` … 毎日の更新。`e2e.yml` … 更新後の画面の確認

## 理由（WHY）
- 判定は Pine と同じ式・同じ順番に保つ。片方だけ変えるとチャートとサイトで判定が食い違う。
- 数字や並び順の根拠は `research/` の検証結果にある。変える前に該当する md を読む。
- 信用残の過去分（J-Quants）と日証金のデータは、規約で公開できないため暗号化して置いている。平文で `docs/` やコミットに入れない。

## 検証（HOW）
- 初回の準備：`python3 -m venv .venv-e2e && .venv-e2e/bin/pip install "playwright>=1.48" pytest && .venv-e2e/bin/python -m playwright install chromium`
- 画面を変えたら `python -m pytest tests/e2e -q` を通す（手元では `.venv-e2e/bin/python` を使う）。
- 公開前に web-release-check を通す。
- 計算を動かす：`pip install -r requirements.txt` のあと `python src/run.py jp`（または `us`）。株価をネットから取り、`docs/data/` を書き換える。

## 注意
- `docs/data/`・`data/`・`research/` は Actions が自動でコミットする。手で直さない。作業の前に `git pull` する。
- `main` に `src/` や `.github/workflows/` の変更が入ると、更新（update）が走る。対象外は `update.yml` の `paths` にある。
- `main` に入った変更は公開サイトに出る。PR を作り、マージはユーザーが決める。
- API キーは GitHub の Secrets に置く。コードやログに出さない。
