# A1 スクリーナー（A1 判定ボード）

TradingView の Pine「A1」と同じ判定を Python で再現し、日本株・米国株の一覧を Web サイトに出す。
計算も公開も GitHub Actions が行い、サイトは `docs/` の静的ファイルだけで動く。

## 構成（WHAT）
- `src/run.py` … 計算の入口。`docs/data/<市場>.json` を書く。判定の式は `src/a1calc.py`
- `docs/data/<市場>_map.json` … 「地図」のデータ（業種・テーマの強さ×資金の向き、13週分）。`run.py` の `map_data` が書く。根拠は `research/map_summary.md`
- `src/b24.py` … チャートの出来高の段。TradingView の Pine「B24」と同じ式（片方だけ変えない）。`run.py` の `chart_data` が使う
- `src/research_margin6.py` … 信用の判定（追い風・避ける・手放し）の検証。毎月動き、`docs/data/margin_verdict.json` を書く。定義は `docs/index.html` の `mgV` と同じにする（片方だけ変えない）
- 信用の判定は、検証で合格（pass）したものだけを使う（いまは「避ける」と「追い風」。追い風＝売残0.1〜0.2日分 × 買残0.5〜5日分は `src/research_margin7.py` が 2016–20年だけで選び、2021–26年で確かめた。結果は `research/margin7_eval.md`）。チャート・判定のメモ・列・絞り込み（`mvf`）・おすすめ・お気に入りの知らせは、すべて `mgV` と `mgOn` を使い、言葉は `MGVL` の1つにそろえる。別の言い方を足さない
- `src/splits.py` … 日本株の株式分割の一覧（`docs/data/jp_splits.json`）。信用残は申込日の株数なので、分割後の出来高と比べる前に今の株数へ直す（検証は `research_margin3.load_adj`、サイトのデータは `run.py`、過去10年分は `index.html` の `spAdj`）
- 信用の平均建値（v174）… JPX の信用残の「金額」÷株数。`margin_fetch.parse` が読み、`data/margin_*_jp.json` の5・6番目（売り・買い）に入る。検証は `src/research_cost.py`（`research/cost_eval.md`、毎月）。含み損は株価が弱いことでほとんど説明できるので、判定・おすすめには使わず、数字を見せるだけ（「避ける」×含み損10%以上だけ赤）
- 平均建値の線（買・売、v176）と買残・売残の重ね（v175）は見せるだけ。平均建値の上下・上抜け、買残と売残の交差は、10年の検証で買い・売りの合図にならなかった（`research/cost2_eval.md`・`research/cross_eval.md`）。判定・おすすめに足さない
- 平均建値の過去分（v177）… 銘柄別の「金額」は 2026-09-25 申込分より前はどこにも無い（JPX・J-Quants・有料データとも。`research/margin/cost_probe.md`）。9/25〜12/25 は J-Quants の実際の数字、その前は推定（`src/cost_est.py`、決め方は `research/cost_prm.json`、精度は `research/cost3_eval.md`）。どちらも暗号化して jqm-jp の `a_コード.txt` に置き、合言葉で開いたときだけ線を出す。推定は点線にし、実際の数字と混ぜない
- 後押し点（v180）… 買う候補の成績を良くする要素・悪くする要素の足し引き。定義は `index.html` の `bstP` と `src/research_combo2.py` の⑤で同じにする（片方だけ変えない）。毎月 `docs/data/boost.json` を作り直す。総当たりの結果は `research/combo_eval.md`（赤「避ける」の中で成績を良くする要素は見つからなかった）。テーマは構成銘柄が今のものなので、要素に使わない
- `src/research_pick.py` … 「おすすめ」ボタンの条件と順番の検証。結果は `research/pick_summary.md`。条件と順番は `docs/index.html` の `recNo`・`recCmp` と同じにする（片方だけ変えない）
- `src/research_presets.py` … 目的別のおすすめ（スキャルピング・デイトレ・中期・長期）の検証。結果は `research/presets_summary.md`。条件と順番は `docs/index.html` の `PS` と同じにする（片方だけ変えない）
- 目的別のおすすめの見直し（v181）… `src/research_presets2.py`（`research/presets2_eval.md`）。信用の追い風・後押し点・強い業種は、デイトレ・中期・長期では合格しなかったので条件に足さない。スイング（日本株）だけ「後押し点が0以上」を足す（`boost.json` の `dn1` が合格のあいだだけ。`recNo`）。中期・長期は ADR 0.6%未満（買収で値段が止まった銘柄）を外す（`pMv`）
- IPO base（v183）… 上場後はじめてのベース。式は `src/ipo.py` の1か所だけ（サイトの `run.py` と検証 `src/research_ipo.py` が同じものを使う）。結果は `research/ipo_eval.md`：日本株は上抜けの成績が良く、米国株は差が無かった。だから緑は日本株だけ。`index.html` の `ipBar` の数字を変えるときは、先に検証を動かす
- VCS（v185）… 高いほど縮んでいる。高さだけ・下がっただけでは成績に差が無い。日本株で、縮み（70以上）のあと上昇トレンドの中で10日高値を終値で超えた日だけ良かった（`research/vcs_eval.md`）。式は `src/vcsb.py` の1か所だけ（`run.py` と `src/research_vcs.py` が使う）。米国株は差が無いので出さない
- VCS の絞り込み・列・並べ替えは、今日の値（`vcs`）で行う（v193）。直近10日の最大（`vcs10`）は列の小さい数字だけ。使っている絞り込みの数字の列は、ふだんの表にも出す（`FCK`）。絞り込みを足したら `tests/e2e` の `FILTERS` に、画面の式とは別に書いた答えを足す
- 安値の切り上げ（v194）… 山谷と切り上げの式は `src/hl.py` の1か所だけ（`run.py` の `hl`・チャートの HL/LL・検証 `src/research_hl.py` が使う。TradingView の Liquidity Pools と同じ）。結果は `research/hl_eval.md`：これだけでは日米とも差が無い。日本株で効くのは「上昇トレンド（`ut`、式は `src/vcsb.py`）× VCS 80以上」で、安値切り上げ・月足を足しても変わらない。上昇トレンドの外では3つそろっても弱い。米国株は2020年から逆に弱い。だから切り上げは選べるだけにし、有利と書かない・判定やおすすめに使わない
- 第何波か（v196）… 波の番号の式は `src/hl.py` の `number`・`waves`・`marks` の1か所だけ（`run.py` の `wv`・チャートの数字・検証 `src/research_wave.py` が使う。TradingView の Liquidity Pools の (0)(1)(2)(3) と同じ。片方だけ変えない）。結果は `research/wave_eval.md`：番号だけでは日米とも差が無く、第3波だけが良いわけではない。日本株で「上昇トレンド × 前の高値を超えた日に買い × 谷割れで損切り」のときだけ第3波が第5波より良い（+0.72%、2020年からも同じ）。第7波以降との差は確かとは言えず、「いちばん良い」の合格には届かない。だから選べるだけにし、有利と書かない・判定やおすすめや後押し点に使わない
- 乖離率の「行きすぎ」の決め方（検証だけ）… `src/research_dev.py`（`research/dev_eval.md`）。日本株は25日線から+15%以上の固定の％がいちばん効き、2σ・その銘柄の過去の上位90% は弱い。米国株は+15%以上が逆に良い。TradingView の B28_MA Deviation [Light] の色の根拠なので、変えるときは先に検証を動かす
- 出来高の50日平均の向き（検証だけ）… `src/research_volslope.py`（`research/volslope_eval.md`）。「平均が上向き＝参加者が増えて伸び続ける」は、日本株では成り立たない：上向きとヨコヨコ・下向きの差は無く、急な上向き（20営業日で+50%以上）は逆に弱い（上昇トレンドで20日高値を超えた日から60営業日後、勢いをそろえてもヨコヨコより −1.7%・t−5.1。2015年から強く、2014年までは小さい）。米国株は急な上向きがやや良いが、合格には届かない。有利と書かない・判定やおすすめに使わない
- 大きい出来高とポケットピボットの偏り（検証だけ。サイトには出さない）… `src/research_volbal.py`・`src/research_volbal2.py`（`research/volbal_eval.md`・`volbal2_eval.md`）。青と紫の回数の偏り、大商いの日の高値・安値、静かな押し目は、日米とも有利にならない。日本株で、多い出来高が買いに偏りすぎた銘柄（50日の合計が15以上）だけ、その後が弱い（60営業日後 −1.6%、2023年以降 −2.9%）。TradingView の B24 の背景（買い優勢・売り優勢・買われすぎ）の根拠で、式は `research_volbal2.py` の `parts` と同じ（片方だけ変えない）。買い優勢・売り優勢は事実の表示だけで、有利と書かない
- A1 の合図の日に「買われすぎ」が重なったとき（検証だけ）… `src/research_hot_a1.py`（`research/hot_a1_eval.md`）。2008〜26年では紫の合図のほうが悪い（★本命 −3.8%・t−3.5）が、合格には届かず、2023年からは差が無い（★ +0.1%）。−8%以下の損になる割合はどの期間も多い（★ 47% 対 23%、2023年から 37% 対 21%）。だから注意の表示だけで、判定・おすすめ・後押し点に使わない
- B24 の背景は v22 で変えたが、サイトの `src/b24.py` と `docs/index.html` の `vthin` は前の「細り」のまま（2027-01-01。そろえるかはユーザーに確認中）
- 「合図の日」の列は「すべての列」だけに出す（v194、ユーザーの希望）。チャートの題には出す
- 押し目（v190）… おすすめの6つ目。oratnek さんの公開の条件「Momentum Pullback」の再現。式は `src/mompb.py` の1か所だけ（`run.py` の `mpb` と検証 `src/research_mpb.py` が使う）。RS は「自分の過去の中の位置」（投稿の銘柄と突き合わせて決めた）。指数の急落の日に集中し、有利とは確かめられなかった（`research/mpb_eval.md`）ので、有利と書かない・色を付けない・判定や後押し点に使わない
- 朝の型（v192）… 朝の売買で使われる5つの考え方（連想・方向待ち・節目・投げ・連れ安）で、翌朝に見る候補を出す。日本株だけ。式は `src/asa.py` の1か所だけ（`run.py` の `asa` と検証 `src/research_asa.py` が使う）。どの型も、引けの後の数字だけでは有利にならなかった（`research/asa_eval.md`）ので、有利と書かない・色を付けない・判定やおすすめや後押し点に使わない。特定の人の名前や、招待制の場の投稿の中身は載せない（公開のため）
- 上がりすぎ（v192）… 25日線から+50%以上。全銘柄ではどの期間もはっきり弱い（20営業日後 −7.6%）が、A1 の買う候補では2018〜21年に差が無い。だから注意の印だけで、判定・おすすめは変えない
- 相場全体の急落（v192）… 日経平均の終値が25日線から−10%以下。式は `src/crash.py` の1か所だけ（`run.py` の `crash` と検証が使う）。知らせ `#crwarn` の数字は `research/crash_eval.md` の写しなので、変えるときは先に検証を動かす
- 買う候補を AVWAP のゾーンまでの押し目で買う案（検証だけ。画面には出さない）… `src/research_zone.py`（`research/zone_eval.md`）。指値で待つと、届くのは3〜4割で、待たずに翌日の寄りで買うより良いとは言えなかった（縮み80以上・安値切り上げ・月足の3つがそろう形は、日本株で1回 −2.2%、待たない場合は +2.4%）。待たずに買うときに3つで選ぶのも、対象銘柄の平均との差では有利にならなかった。だから判定・おすすめ・後押し点に使わない
- 時間外（v186）… 米国株は `src/live_ext.py` が Yahoo から10分ごとに取り、orphan ブランチ `live-ext` に置く（起動は `clock.py`）。日本株の夜間PTSは、運営会社（ジャパンネクスト証券）の規約で複製・配布に事前の同意が要り、株探・Yahoo!ファイナンス（日本）は自動取得が禁止なので、取り込まない（Yahoo!ファイナンスへのリンクだけ）
- 空売り残高の注意（v191）… 0.5%以上の報告の合計が発行済み株式数の4%以上。足し方は `src/short_pub.py`（毎営業日、JPX の無料データ。暗号化して `jpx-free` の `ss.txt`）と検証 `src/research_jq.py` の `shorts()` で同じにする（片方だけ変えない。2026-12-30 に全銘柄で一致を確かめた）。JPX の規約で再配布できないので、合言葉（信用残の過去10年と同じ）を開いたときだけ印・絞り込み（`ssf`）を出す。平文で `docs/` に置かない。結果は `research/short2_eval.md`：全銘柄では60営業日後が弱いが、A1 の買う候補・おすすめから外しても成績は良くならない。だから注意の印だけで、判定・おすすめ・後押し点に使わない。印を出すかは `docs/data/short_verdict.json` の `pass`
- J-Quants（v189）… 契約は続けるが、新しい取得はしない（2026-12-30 で最後）。以後は無料の公開元だけ：業種別の空売り・空売り残高報告・投資部門別・決算予定は `src/jpx_free.py`（JPX、毎営業日。暗号化して orphan ブランチ `jpx-free`）、信用残は `margin_fetch.py`（JPX）、株価は Yahoo。同じ数字かは照合ずみ（`research/jq_match.md`）。JPX は13か月で古い分を消すので、毎日ためる
- J-Quants の生データ（2016-12〜2026-12、上場廃止を含む。中身は `research/jq_inventory.md`）は、暗号化してキャッシュ `jqall-` だけに置き、`jq_keep.yml` が毎日触って残す。使えるのは契約の期間だけで、契約が終わったら `jqm-jp` も含めて消す（残せるのは元の数字に戻せない集計だけ）。平文・ログ・`docs/` に出さない
- その生データでの検証（`src/research_jq.py`）… ①`jq_a1_eval.md`：上場廃止を含めても A1・VCS の結論は変わらない。今の時価総額で選ぶと1回あたり約0.4%良く見えるので、時価総額はその日の値で選ぶ ②`jq_fins_eval.md`：決算で−10%以下に下げた銘柄はその後も弱い ③`jq_short_eval.md`：空売り残高の合計が4%以上・20日で1%以上減った銘柄は、その後が弱い（踏み上げの材料にはならない）
- 全銘柄の5分足（日本株）… `src/research_bars5m.py`（毎週土曜、Yahoo。約60日で取れなくなるのでためる）。公開リポジトリなので暗号化して orphan ブランチ `bars-5m` に週ごとのファイルを足す（1週 約8MB。古い週は書き換えない）。検証用で、サイトには出さない。寄付と引けの一括約定が抜けることが多いので、寄付値・終値は日足を使う。株価は取った時点の分割調整。手元で開く鍵は iCloud の `Claude/jp-bars-5m/`
- 上場日は `data/ipo_<市場>.json`（TradingView の公開スクリーナー。公開価格が無いものはテクニカル上場として外す）。JPX の一覧に載るまでの新しい銘柄は「新規上場会社情報」の市場区分で足す。Yahoo の日足がまだ無い銘柄は1時間足から作る
- 検証では、Yahoo の過去の出来高・株価が分割後の値に直されている点に注意する。信用残（当時の株数）と比べるときは戻す（`src/splits.py`）。過去の株価の高い・安いは条件に使わない
- `src/need_update.py` … 定期実行のとき、更新が必要な市場だけを選ぶ
- `docs/index.html` … サイト本体（1ファイル）。`docs/data/` はサイトが読むデータ
- 画面（`docs/index.html`）を変えて公開するたびに、先頭の `<meta name="a1-version">` の数字を版の番号に上げる（v188）。開いたままの古い画面に「サイトが新しくなりました」と出すため
- お気に入り（`index.html` の `FAV`）は、見ている人のブラウザ（localStorage `a1fav`）だけに保存する。リポジトリや `docs/` に銘柄の一覧を置かない
- 自分の条件（`index.html` の `MY`）も、ブラウザ（localStorage `a1my`）だけに保存する。検証済みの「おすすめ」とは別で、おすすめの条件は変えない
- `src/themes_*.py`・`margin_*.py`・`edinet_*.py`・`live.py` … テーマ、信用残、大量保有報告書、場中の値段の取り込み
- `src/research_*.py` と `research/` … 検証のスクリプトと結果。結論は `research/*.md` を読む
- `tests/calc/` … 判定の式のテスト（作り物の相場。約3秒）。`tests/e2e/` … サイトの画面テスト
- `DESIGN.md` … 色・大きさ・部品の決まり。画面を変える前に読む
- `.github/workflows/update.yml` … 毎日の更新。`e2e.yml` … 更新後の画面の確認

## 理由（WHY）
- 判定は Pine と同じ式・同じ順番に保つ。片方だけ変えるとチャートとサイトで判定が食い違う。
- Pine の原本の写しは `notes/pine/`（手元だけ。git に入れない）。元は TradingView にあるので、比べる前に写しの日付を見る。
- 数字や並び順の根拠は `research/` の検証結果にある。変える前に該当する md を読む。
- 信用残の過去分（J-Quants）と日証金のデータは、規約で公開できないため暗号化して置いている。平文で `docs/` やコミットに入れない。

## 検証（HOW）
- Python は GitHub Actions の版（3.12）に合わせる。手元の `.venv-e2e` が新しくても、3.12 で動かない書き方はしない。
- 初回の準備：`python3 -m venv .venv-e2e && .venv-e2e/bin/pip install "playwright>=1.48" pytest "pandas>=2.1" "numpy>=1.26" && .venv-e2e/bin/python -m playwright install chromium`
- 判定の式を変えたら `python -m pytest tests/calc -q` を通す。固定の答えだけが失敗したときは、Pine にも同じ変更を入れたか確かめ、意図した変更なら `python tests/calc/make_expected.py` で作り直して差分を見せる。テストを通すためだけに作り直さない。
- 画面を変えたら `python -m pytest tests/e2e -q` を通す（手元では `.venv-e2e/bin/python` を使う）。
- 公開前に web-release-check を通す。
- 計算を動かす：`pip install -r requirements.txt` のあと `python src/run.py jp`（または `us`）。株価をネットから取り、`docs/data/` を書き換える。

## 注意
- `docs/` は公開される。決定の記録は `notes/DECISIONS.md`、引き継ぎは `notes/handoff/`、作業記録は `notes/worklogs/` に置く。`notes/` は git に入れない（リポジトリも公開のため）。控えは毎日 iCloud に取る。
- `docs/data/`・`data/`・`research/` は Actions が自動でコミットする。手で直さない。作業の前に `git pull` する。
- `main` に `src/` や `.github/workflows/` の変更が入ると、更新（update）が走る。対象外は `update.yml` の `paths` にある。
- `main` に入った変更は公開サイトに出る。PR を作り、自動チェック（calc・e2e）がすべて通ったら Claude がマージまで行う（2026-12-30 にユーザーが決めた）。`main` へ直接 push しない。チェックが落ちたままマージしない。データを消す・お金がかかる・公開の範囲が変わる変更は、マージの前にユーザーに確かめる。マージのあと、公開サイトに出たかを確かめて報告する。
- API キーは GitHub の Secrets に置く。コードやログに出さない。
