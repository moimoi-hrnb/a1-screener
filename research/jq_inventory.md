# J-Quants 取り込みの確かめ

件数・期間・抜けだけ。中身の数字は載せない。

| データ | 行数 | 最初の日 | 最後の日 | 日の数 | 抜けている営業日 |
|---|---|---|---|---|---|
| 上場銘柄一覧（上場廃止も含む） | 10,251,555 | 2016-12-01 | 2027-01-04 | 2,463 | 0 |
| 株価・出来高・売買代金（日足） | 10,247,079 | 2016-12-01 | 2026-12-30 | 2,462 | 0 |
| バリュエーション指標 | 10,247,079 | 2016-12-01 | 2026-12-30 | 2,462 | 0 |
| 決算・業績予想・配当 | 190,755 | 2016-12-01 | 2026-12-29 | 2,490 | —（毎日ではない） |
| 投資部門別の売買 | 2,383 | 2016-12-01 | 2026-12-24 | 526 | —（毎日ではない） |
| TOPIX | 2,462 | 2016-12-01 | 2026-12-30 | 2,462 | 0 |
| 指数（業種別など） | 189,632 | 2016-12-01 | 2026-12-30 | 2,462 | 0 |
| 日経225オプション | 11,074,316 | 2016-12-01 | 2026-12-29 | 2,461 | 0 |
| 信用残 | 2,311,227 | 2016-12-02 | 2026-12-29 | 563 | —（毎日ではない） |
| 業種別の空売り比率 | 83,674 | 2016-12-01 | 2026-12-30 | 2,461 | 1 2020-10-01 |
| 空売り残高報告 | 1,486,709 | 2016-12-01 | 2026-12-30 | 2,462 | —（毎日ではない） |
| 日々公表の信用残 | 467,074 | 2016-12-01 | 2026-12-30 | 2,461 | —（毎日ではない） |
| 取引カレンダー | 7,305 | 2008-01-01 | 2027-12-31 | 7,305 | —（毎日ではない） |

上場銘柄一覧にある銘柄は 5,435。そのうち最後の営業日（2026-12-30）より前に消えた銘柄（上場廃止など）は 957。一覧の最後の日 2027-01-04。

## 項目名

- 上場銘柄一覧（上場廃止も含む）：Date, Code, CoName, CoNameEn, S17, S17Nm, S33, S33Nm, ScaleCat, Mkt, MktNm, Mrgn, MrgnNm, ProdCat
- 株価・出来高・売買代金（日足）：Date, Code, O, H, L, C, UL, LL, Vo, Va, AdjFactor, ExRT
- バリュエーション指標：Date, Code, EPS, FwdEPS, BPS, ROE, FwdROE, PER, FwdPER, PBR, MktCap
- 決算・業績予想・配当：DiscDate, DiscTime, Code, DiscNo, DocType, CurPerType, CurPerSt, CurPerEn, CurFYSt, CurFYEn, NxtFYSt, NxtFYEn, Sales, OP, OdP, NP, EPS, DEPS, TA, Eq, EqAR, BPS, CFO, CFI, CFF, CashEq, Div1Q, Div2Q, Div3Q, DivFY, DivAnn, DivUnit, DivTotalAnn, PayoutRatioAnn, FDiv1Q, FDiv2Q, FDiv3Q, FDivFY, FDivAnn, FDivUnit, FDivTotalAnn, FPayoutRatioAnn, NxFDiv1Q, NxFDiv2Q, NxFDiv3Q, NxFDivFY, NxFDivAnn, NxFDivUnit, NxFPayoutRatioAnn, FSales2Q, FOP2Q, FOdP2Q, FNP2Q, FEPS2Q, NxFSales2Q, NxFOP2Q, NxFOdP2Q, NxFNp2Q, NxFEPS2Q, FSales, FOP, FOdP, FNP, FEPS, NxFSales, NxFOP, NxFOdP, NxFNp, NxFEPS, MatChgSub, SigChgInC, ChgByASRev, ChgNoASRev, ChgAcEst, RetroRst, ShOutFY, TrShFY, AvgSh, NCSales, NCOP, NCOdP, NCNP, NCEPS, NCTA, NCEq, NCEqAR, NCBPS, FNCSales2Q, FNCOP2Q, FNCOdP2Q, FNCNP2Q, FNCEPS2Q, NxFNCSales2Q, NxFNCOP2Q, NxFNCOdP2Q, NxFNCNP2Q, NxFNCEPS2Q, FNCSales, FNCOP, FNCOdP, FNCNP, FNCEPS, NxFNCSales, NxFNCOP, NxFNCOdP, NxFNCNP, NxFNCEPS, ShEq, NCShEq, ROE, NCROE
- 投資部門別の売買：PubDate, StDate, EnDate, Section, PropSell, PropBuy, PropTot, PropBal, BrkSell, BrkBuy, BrkTot, BrkBal, TotSell, TotBuy, TotTot, TotBal, IndSell, IndBuy, IndTot, IndBal, FrgnSell, FrgnBuy, FrgnTot, FrgnBal, SecCoSell, SecCoBuy, SecCoTot, SecCoBal, InvTrSell, InvTrBuy, InvTrTot, InvTrBal, BusCoSell, BusCoBuy, BusCoTot, BusCoBal, OthCoSell, OthCoBuy, OthCoTot, OthCoBal, InsCoSell, InsCoBuy, InsCoTot, InsCoBal, BankSell, BankBuy, BankTot, BankBal, TrstBnkSell, TrstBnkBuy, TrstBnkTot, TrstBnkBal, OthFinSell, OthFinBuy, OthFinTot, OthFinBal
- TOPIX：Date, O, H, L, C
- 指数（業種別など）：Date, Code, O, H, L, C
- 日経225オプション：Date, Code, O, H, L, C, EO, EH, EL, EC, AO, AH, AL, AC, Vo, OI, Va, CM, Strike, VoOA, EmMrgnTrgDiv, PCDiv, LTD, SQD, Settle, Theo, BaseVol, UnderPx, IV, IR
- 信用残：PubDate, Date, Code, IssType, ShrtVol, LongVol, ShrtNegVol, LongNegVol, ShrtStdVol, LongStdVol, ShrtVal, LongVal, ShrtNegVal, LongNegVal, ShrtStdVal, LongStdVal
- 業種別の空売り比率：Date, S33, SellExShortVa, ShrtWithResVa, ShrtNoResVa
- 空売り残高報告：DiscDate, CalcDate, Code, SSName, SSAddr, DICName, DICAddr, FundName, ShrtPosToSO, ShrtPosShares, ShrtPosUnits, PrevRptDate, PrevRptRatio, Notes
- 日々公表の信用残：PubDate, Code, AppDate, PubReason, ShrtOut, ShrtOutChg, ShrtOutRatio, LongOut, LongOutChg, LongOutRatio, SLRatio, ShrtNegOut, ShrtNegOutChg, ShrtStdOut, ShrtStdOutChg, LongNegOut, LongNegOutChg, LongStdOut, LongStdOutChg, TSEMrgnRegCls
- 取引カレンダー：Date, HolDiv
