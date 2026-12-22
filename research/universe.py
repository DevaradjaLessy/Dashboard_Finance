"""Univers élargi du laboratoire : environ 250 actifs cotés, avec cache local des cours.

Limite assumée : tous ces actifs existent encore aujourd'hui (biais de survivance). La
source gratuite ne fournit pas l'historique des sociétés disparues.
"""

from __future__ import annotations

import pickle
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from data_provider import fetch_closed_ohlcv  # noqa: E402

CACHE = ROOT / "cache" / "prices.pkl"

US_STOCKS = """AAPL MSFT AMZN GOOGL META NVDA TSLA BRK-B JPM JNJ V PG UNH HD MA BAC XOM CVX PFE ABBV KO PEP MRK TMO
COST WMT DIS CSCO ADBE CRM NFLX INTC AMD QCOM TXN AVGO ORCL IBM ACN MCD NKE SBUX LOW TGT UPS FDX BA CAT DE HON GE MMM
LMT RTX GS MS C WFC AXP BLK SCHW USB PNC T VZ CMCSA TMUS ABT MDT LLY BMY AMGN GILD CVS CI DHR ISRG SYK ZTS NEE DUK SO
D AEP LIN APD SHW ECL FCX NEM COP SLB EOG OXY PSX MPC KMI AMT PLD SPG O PM MO MDLZ CL KMB GIS EL F GM BKNG MAR PYPL
INTU NOW ADP AMAT MU LRCX KLAC ADI""".split()

EUROPE_STOCKS = """MC.PA OR.PA TTE.PA SAN.PA AIR.PA BNP.PA SU.PA AI.PA CS.PA DG.PA KER.PA RMS.PA EL.PA BN.PA SGO.PA
CAP.PA ORA.PA GLE.PA ACA.PA VIE.PA ENGI.PA RI.PA ML.PA HO.PA PUB.PA SAF.PA DSY.PA LR.PA SAP.DE SIE.DE ALV.DE DTE.DE
BAS.DE BAYN.DE BMW.DE MBG.DE VOW3.DE ADS.DE MUV2.DE DBK.DE IFX.DE RWE.DE EOAN.DE DHL.DE HEN3.DE FRE.DE ASML.AS PHIA.AS
INGA.AS AD.AS HEIA.AS UNA.AS NESN.SW ROG.SW NOVN.SW UBSG.SW ZURN.SW ABBN.SW SHEL.L AZN.L HSBA.L ULVR.L BP.L GSK.L
DGE.L RIO.L BATS.L VOD.L LLOY.L BARC.L TSCO.L SAN.MC ITX.MC IBE.MC BBVA.MC TEF.MC ENEL.MI ENI.MI ISP.MI UCG.MI RACE.MI
NOVO-B.CO ERIC-B.ST VOLV-B.ST NOKIA.HE""".split()

FUNDS_AND_INDICES = """SPY QQQ IWM DIA EFA EEM TLT IEF SHY LQD HYG GLD SLV USO XLF XLK XLE XLV XLI XLP XLY XLU XLB VNQ
EWJ EWG EWU EWZ FXI EWY EWT EWA EWC INDA ^FCHI ^GDAXI ^FTSE ^N225 ^STOXX50E ^HSI GC=F CL=F SI=F HG=F NG=F ZC=F ZW=F
BTC-USD ETH-USD""".split()

WIDE = US_STOCKS + EUROPE_STOCKS + FUNDS_AND_INDICES
MACRO = {"vix": "^VIX", "taux_10_ans": "^TNX", "taux_3_mois": "^IRX", "dollar": "DX-Y.NYB", "marche": "SPY"}


def load(tickers: list[str] | None = None, refresh: bool = False, min_bars: int = 1000) -> dict[str, pd.Series]:
    """Clôtures ajustées depuis 2000, lues dans le cache local si possible.

    Un prix nul ou négatif (contrat à terme sur le pétrole en avril 2020) rend les
    rendements inutilisables : la série est alors coupée à la dernière séance saine.
    """
    wanted = tickers or WIDE + list(MACRO.values())
    cache: dict[str, pd.Series] = {}
    if CACHE.exists() and not refresh:
        cache = pickle.loads(CACHE.read_bytes())
    missing = [t for t in wanted if t not in cache]
    for i, ticker in enumerate(missing):
        try:
            frame, _ = fetch_closed_ohlcv(ticker, start=datetime(2000, 1, 1))
            cache[ticker] = frame["Close"].astype(float)
        except Exception as exc:
            cache[ticker] = pd.Series(dtype=float)
            print(f"  {ticker} : indisponible ({str(exc)[:80]})")
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(missing)} séries téléchargées")
    if missing:
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(pickle.dumps(cache))
    out = {}
    for ticker in wanted:
        series = cache.get(ticker, pd.Series(dtype=float)).dropna()
        if len(series) and (series <= 0).any():
            series = series.loc[series[::-1].le(0).idxmax():].iloc[1:]  # après la dernière valeur non positive
        if len(series) >= min_bars:
            out[ticker] = series
    return out


if __name__ == "__main__":
    data = load()
    print(f"{len(data)} séries utilisables sur {len(WIDE) + len(MACRO)} demandées")
