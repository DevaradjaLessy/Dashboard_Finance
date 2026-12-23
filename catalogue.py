"""Catalogue : vue d'ensemble d'un grand nombre d'actions, d'ETF, d'indices, de matières premières et de cryptos.

Pour chaque actif : dernier cours, variation du jour, performance à 1 mois, 3 mois et 1 an,
volatilité prévue, régime de volatilité et fourchette à un mois quand l'historique le permet.
Aucun modèle n'est appelé : ce sont des calculs sur les cours.

Le catalogue demande une requête par actif. Il n'est donc reconstruit que toutes les quelques
heures ; entre-temps, la page réutilise la dernière version publiée.

    python catalogue.py --out catalogue.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

import data_provider
import forecasting

log = logging.getLogger(__name__)

MAX_AGE_HOURS = 3  # en deçà, le catalogue déjà publié est réutilisé tel quel
MIN_SESSIONS_ANALYSIS = 320  # historique exigé par l'analyse complète d'un actif
WORKERS = 6
HISTORY_START = "2000-01-01"

CATEGORIES: dict[str, list[str]] = {
    "Actions États-Unis": """AAPL MSFT AMZN GOOGL META NVDA TSLA ANT BRK-B JPM JNJ V PG UNH HD MA BAC XOM CVX PFE ABBV KO PEP
        MRK TMO COST WMT DIS CSCO ADBE CRM NFLX INTC AMD QCOM TXN AVGO ORCL IBM ACN MCD NKE SBUX LOW TGT UPS FDX BA CAT DE
        HON GE MMM LMT RTX GS MS C WFC AXP BLK SCHW USB PNC T VZ CMCSA TMUS ABT MDT LLY BMY AMGN GILD CVS CI DHR ISRG SYK
        ZTS NEE DUK SO D AEP LIN APD SHW ECL FCX NEM COP SLB EOG OXY PSX MPC KMI AMT PLD SPG O PM MO MDLZ CL KMB GIS EL F
        GM BKNG MAR PYPL INTU NOW ADP AMAT MU LRCX KLAC ADI PLTR UBER ABNB COIN CRWD PANW ARM SNOW SPOT NET""".split(),
    "Actions France": """MC.PA OR.PA TTE.PA SAN.PA AIR.PA BNP.PA SU.PA AI.PA CS.PA DG.PA KER.PA RMS.PA EL.PA BN.PA SGO.PA
        CAP.PA ORA.PA GLE.PA ACA.PA VIE.PA ENGI.PA RI.PA ML.PA HO.PA PUB.PA SAF.PA DSY.PA LR.PA STLAP.PA STMPA.PA MT.AS
        URW.PA EN.PA CA.PA ERF.PA TEP.PA RNO.PA BVI.PA EDEN.PA AC.PA""".split(),
    "Actions Europe": """SAP.DE SIE.DE ALV.DE DTE.DE BAS.DE BAYN.DE BMW.DE MBG.DE VOW3.DE ADS.DE MUV2.DE DBK.DE IFX.DE RWE.DE
        EOAN.DE DHL.DE HEN3.DE FRE.DE ASML.AS PHIA.AS INGA.AS AD.AS HEIA.AS UNA.AS NESN.SW ROG.SW NOVN.SW UBSG.SW ZURN.SW
        ABBN.SW SHEL.L AZN.L HSBA.L ULVR.L BP.L GSK.L DGE.L RIO.L BATS.L VOD.L LLOY.L BARC.L TSCO.L SAN.MC ITX.MC IBE.MC
        BBVA.MC TEF.MC ENEL.MI ENI.MI ISP.MI UCG.MI RACE.MI NOVO-B.CO ERIC-B.ST VOLV-B.ST NOKIA.HE""".split(),
    "ETF éligibles au PEA": """CW8.PA WPEA.PA EWLD.PA ESE.PA PSP5.PA PANX.PA PUST.PA PAEEM.PA PCEU.PA C40.PA CAC.PA RS2K.PA
        PTPXE.PA PAASI.PA DCAM.PA""".split(),
    "ETF Monde et régions (Europe)": """IWDA.AS VWCE.DE SXR8.DE EUNL.DE IUSQ.DE EQQQ.DE IS3N.DE VUSA.AS MEUD.PA XDWD.DE
        VGWL.DE""".split(),
    "ETF États-Unis": """SPY VOO VTI VT QQQ IWM DIA EFA EEM VNQ XLF XLK XLE XLV XLI XLP XLY XLU XLB SMH SOXX ARKK EWJ EWG EWU
        EWZ FXI EWY EWT EWA EWC INDA""".split(),
    "Obligations": "TLT IEF SHY LQD HYG AGG BND".split(),
    "Or et matières premières": "GLD SLV USO GC=F SI=F CL=F HG=F NG=F ZC=F ZW=F".split(),
    "Indices": "^GSPC ^IXIC ^DJI ^FCHI ^GDAXI ^FTSE ^STOXX50E ^N225 ^HSI ^VIX".split(),
    "Cryptos": "BTC-USD ETH-USD SOL-USD BNB-USD XRP-USD".split(),
    "Devises": "EURUSD=X EURGBP=X EURCHF=X USDJPY=X".split(),
}


SPARK_SESSIONS = 22


def _pct(now: float, then: float | None) -> float | None:
    return round((now / then - 1) * 100, 2) if then and then > 0 else None


def describe(ticker: str, category: str, frame: pd.DataFrame, meta: dict, now: pd.Timestamp | None = None) -> dict:
    """Ligne du catalogue pour un actif, à partir de ses cours quotidiens (fonction pure)."""
    close = frame["Close"]
    price = float(close.iloc[-1])
    closed = data_provider.drop_unfinished_bar(frame, meta.get("session_end"), now)["Close"]

    def back(sessions: int) -> float | None:
        return float(closed.iloc[-1 - sessions]) if len(closed) > sessions else None

    per_year = forecasting.bars_per_year(closed) if len(closed) > 30 else 252
    row = {
        "ticker": ticker, "name": meta.get("name") or ticker, "category": category, "currency": meta.get("currency") or "",
        "price": round(price, 6), "date": frame.index[-1].strftime("%Y-%m-%d"),
        "day_pct": _pct(price, float(close.iloc[-2])) if len(close) > 1 else None,
        "month_pct": _pct(float(closed.iloc[-1]), back(round(per_year / 12))),
        "quarter_pct": _pct(float(closed.iloc[-1]), back(round(per_year / 4))),
        "year_pct": _pct(float(closed.iloc[-1]), back(round(per_year))),
        "sessions": int(len(closed)), "analysable": bool(len(closed) >= MIN_SESSIONS_ANALYSIS),
        "volatility_pct": None, "regime": None, "range_low_pct": None, "range_high_pct": None,
        # Mini-courbe du dernier mois (une vingtaine de séances), arrondie : elle ne sert qu'à l'œil.
        "spark": [float(f"{v:.5g}") for v in closed.iloc[-SPARK_SESSIONS:] if math.isfinite(v)],
    }
    if len(closed) >= 60:
        row["volatility_pct"] = round(math.sqrt(float(forecasting.ewma_variance(closed).iloc[-1]) * per_year) * 100, 1)
    if len(closed) >= 260:  # un an de cours : régime et fourchette ont un sens
        month = forecasting.forecast(closed, horizons={"1 mois": 30})[0]
        row["regime"] = month["regime"] if month["regime"] in forecasting.REGIMES else None
        row["range_low_pct"], row["range_high_pct"] = round(month["low_pct"], 1), round(month["high_pct"], 1)
    return row


def _fetch(ticker: str) -> tuple[pd.DataFrame, dict]:
    """Cours quotidiens depuis 2000 et fiche de l'actif (une seule requête). Même profondeur que les
    fiches détaillées : le régime et la fourchette affichés ici sont donc les mêmes que là-bas."""
    import yfinance as yf

    stock = yf.Ticker(ticker)
    raw = stock.history(start=HISTORY_START, interval="1d", auto_adjust=True, keepna=True)
    frame = data_provider._clean(data_provider._fill_last_close(raw, stock, ticker))
    data_provider._remember_metadata(ticker, stock)
    return frame, data_provider.get_metadata(ticker)


def build(categories: dict[str, list[str]] | None = None, fetch=_fetch, workers: int = WORKERS,
          previous: dict | None = None, now: datetime | None = None) -> dict:
    """Construit le catalogue. Un actif dont les cours manquent garde sa ligne précédente si elle existe."""
    categories = categories or CATEGORIES
    now = now or datetime.now(timezone.utc)
    wanted = [(ticker, category) for category, tickers in categories.items() for ticker in dict.fromkeys(tickers)]
    old = {row["ticker"]: row for row in (previous or {}).get("assets", [])}

    def one(item: tuple[str, str]) -> dict | None:
        ticker, category = item
        try:
            frame, meta = fetch(ticker)
            return describe(ticker, category, frame, meta)
        except Exception as exc:
            log.info("catalogue : %s indisponible (%s)", ticker, str(exc)[:80])
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, wanted))
    assets, failed = [], []
    for (ticker, category), row in zip(wanted, rows):
        if row is None and ticker in old:
            row = {**old[ticker], "category": category, "stale": True}
        if row is None:
            failed.append(ticker)
        else:
            assets.append(row)
    return {"generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "categories": list(categories), "assets": assets,
            "failed": failed}


def published(url: str | None, timeout: int = 20) -> dict | None:
    """Catalogue déjà en ligne, ou None (première publication, adresse inconnue, page injoignable)."""
    if not url:
        return None
    try:
        response = requests.get(url, timeout=timeout)
        data = response.json() if response.status_code == 200 else None
        return data if isinstance(data, dict) and "assets" in data else None
    except (requests.RequestException, ValueError):
        return None


def kept(path: Path | str | None) -> dict | None:
    """Catalogue conservé d'une exécution à l'autre (fichier local), ou None."""
    if not path:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and isinstance(data.get("assets"), list) else None
    except (OSError, ValueError):
        return None


def load_or_build(url: str | None = None, max_age_hours: float = MAX_AGE_HOURS, now: datetime | None = None,
                  state_path: Path | str | None = None, **kwargs) -> dict:
    """Réutilise le catalogue conservé ou publié s'il est récent, sinon le reconstruit.

    Le fichier conservé passe en premier : la relecture de la page publiée échoue parfois depuis les
    serveurs qui la construisent, et chaque échec coûtait une reconstruction complète (plus de trois
    cents requêtes de cours).
    """
    now = now or datetime.now(timezone.utc)
    previous = kept(state_path) or published(url)
    if previous:
        try:
            age = now - datetime.strptime(previous["generated_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            same_shape = all("spark" in asset for asset in previous.get("assets", []))  # publié avant l'ajout des mini-courbes : à refaire
            if (age < timedelta(hours=max_age_hours) and same_shape
                    and set(previous.get("categories", [])) == set(kwargs.get("categories") or CATEGORIES)):
                return previous
        except (KeyError, ValueError):
            pass
    fresh = build(previous=previous, now=now, **kwargs)
    # Trop d'échecs d'un coup (source qui limite les appels) : mieux vaut garder l'ancienne version.
    if previous and len(fresh["assets"]) < 0.5 * len(previous["assets"]):
        log.warning("catalogue : reconstruction trop incomplète (%d actifs), version précédente conservée", len(fresh["assets"]))
        return previous
    return fresh


def main() -> None:
    parser = argparse.ArgumentParser(description="Construit le catalogue des actifs.")
    parser.add_argument("--out", default="catalogue.json")
    args = parser.parse_args()
    data = build()
    Path(args.out).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(data['assets'])} actifs décrits, {len(data['failed'])} indisponibles : {', '.join(data['failed'][:40])}")


if __name__ == "__main__":
    main()
