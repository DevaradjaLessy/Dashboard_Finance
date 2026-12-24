"""Téléchargement des données de marché (OHLCV quotidien).

Deux sources :
- yfinance pour les actions, ETF, matières premières et cryptos au format Yahoo
  (SPY, AIR.PA, GC=F, BTC-USD) ;
- ccxt pour les paires au format place de marché (BTC/USDT), et en secours pour
  les cryptos « XXX-USD » si Yahoo ne répond pas.

Toutes les fonctions renvoient le même format : un DataFrame indexé par date
(sans fuseau, une ligne par séance), colonnes Open, High, Low, Close, Volume.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from config import get_settings

log = logging.getLogger(__name__)

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# Fiche de chaque actif téléchargé via Yahoo : nom, type, devise, fin de séance.
# Elle arrive avec les cours (même requête), donc sans appel supplémentaire.
_METADATA: dict[str, dict] = {}


def get_metadata(ticker: str) -> dict:
    """Fiche de l'actif si elle est connue, sinon dictionnaire vide.

    Clés possibles : name, instrument_type (EQUITY, ETF, CRYPTOCURRENCY, FUTURE,
    CURRENCY, INDEX…), currency, session_end (fin de la séance en cours, avec fuseau).
    """
    return _METADATA.get(ticker.strip().upper(), {})


def _splits(ticker_object) -> list[tuple[str, float]]:
    """Divisions d'actions connues : (date, nombre d'actions nouvelles pour une ancienne)."""
    try:
        splits = ticker_object.splits
        return [(pd.Timestamp(d).tz_localize(None).strftime("%Y-%m-%d"), float(r)) for d, r in splits.items() if r > 0]
    except Exception:
        return []


def _remember_metadata(ticker: str, ticker_object) -> None:
    try:
        meta = ticker_object.get_history_metadata() or {}
        regular = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
        session_end = regular.get("end")
        _METADATA[ticker.strip().upper()] = {
            "name": meta.get("longName") or meta.get("shortName") or "",
            "instrument_type": meta.get("instrumentType") or "",
            "currency": meta.get("currency") or "",
            "session_end": pd.Timestamp(session_end) if session_end is not None else None,
            "session_start": pd.Timestamp(regular["start"]) if regular.get("start") is not None else None,
            "regular_price": meta.get("regularMarketPrice"),
            "regular_time": meta.get("regularMarketTime"),
            "splits": _splits(ticker_object),
        }
    except Exception as exc:  # information de confort : son absence n'empêche rien
        log.info("fiche indisponible pour %s : %s", ticker, exc)


class DataError(RuntimeError):
    """Données de marché indisponibles ou inexploitables."""


def is_ccxt_symbol(ticker: str) -> bool:
    """Une paire ccxt contient un « / » (ex. BTC/USDT)."""
    return "/" in ticker


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise un tableau OHLCV : colonnes, index par jour, tri, lignes vides."""
    if df is None or df.empty:
        raise DataError("aucune donnée reçue")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"colonnes manquantes : {missing}")
    out = df[COLUMNS].copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "Date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[out["Close"] > 0]
    if out.empty:
        raise DataError("données vides après nettoyage")
    return out.astype(float)


GAP_LOOKBACK = 6  # séances récentes où une journée vide est recherchée


def _repair_gaps(df: pd.DataFrame, ticker_object, ticker: str = "") -> pd.DataFrame:
    """Reconstitue une journée récente que la source renvoie entièrement vide, à partir de ses cours horaires.

    Yahoo laisse parfois vide, pendant des heures, la ligne quotidienne d'une séance terminée (souvent la
    veille, pour les cryptos), alors que ses cours horaires de cette même journée existent. Sans cette
    réparation la journée serait écartée : indicateurs, fourchettes et journal des prévisions sauteraient
    un jour sans le dire. Seules des données de la source servent : ouverture, plus haut, plus bas, clôture
    et volume viennent des barres horaires de la journée ; si elles manquent aussi, la ligne reste vide.
    """
    if df is None or len(df) < 3 or "Close" not in df.columns:
        return df
    holes = [stamp for stamp in df.index[-GAP_LOOKBACK:-1] if pd.isna(df.at[stamp, "Close"])]
    if not holes or not df.index.is_unique:
        return df
    df = df.copy()
    for stamp in holes:
        try:
            hours = ticker_object.history(start=stamp, end=stamp + pd.Timedelta(days=1), interval="1h", auto_adjust=True)
            hours = hours.dropna(subset=["Close"]) if hours is not None and "Close" in hours.columns else None
            if hours is None or hours.empty:
                log.warning("%s : journée du %s vide à la source, cours horaires indisponibles", ticker, stamp.date())
                continue
            values = {"Open": float(hours["Open"].iloc[0]), "High": float(hours["High"].max()), "Low": float(hours["Low"].min()),
                      "Close": float(hours["Close"].iloc[-1]), "Adj Close": float(hours["Close"].iloc[-1]),
                      "Volume": float(hours["Volume"].sum()) if "Volume" in hours.columns else 0.0}
            for column, value in values.items():
                if column in df.columns:
                    df.at[stamp, column] = value
            log.info("%s : journée du %s reconstituée d'après %d cours horaires (clôture %s)", ticker, stamp.date(), len(hours), values["Close"])
        except Exception as exc:  # réparation de confort : en cas de doute, la journée reste écartée
            log.warning("%s : journée du %s non reconstituée (%s)", ticker, stamp.date(), type(exc).__name__)
    return df


def _fill_last_close(df: pd.DataFrame, ticker_object, ticker: str = "") -> pd.DataFrame:
    """Complète la clôture de la dernière séance quand l'historique de la source la laisse vide.

    Yahoo publie parfois la ligne de la dernière séance terminée avec son ouverture, son plus
    haut, son plus bas et son volume, mais sans clôture, pendant plusieurs heures. La clôture
    officielle figure pourtant dans la fiche de l'actif (dernier cours de séance, daté). Sans
    cette correction, la séance serait écartée et tout l'outil travaillerait avec un jour de
    retard. La valeur n'est reprise que si elle est datée du même jour que la ligne incomplète.
    """
    df = _repair_gaps(df, ticker_object, ticker)
    if df is None or df.empty or "Close" not in df.columns or not pd.isna(df["Close"].iloc[-1]):
        return df
    try:
        meta = ticker_object.get_history_metadata() or {}
        price, stamp = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
        if price is None or stamp is None:
            return df
        when = pd.Timestamp(stamp, unit="s", tz="UTC") if isinstance(stamp, (int, float)) else pd.Timestamp(stamp)
        last = df.index[-1]
        if when.tzinfo is not None and getattr(last, "tzinfo", None) is not None:
            when = when.tz_convert(last.tzinfo)
        if when.date() != last.date():
            return df
        df = df.copy()
        for column in ("Close", "Adj Close"):
            if column in df.columns and pd.isna(df[column].iloc[-1]):
                df.iloc[-1, df.columns.get_loc(column)] = float(price)
        for column, key in (("Open", None), ("High", "regularMarketDayHigh"), ("Low", "regularMarketDayLow")):
            if column in df.columns and pd.isna(df[column].iloc[-1]):
                df.iloc[-1, df.columns.get_loc(column)] = float(meta.get(key) or price) if key else float(price)
        log.info("%s : clôture du %s complétée d'après la fiche de l'actif (%s)", ticker, last.date(), price)
    except Exception as exc:  # correction de confort : en cas de doute, la ligne incomplète reste écartée
        log.info("%s : dernière clôture non complétée (%s)", ticker, exc)
    return df


def _fetch_yfinance(ticker: str, start: datetime, adjusted: bool = True) -> pd.DataFrame:
    """Historique quotidien via Yahoo Finance.

    `adjusted=True` : cours ajustés des dividendes et des divisions (pour mesurer un
    rendement). `adjusted=False` : cours réellement cotés (pour valoriser une position).
    """
    import yfinance as yf

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            ticker_object = yf.Ticker(ticker)
            df = ticker_object.history(
                start=start.strftime("%Y-%m-%d"), interval="1d", auto_adjust=adjusted, keepna=True
            )
            df = _fill_last_close(df, ticker_object, ticker)
            if df is None or df.empty:
                # Réponse vide : symbole inconnu ou radié. Réessayer n'y changerait rien.
                raise DataError(f"Yahoo Finance ne connaît pas {ticker} (symbole inconnu ou radié)")
            cleaned = _clean(df)
            _remember_metadata(ticker, ticker_object)
            return cleaned
        except DataError:
            raise
        except Exception as exc:  # yfinance lève des types variés selon la panne
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise DataError(f"Yahoo Finance n'a pas fourni {ticker} : {last_error}")


def _fetch_ccxt(symbol: str, start: datetime) -> pd.DataFrame:
    """Historique quotidien via une place de marché crypto (API publique, sans clé)."""
    import ccxt

    exchange_id = get_settings().ccxt_exchange
    if not hasattr(ccxt, exchange_id):
        raise DataError(f"place de marché ccxt inconnue : {exchange_id}")
    exchange = getattr(ccxt, exchange_id)({"enableRateLimit": True})

    since = int(start.replace(tzinfo=timezone.utc).timestamp() * 1000)
    rows: list[list[float]] = []
    try:
        for _ in range(40):  # garde-fou : jamais de boucle infinie
            batch = exchange.fetch_ohlcv(symbol, timeframe="1d", since=since, limit=720)
            if not batch:
                break
            rows.extend(batch)
            next_since = batch[-1][0] + 86_400_000
            if next_since <= since or len(batch) < 2:
                break
            since = next_since
            if since > time.time() * 1000:
                break
    except Exception as exc:
        raise DataError(f"{exchange_id} n'a pas fourni {symbol} : {exc}") from exc

    if not rows:
        raise DataError(f"{exchange_id} : aucune donnée pour {symbol}")
    df = pd.DataFrame(rows, columns=["ts", *COLUMNS])
    df.index = pd.to_datetime(df["ts"], unit="ms")
    return _clean(df)


# Cache en mémoire : un même historique n'est pas retéléchargé pendant 15 minutes.
_CACHE: dict[tuple, tuple[float, pd.DataFrame, str]] = {}
CACHE_SECONDS = 900


def fetch_ohlcv(
    ticker: str,
    years: int | None = None,
    start: datetime | None = None,
    adjusted: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Télécharge l'historique quotidien d'un actif (avec cache de 15 minutes).

    Args:
        ticker: symbole Yahoo (SPY, BTC-USD, GC=F) ou paire ccxt (BTC/USDT).
        years: profondeur d'historique en années (ignoré si `start` est fourni).
        start: date de début explicite.
        adjusted: cours ajustés des dividendes (True) ou réellement cotés (False).

    Returns:
        (données, nom de la source utilisée).
    """
    ticker = ticker.strip()
    if start is None:
        years = years or get_settings().history_years
        start = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=int(365.25 * years))

    key = (ticker.upper(), start.strftime("%Y-%m-%d"), adjusted)
    cached = _CACHE.get(key)
    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1].copy(), cached[2]
    df, source = _download(ticker, start, adjusted)
    _CACHE[key] = (time.time(), df, source)
    return df.copy(), source


def _download(ticker: str, start: datetime, adjusted: bool) -> tuple[pd.DataFrame, str]:
    if is_ccxt_symbol(ticker):
        return _fetch_ccxt(ticker, start), f"ccxt:{get_settings().ccxt_exchange}"

    try:
        return _fetch_yfinance(ticker, start, adjusted), "yfinance"
    except DataError as yahoo_error:
        # Secours réservé aux cryptos cotées en dollar : BTC-USD -> BTC/USD.
        if ticker.upper().endswith("-USD"):
            pair = ticker.upper().replace("-USD", "/USD")
            log.warning("Yahoo indisponible pour %s, essai via ccxt (%s)", ticker, pair)
            try:
                return _fetch_ccxt(pair, start), f"ccxt:{get_settings().ccxt_exchange}"
            except DataError as ccxt_error:
                raise DataError(f"{yahoo_error} ; secours : {ccxt_error}") from ccxt_error
        raise


def live_quote(ticker: str, years: int = 1) -> dict:
    """Dernier cours connu, séance en cours comprise (différé d'environ 15 minutes par la source).

    Returns:
        {"price", "previous_close", "change_pct", "time" (UTC, ISO), "session_open"} ;
        dictionnaire vide si l'actif est indisponible.
    """
    try:
        frame, _ = fetch_ohlcv(ticker, years=years)
    except DataError:
        return {}
    if len(frame) < 2:
        return {}
    meta = get_metadata(ticker)
    now = pd.Timestamp.now(tz="UTC")
    price = float(meta.get("regular_price") or frame["Close"].iloc[-1])
    # Veille = dernière séance terminée : si la dernière barre est celle du jour, c'est l'avant-dernière.
    closed = drop_unfinished_bar(frame, meta.get("session_end"), now)
    reference = closed["Close"].iloc[-1] if len(closed) < len(frame) else frame["Close"].iloc[-2]
    start, end = meta.get("session_start"), meta.get("session_end")
    stamp = meta.get("regular_time")
    if isinstance(stamp, (int, float)):
        when = pd.Timestamp(stamp, unit="s", tz="UTC")
    elif stamp is not None:
        when = pd.Timestamp(stamp)
        when = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
    else:
        when = None
    return {
        "price": price,
        "previous_close": float(reference),
        "change_pct": round((price / float(reference) - 1) * 100, 2),
        "time": when.strftime("%Y-%m-%dT%H:%M:%SZ") if when is not None else None,
        "session_open": bool(start is not None and end is not None and start <= now <= end),
    }


CLOSE_MARGIN = pd.Timedelta(minutes=20)


def drop_unfinished_bar(
    df: pd.DataFrame, session_end: pd.Timestamp | None = None, now: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Écarte la bougie du jour tant que la séance n'est pas terminée.

    Une bougie en cours donnerait un cours d'entrée provisoire, différent de la
    clôture qui servira ensuite à juger le conseil.

    - Si la fin de séance est connue (fiche Yahoo) : la dernière bougie est écartée
      quand elle porte la date de cette séance et que l'heure de clôture n'est pas
      passée. Valable pour les actions comme pour les cryptos (clôture à minuit UTC).
    - Sinon (paire ccxt) : on écarte la bougie du jour d'un actif coté le week-end.
    """
    if len(df) < 2:
        return df
    if session_end is not None:
        now = (now or pd.Timestamp.now(tz="UTC")).tz_convert(session_end.tz)
        # Marge après l'heure de clôture : la source publie encore un cours différé pendant quelques
        # minutes, qui n'est pas la clôture officielle.
        unfinished = df.index[-1].date() == session_end.date() and now < session_end + CLOSE_MARGIN
        return df.iloc[:-1] if unfinished else df
    # Heure de clôture inconnue : une bougie datée d'aujourd'hui n'est jamais tenue pour close.
    today = (now or pd.Timestamp.now(tz="UTC")).tz_convert("UTC").date()
    if df.index[-1].date() >= today:
        return df.iloc[:-1]
    return df


def fetch_closed_ohlcv(
    ticker: str,
    years: int | None = None,
    start: datetime | None = None,
    adjusted: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Comme `fetch_ohlcv`, mais sans la bougie d'une séance encore en cours."""
    df, source = fetch_ohlcv(ticker, years=years, start=start, adjusted=adjusted)
    return drop_unfinished_bar(df, get_metadata(ticker).get("session_end")), source
