"""Deuxième source de cours quotidiens : Stooq (gratuit, sans compte).

Rôle prévu : secours quand la source principale (Yahoo) est en panne, et contrôle croisé de la dernière
clôture. Deux règles de prudence :

- Jamais de mélange dans une même série : les deux sources ne corrigent pas dividendes et divisions de la
  même façon. Une série de secours remplace la série entière ; le contrôle croisé ne compare que des
  clôtures de même date.
- Rien n'est tenu pour acquis : la correspondance des symboles et le format de réponse sont vérifiés par
  `probe`, dont le résultat est publié avec la page. Tant que cette sonde n'a pas montré que la source
  répond et concorde, elle n'entre dans aucun calcul.

État au 24 décembre 2026 : essai fait depuis GitHub Actions, sur huit actifs. Stooq a répondu à chaque fois
par une page de vérification de navigateur (« This site requires JavaScript to verify your browser »),
c'est-à-dire une protection contre les automates. Elle n'est pas contournée : la source n'est donc pas
utilisée, et l'essai est arrêté par défaut (STOOQ_PROBE=1 pour le refaire).
"""

from __future__ import annotations

import io
import logging
import re

import pandas as pd
import requests

log = logging.getLogger(__name__)

URL = "https://stooq.com/q/d/l/"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; copilote-marche)"}
# Suffixe de place chez Yahoo -> suffixe chez Stooq.
SUFFIXES = {"PA": "fr", "DE": "de", "L": "uk", "AS": "nl", "MI": "it", "SW": "ch", "MC": "es", "BR": "be", "ST": "se", "HE": "fi"}
INDICES = {"^GSPC": "^spx", "^DJI": "^dji", "^IXIC": "^ndq", "^FCHI": "^cac", "^GDAXI": "^dax", "^FTSE": "^ukx", "^N225": "^nkx",
           "^STOXX50E": "^sx5e", "^VIX": "^vix"}
PROBE_SYMBOLS = ("SPY", "AAPL", "MC.PA", "^GSPC", "^FCHI", "BTC-USD", "EURUSD=X", "GC=F")


class StooqError(RuntimeError):
    """La deuxième source n'a pas donné de cours exploitables."""


def symbol(ticker: str) -> str | None:
    """Symbole Stooq d'un symbole Yahoo, ou None si aucune correspondance n'est connue."""
    ticker = ticker.strip().upper()
    if ticker in INDICES:
        return INDICES[ticker]
    if ticker.startswith("^"):
        return None
    if ticker.endswith("=X") and len(ticker) == 8:
        return ticker[:6].lower()  # EURUSD=X -> eurusd
    if ticker.endswith("=F"):
        return ticker[:-2].lower() + ".f"  # GC=F -> gc.f
    if re.fullmatch(r"[A-Z0-9]{2,10}-(USD|EUR)", ticker):
        return ticker.split("-")[0].lower() + ".v" if ticker.endswith("-USD") else None  # BTC-USD -> btc.v
    if "." in ticker:
        name, suffix = ticker.rsplit(".", 1)
        return f"{name.lower()}.{SUFFIXES[suffix]}" if suffix in SUFFIXES else None
    return ticker.lower() + ".us"  # action ou fonds coté aux États-Unis


def parse(text: str) -> pd.DataFrame:
    """Cours quotidiens d'une réponse Stooq (CSV : Date, Open, High, Low, Close, Volume)."""
    head = text.lstrip()[:200]
    if not head.lower().startswith("date,"):
        # Page web à la place des cours (blocage des automates, clé exigée, limite atteinte) : on en garde le texte lisible.
        visible = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text))).strip()
        raise StooqError("réponse inattendue : " + (visible[:260] or re.sub(r"\s+", " ", head)[:90]))
    frame = pd.read_csv(io.StringIO(text))
    if "Date" not in frame.columns or "Close" not in frame.columns or frame.empty:
        raise StooqError("aucune ligne de cours")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date", "Close"]).set_index("Date").sort_index()
    if frame.empty:
        raise StooqError("aucune ligne de cours lisible")
    return frame


def fetch(ticker: str, timeout: int = 20, get=None) -> pd.DataFrame:
    """Cours quotidiens de l'actif chez Stooq.

    Raises:
        StooqError: symbole sans correspondance, source injoignable, réponse sans cours.
    """
    name = symbol(ticker)
    if name is None:
        raise StooqError("aucune correspondance de symbole")
    try:
        response = (get or requests.get)(URL, params={"s": name, "i": "d"}, headers=HEADERS, timeout=timeout)
    except requests.RequestException as exc:
        raise StooqError(f"source injoignable ({type(exc).__name__})") from exc
    if response.status_code != 200:
        raise StooqError(f"réponse HTTP {response.status_code}")
    return parse(response.text)


def probe(reference: dict[str, tuple[str, float]], tickers=PROBE_SYMBOLS, get=None) -> list[dict]:
    """Essai de la deuxième source sur quelques actifs, comparé à la clôture de la source principale.

    Args:
        reference: par symbole, (date, clôture) de la dernière séance close selon la source principale.

    Returns:
        Une ligne par actif : symbole Stooq, état (« concorde », « écart », « date différente », ou la raison de
        l'échec), nombre de lignes, date et clôture lues, écart en % avec la source principale à la même date.
    """
    out = []
    for ticker in tickers:
        line = {"ticker": ticker, "stooq": symbol(ticker), "status": "", "rows": 0, "date": None, "close": None, "diff_pct": None}
        try:
            frame = fetch(ticker, get=get)
            line["rows"] = int(len(frame))
            line["date"], line["close"] = frame.index[-1].strftime("%Y-%m-%d"), float(frame["Close"].iloc[-1])
            day, value = reference.get(ticker, (None, None))
            if day is None or not value:
                line["status"] = "lu, sans point de comparaison"
            else:
                same = frame.loc[frame.index == pd.Timestamp(day), "Close"]
                if same.empty:
                    line["status"] = "date différente"
                else:
                    line["diff_pct"] = round((float(same.iloc[-1]) / value - 1) * 100, 2)
                    line["status"] = "concorde" if abs(line["diff_pct"]) <= 0.5 else "écart"
        except StooqError as exc:
            line["status"] = str(exc)[:300]
        except Exception as exc:  # la sonde ne doit jamais faire tomber la construction de la page
            line["status"] = f"erreur ({type(exc).__name__})"
        out.append(line)
    return out
