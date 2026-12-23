"""Journal des fourchettes émises et contrôle a posteriori.

Chaque soir, les fourchettes annoncées pour les actifs suivis sont enregistrées avec la
version du modèle. À l'échéance, on regarde où le cours a réellement fini : dans la
fourchette, dessous ou dessus. La couverture réelle est comparée aux 80 % annoncés ;
un écart durable déclenche une alerte de dérive.

Deux règles d'honnêteté :
- le rendement réel est recalculé sur une série de cours retéléchargée (les cours
  ajustés changent après un dividende ou une division) et comparé aux bornes exprimées
  en pourcentage ;
- des prévisions quotidiennes à trois mois se recouvrent presque entièrement : le
  verdict de dérive ne compte que des prévisions espacées d'au moins un horizon.
"""

from __future__ import annotations

import math
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd

from config import get_settings

MAX_EXIT_GAP_DAYS = 6  # au-delà, pas de séance assez proche de l'échéance pour juger
TARGET_COVERAGE = 0.80
MIN_INDEPENDENT = 20  # en dessous, trop tôt pour parler de dérive
DRIFT_P_VALUE = 0.01

SCHEMA = """
CREATE TABLE IF NOT EXISTS range_forecasts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker        TEXT NOT NULL,
    made_on       TEXT NOT NULL,      -- séance de la prévision
    horizon       TEXT NOT NULL,      -- « 1 mois », …
    target_date   TEXT NOT NULL,      -- échéance
    price         REAL NOT NULL,
    low_pct       REAL NOT NULL,
    high_pct      REAL NOT NULL,
    model         TEXT NOT NULL,      -- nom et version du modèle
    role          TEXT NOT NULL DEFAULT 'champion',   -- champion (affiché) ou challenger (en observation)
    regime        TEXT,
    created_at    TEXT NOT NULL,
    outcome_date  TEXT,
    return_pct    REAL,
    result        TEXT,               -- dedans / sous / dessus
    UNIQUE (ticker, made_on, horizon, model)
);
CREATE INDEX IF NOT EXISTS idx_range_due ON range_forecasts (result, target_date);
"""


@contextmanager
def _connect(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path or get_settings().db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def record(ticker: str, made_on: str, price: float, ranges: list[dict], model: str, role: str = "champion",
           regime: str | None = None, db_path: Path | str | None = None) -> int:
    """Enregistre les fourchettes d'un actif pour une séance. Renvoie le nombre de lignes nouvelles.

    Args:
        ranges: [{"horizon", "calendar_days", "low_pct", "high_pct"}, …].
    """
    start = date.fromisoformat(made_on)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    added = 0
    with _connect(db_path) as conn:
        for r in ranges:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO range_forecasts (ticker, made_on, horizon, target_date, price, low_pct, high_pct, "
                "model, role, regime, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ticker.upper(), made_on, r["horizon"], (start + timedelta(days=int(r["calendar_days"]))).isoformat(),
                 float(price), float(r["low_pct"]), float(r["high_pct"]), model, role, regime, now),
            )
            added += cursor.rowcount
    return added


def evaluate_due(fetch: Callable[[str], pd.Series], db_path: Path | str | None = None,
                 today: date | None = None) -> tuple[int, dict[str, str]]:
    """Juge les prévisions arrivées à échéance.

    Args:
        fetch: fonction ticker -> série des clôtures (séances terminées), indexée par date.

    Returns:
        (nombre de prévisions jugées, erreurs par actif).
    """
    today = today or datetime.now(timezone.utc).date()
    judged, errors = 0, {}
    with _connect(db_path) as conn:
        due = conn.execute(
            "SELECT * FROM range_forecasts WHERE result IS NULL AND target_date <= ? ORDER BY ticker", (today.isoformat(),)
        ).fetchall()
        cache: dict[str, pd.Series | None] = {}
        for row in due:
            ticker = row["ticker"]
            if ticker not in cache:
                try:
                    cache[ticker] = fetch(ticker)
                except Exception as exc:
                    errors[ticker] = str(exc)
                    cache[ticker] = None
            close = cache[ticker]
            if close is None or close.empty:
                continue
            start, target = pd.Timestamp(row["made_on"]), pd.Timestamp(row["target_date"])
            after = close.loc[close.index >= target]
            entry = close.loc[close.index <= start]
            if after.empty or entry.empty:
                continue  # échéance pas encore cotée, ou série trop courte
            if (after.index[0] - target).days > MAX_EXIT_GAP_DAYS or (start - entry.index[-1]).days > MAX_EXIT_GAP_DAYS:
                conn.execute("UPDATE range_forecasts SET result = 'injugeable', outcome_date = ? WHERE id = ?",
                             (after.index[0].strftime("%Y-%m-%d"), row["id"]))
                continue
            realized = (float(after.iloc[0]) / float(entry.iloc[-1]) - 1) * 100
            result = "sous" if realized < row["low_pct"] else "dessus" if realized > row["high_pct"] else "dedans"
            conn.execute(
                "UPDATE range_forecasts SET outcome_date = ?, return_pct = ?, result = ? WHERE id = ?",
                (after.index[0].strftime("%Y-%m-%d"), round(realized, 4), result, row["id"]),
            )
            judged += 1
    return judged, errors


def _binomial_two_sided(k: int, n: int, p: float) -> float:
    """Probabilité, si la couverture vraie vaut p, d'observer un écart au moins aussi grand que k sur n."""
    def pmf(i: int) -> float:
        return math.comb(n, i) * p**i * (1 - p) ** (n - i)

    observed = pmf(k)
    return min(1.0, sum(pmf(i) for i in range(n + 1) if pmf(i) <= observed * (1 + 1e-9)))


def _independent(rows: list[sqlite3.Row]) -> list[sqlite3.Row]:
    """Par actif, ne garde que des prévisions dont les fenêtres ne se recouvrent pas."""
    kept, last_end = [], {}
    for row in sorted(rows, key=lambda r: (r["ticker"], r["made_on"])):
        if row["ticker"] not in last_end or row["made_on"] >= last_end[row["ticker"]]:
            kept.append(row)
            last_end[row["ticker"]] = row["target_date"]
    return kept


DEFAULT_SAME_DATE_CORRELATION = 0.25  # retenue tant que le journal est trop court pour la mesurer
MIN_DATES_TO_MEASURE = 8


def design_effect(rows: list[sqlite3.Row]) -> float:
    """De combien diviser le nombre de prévisions pour tenir compte des actifs jugés aux mêmes dates.

    Des fourchettes émises le même jour sur des actifs corrélés réussissent ou échouent souvent
    ensemble : dix actifs un même jour n'apportent pas dix observations indépendantes. Le facteur est
    1 + (m − 1) × ρ, où m est le nombre moyen d'actifs par date et ρ la corrélation, entre actifs d'une
    même date, du fait d'être « dedans » (estimée par analyse de variance, jamais négative).
    """
    groups: dict[str, list[int]] = {}
    for row in rows:
        groups.setdefault(row["made_on"], []).append(int(row["result"] == "dedans"))
    total, k = sum(len(g) for g in groups.values()), len(groups)
    if k == 0 or total == k:
        return 1.0  # un seul actif par date : rien à corriger
    average = total / k
    rho = DEFAULT_SAME_DATE_CORRELATION
    if k >= MIN_DATES_TO_MEASURE:
        mean = sum(sum(g) for g in groups.values()) / total
        between = sum(len(g) * (sum(g) / len(g) - mean) ** 2 for g in groups.values()) / (k - 1)
        within = sum(sum((x - sum(g) / len(g)) ** 2 for x in g) for g in groups.values()) / (total - k)
        m0 = (total - sum(len(g) ** 2 for g in groups.values()) / total) / (k - 1)
        denominator = between + (m0 - 1) * within
        rho = min(max((between - within) / denominator, 0.0), 1.0) if denominator > 0 else 0.0
    return 1.0 + (average - 1) * rho


def calibration(db_path: Path | str | None = None, role: str = "champion") -> list[dict]:
    """Couverture réelle des fourchettes jugées, par modèle et par horizon, avec verdict de dérive.

    Verdicts : « trop tôt » (moins de MIN_INDEPENDENT prévisions indépendantes), « conforme »,
    « dérive » (écart aux 80 % annoncés trop grand pour être dû au hasard).
    """
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM range_forecasts WHERE role = ? AND result IN ('dedans', 'sous', 'dessus')", (role,)
        ).fetchall()
        waiting = {(r["model"], r["horizon"]): r["n"] for r in conn.execute(
            "SELECT model, horizon, COUNT(*) AS n FROM range_forecasts WHERE role = ? AND result IS NULL GROUP BY model, horizon",
            (role,))}
    groups: dict[tuple[str, str], list[sqlite3.Row]] = {}
    for row in rows:
        groups.setdefault((row["model"], row["horizon"]), []).append(row)
    out = []
    for key in sorted(set(groups) | set(waiting)):
        judged = groups.get(key, [])
        independent = _independent(judged)
        n, n_kept = len(judged), len(independent)
        inside = sum(r["result"] == "dedans" for r in judged)
        inside_kept = sum(r["result"] == "dedans" for r in independent)
        # Le test compte des observations indépendantes : fenêtres sans recouvrement (ci-dessus), puis
        # réduction pour les actifs jugés aux mêmes dates. Sans elle, les fausses alertes de dérive se
        # multiplient à mesure que la liste de suivi grandit.
        n_ind = int(n_kept / design_effect(independent)) if n_kept else 0
        inside_ind = round(inside_kept / n_kept * n_ind) if n_kept else 0
        p_value = _binomial_two_sided(inside_ind, n_ind, TARGET_COVERAGE) if n_ind else None
        if n_ind < MIN_INDEPENDENT:
            verdict = "trop tôt"
        else:
            verdict = "dérive" if p_value < DRIFT_P_VALUE else "conforme"
        out.append({
            "model": key[0], "horizon": key[1], "n": n, "n_independent": n_ind, "waiting": waiting.get(key, 0),
            "coverage_pct": round(100 * inside / n, 1) if n else None,
            "below_pct": round(100 * sum(r["result"] == "sous" for r in judged) / n, 1) if n else None,
            "above_pct": round(100 * sum(r["result"] == "dessus" for r in judged) / n, 1) if n else None,
            "coverage_independent_pct": round(100 * inside_ind / n_ind, 1) if n_ind else None,
            "p_value": round(p_value, 4) if p_value is not None else None,
            "verdict": verdict,
        })
    return out


def drift_messages(db_path: Path | str | None = None) -> list[str]:
    """Phrases d'alerte pour chaque couple (modèle, horizon) en dérive."""
    return [
        f"Dérive du modèle {c['model']} à {c['horizon']} : {c['coverage_independent_pct']} % des fourchettes ont contenu "
        f"le cours ({c['n_independent']} prévisions indépendantes) pour 80 % annoncés."
        for c in calibration(db_path) if c["verdict"] == "dérive"
    ]
