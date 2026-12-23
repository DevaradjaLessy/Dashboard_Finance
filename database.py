"""Journal des recommandations et auto-évaluation (SQLite).

Chaque recommandation est enregistrée avec ses chiffres d'origine. Deux lignes
d'évaluation « en attente » sont créées en même temps (7 jours et 30 jours). Quand
l'échéance est passée, `evaluate_due` télécharge les cours et tranche :

- INVESTIR : GAGNANT si le cours a monté ET que l'invalidation n'a jamais été touchée ;
- VENDRE   : GAGNANT si le cours a baissé ET que l'invalidation n'a jamais été touchée ;
- ATTENDRE : GAGNANT si le mouvement est resté dans la bande neutre calculée le jour
  du conseil (mouvement absolu médian de l'actif sur cet horizon).

Une seule recommandation par actif et par séance est comptée : relancer dix fois
l'analyse le même jour ne doit pas fabriquer dix observations.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd

from config import get_settings

log = logging.getLogger(__name__)

HORIZONS = (7, 30)
MAX_EXIT_GAP_DAYS = 6
SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at           TEXT    NOT NULL,              -- horodatage UTC de l'analyse
    ticker               TEXT    NOT NULL,
    asset_name           TEXT,
    verdict              TEXT    NOT NULL CHECK (verdict IN ('INVESTIR', 'VENDRE', 'ATTENDRE')),
    confidence           INTEGER NOT NULL CHECK (confidence BETWEEN 0 AND 100),
    entry_date           TEXT    NOT NULL,              -- date de la dernière séance utilisée
    entry_price          REAL    NOT NULL,
    invalidation_price   REAL,                          -- NULL pour ATTENDRE
    invalidation_rule    TEXT,                          -- ex. 'achat_atr_2x'
    position_size_pct    REAL,
    prob_up_7d           REAL,                          -- probabilités et rendements en %
    prob_up_30d          REAL,
    avg_return_7d        REAL,
    avg_return_30d       REAL,
    n_analogs            INTEGER,
    neutral_band_7d_pct  REAL,
    neutral_band_30d_pct REAL,
    models               TEXT,                          -- modèle utilisé par chaque agent
    quant_json           TEXT,
    news_json            TEXT,
    risk_json            TEXT,
    decision_json        TEXT,
    report_md            TEXT,
    UNIQUE (ticker, entry_date)
);

CREATE TABLE IF NOT EXISTS evaluations (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id    INTEGER NOT NULL REFERENCES predictions (id) ON DELETE CASCADE,
    horizon_days     INTEGER NOT NULL CHECK (horizon_days IN (7, 30)),
    due_date         TEXT    NOT NULL,                  -- entry_date + horizon
    evaluated_at     TEXT,                              -- NULL tant que non évaluée
    exit_date        TEXT,
    exit_price       REAL,
    return_pct       REAL,
    invalidation_hit INTEGER,                           -- 1 si le seuil a été touché en route
    outcome          TEXT CHECK (outcome IN ('GAGNANT', 'PERDANT')),
    UNIQUE (prediction_id, horizon_days)
);

CREATE INDEX IF NOT EXISTS idx_evaluations_pending ON evaluations (due_date) WHERE outcome IS NULL;

CREATE VIEW IF NOT EXISTS v_performance AS
SELECT p.verdict,
       e.horizon_days,
       COUNT(*)                                                         AS n_evaluees,
       SUM(e.outcome = 'GAGNANT')                                       AS n_gagnantes,
       ROUND(100.0 * SUM(e.outcome = 'GAGNANT') / COUNT(*), 1)          AS taux_reussite_pct,
       ROUND(AVG(e.return_pct), 2)                                      AS rendement_moyen_pct
FROM evaluations e
JOIN predictions p ON p.id = e.prediction_id
WHERE e.outcome IS NOT NULL
GROUP BY p.verdict, e.horizon_days;
"""


@contextmanager
def connect(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Ouvre la base (créée au besoin), valide à la sortie, annule en cas d'erreur."""
    path = Path(db_path or get_settings().db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def find_prediction(ticker: str, entry_date: str, db_path: Path | str | None = None) -> int | None:
    """Identifiant de la recommandation déjà enregistrée pour cet actif et cette séance."""
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM predictions WHERE ticker = ? AND entry_date = ?", (ticker, entry_date)
        ).fetchone()
    return row["id"] if row else None


def save_prediction(record: dict, db_path: Path | str | None = None) -> tuple[int, bool]:
    """Enregistre une recommandation et crée ses deux évaluations en attente.

    Returns:
        (identifiant, True si la ligne vient d'être créée). Si une recommandation
        existe déjà pour cet actif et cette séance, elle est conservée telle quelle.
    """
    columns = [
        "created_at", "ticker", "asset_name", "verdict", "confidence", "entry_date",
        "entry_price", "invalidation_price", "invalidation_rule", "position_size_pct",
        "prob_up_7d", "prob_up_30d", "avg_return_7d", "avg_return_30d", "n_analogs",
        "neutral_band_7d_pct", "neutral_band_30d_pct", "models", "quant_json",
        "news_json", "risk_json", "decision_json", "report_md",
    ]
    record = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    with connect(db_path) as conn:
        # INSERT OR IGNORE : la contrainte UNIQUE (ticker, entry_date) tranche, même si
        # deux exécutions écrivent en même temps.
        cursor = conn.execute(
            f"INSERT OR IGNORE INTO predictions ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})",
            [record.get(c) for c in columns],
        )
        if cursor.rowcount == 0:
            existing = conn.execute(
                "SELECT id FROM predictions WHERE ticker = ? AND entry_date = ?",
                (record["ticker"], record["entry_date"]),
            ).fetchone()
            return existing["id"], False
        prediction_id = cursor.lastrowid
        entry = date.fromisoformat(record["entry_date"])
        conn.executemany(
            "INSERT INTO evaluations (prediction_id, horizon_days, due_date) VALUES (?, ?, ?)",
            [(prediction_id, h, (entry + timedelta(days=h)).isoformat()) for h in HORIZONS],
        )
    return prediction_id, True


def judge(
    verdict: str, return_pct: float, invalidation_hit: bool, neutral_band_pct: float | None
) -> str:
    """Règle de décision GAGNANT / PERDANT (voir l'en-tête du fichier)."""
    if verdict == "INVESTIR":
        won = return_pct > 0 and not invalidation_hit
    elif verdict == "VENDRE":
        won = return_pct < 0 and not invalidation_hit
    else:  # ATTENDRE
        won = neutral_band_pct is not None and abs(return_pct) <= neutral_band_pct
    return "GAGNANT" if won else "PERDANT"


def evaluate_due(
    fetch: Callable[..., tuple[pd.DataFrame, str]] | None = None,
    today: date | None = None,
    db_path: Path | str | None = None,
) -> list[dict]:
    """Évalue toutes les recommandations dont l'échéance (7 j ou 30 j) est atteinte.

    Une évaluation reste en attente tant qu'aucune séance n'existe à l'échéance ou
    après (week-end, jour férié, données indisponibles).

    Returns:
        La liste des évaluations tranchées pendant cet appel.
    """
    if fetch is None:
        from data_provider import fetch_ohlcv as fetch
    today = today or datetime.now(timezone.utc).date()

    with connect(db_path) as conn:
        pending = conn.execute(
            """
            SELECT e.id AS eval_id, e.horizon_days, e.due_date, p.*
            FROM evaluations e JOIN predictions p ON p.id = e.prediction_id
            WHERE e.outcome IS NULL AND e.due_date <= ?
            ORDER BY p.ticker, e.due_date
            """,
            (today.isoformat(),),
        ).fetchall()

    prices: dict[str, pd.DataFrame | None] = {}
    done: list[dict] = []
    for row in pending:
        ticker = row["ticker"]
        entry_date = pd.Timestamp(row["entry_date"])
        if ticker not in prices:
            earliest = min(pd.Timestamp(r["entry_date"]) for r in pending if r["ticker"] == ticker)
            try:
                prices[ticker], _ = fetch(ticker, start=(earliest - pd.Timedelta(days=7)).to_pydatetime())
            except Exception as exc:
                log.warning("évaluation reportée pour %s : %s", ticker, exc)
                prices[ticker] = None
        df = prices[ticker]
        if df is None:
            continue

        due = pd.Timestamp(row["due_date"])
        after_due = df.loc[df.index >= due]
        # Séance d'échéance pas encore terminée : on attend le lendemain pour
        # disposer d'un cours de clôture définitif.
        if after_due.empty or after_due.index[0].date() >= today:
            continue
        # Cotation interrompue : si la première séance disponible est trop loin de
        # l'échéance, elle ne mesure plus l'horizon annoncé. Même tolérance que le
        # calcul des probabilités (quant_agent.MAX_FORWARD_GAP_DAYS).
        if (after_due.index[0] - due).days > MAX_EXIT_GAP_DAYS:
            log.warning("%s : pas de cotation proche de l'échéance du %s", ticker, row["due_date"])
            continue
        exit_date = after_due.index[0]
        exit_price = float(after_due["Close"].iloc[0])

        # Le rendement se mesure entre deux clôtures de la MÊME série téléchargée
        # aujourd'hui. Les cours passés sont recalculés après chaque dividende ou
        # division d'actions : comparer le cours stocké le jour du conseil à une
        # série recalculée fabriquerait de fausses pertes. Le seuil d'invalidation
        # est remis à la même échelle. Sans cotation à la date d'entrée (cas rare),
        # on se rabat sur le cours stocké.
        entry_price = float(row["entry_price"])
        invalidation = row["invalidation_price"]
        if entry_date in df.index:
            series_entry = float(df.loc[entry_date, "Close"])
            if invalidation is not None:
                invalidation = invalidation * series_entry / entry_price
            entry_price = series_entry

        window = df.loc[(df.index > entry_date) & (df.index <= exit_date)]
        hit = False
        if invalidation is not None and not window.empty:
            if row["verdict"] == "INVESTIR":
                hit = bool(window["Low"].min() <= invalidation)
            elif row["verdict"] == "VENDRE":
                hit = bool(window["High"].max() >= invalidation)

        return_pct = (exit_price / entry_price - 1) * 100
        band = row["neutral_band_7d_pct"] if row["horizon_days"] == 7 else row["neutral_band_30d_pct"]
        outcome = judge(row["verdict"], return_pct, hit, band)

        with connect(db_path) as conn:
            conn.execute(
                """
                UPDATE evaluations
                SET evaluated_at = ?, exit_date = ?, exit_price = ?, return_pct = ?,
                    invalidation_hit = ?, outcome = ?
                WHERE id = ?
                """,
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    exit_date.strftime("%Y-%m-%d"),
                    exit_price,
                    round(return_pct, 3),
                    int(hit),
                    outcome,
                    row["eval_id"],
                ),
            )
        done.append(
            {
                "ticker": ticker,
                "verdict": row["verdict"],
                "entry_date": row["entry_date"],
                "horizon_days": row["horizon_days"],
                "return_pct": round(return_pct, 2),
                "invalidation_hit": hit,
                "outcome": outcome,
            }
        )
    return done


def performance(db_path: Path | str | None = None) -> dict:
    """Taux de réussite réel du système.

    Returns:
        {"global": {7: {...}, 30: {...}}, "par_verdict": [...], "en_attente": n}
    """
    with connect(db_path) as conn:
        by_verdict = [dict(r) for r in conn.execute("SELECT * FROM v_performance ORDER BY horizon_days, verdict")]
        overall = conn.execute(
            """
            SELECT horizon_days, COUNT(*) AS n, SUM(outcome = 'GAGNANT') AS wins
            FROM evaluations WHERE outcome IS NOT NULL GROUP BY horizon_days
            """
        ).fetchall()
        waiting = conn.execute("SELECT COUNT(*) AS n FROM evaluations WHERE outcome IS NULL").fetchone()["n"]

    summary = {}
    for row in overall:
        n, wins = row["n"], row["wins"] or 0
        summary[row["horizon_days"]] = {
            "n": n,
            "gagnantes": wins,
            "taux_reussite_pct": round(100 * wins / n, 1) if n else None,
        }
    return {"global": summary, "par_verdict": by_verdict, "en_attente": waiting}


def list_predictions(limit: int = 200, db_path: Path | str | None = None) -> list[dict]:
    """Recommandations récentes avec leur résultat à 7 et 30 jours (colonnes légères)."""
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.created_at, p.ticker, p.asset_name, p.verdict, p.confidence,
                   p.entry_date, p.entry_price, p.invalidation_price, p.position_size_pct,
                   p.prob_up_7d, p.prob_up_30d, p.n_analogs,
                   e7.outcome  AS outcome_7d,  e7.return_pct  AS return_7d_pct,
                   e30.outcome AS outcome_30d, e30.return_pct AS return_30d_pct
            FROM predictions p
            LEFT JOIN evaluations e7  ON e7.prediction_id  = p.id AND e7.horizon_days  = 7
            LEFT JOIN evaluations e30 ON e30.prediction_id = p.id AND e30.horizon_days = 30
            ORDER BY p.entry_date DESC, p.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_prediction(prediction_id: int, db_path: Path | str | None = None) -> dict | None:
    """Recommandation complète (rapport et sorties des agents inclus)."""
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
    return dict(row) if row else None


EXTRA_SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    subject    TEXT NOT NULL,      -- actif ou agent concerné
    message    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_cache (
    ticker     TEXT NOT NULL,
    entry_date TEXT NOT NULL,      -- séance analysée
    role       TEXT NOT NULL,      -- news ou risk
    model      TEXT NOT NULL,
    payload    TEXT NOT NULL,      -- sortie de l'agent, en JSON
    created_at TEXT NOT NULL,
    PRIMARY KEY (ticker, entry_date, role)
);
"""


def record_incident(subject: str, message: str, db_path: Path | str | None = None) -> None:
    """Garde une trace d'une panne ou d'un repli, pour l'afficher (le journal GitHub n'est pas toujours lu).
    Ne lève jamais d'erreur."""
    try:
        with connect(db_path) as conn:
            conn.executescript(EXTRA_SCHEMA)
            conn.execute("INSERT INTO incidents (created_at, subject, message) VALUES (?, ?, ?)",
                         (datetime.now(timezone.utc).isoformat(timespec="seconds"), subject, message[:600]))
    except Exception as exc:
        log.warning("incident non enregistré (%s)", exc)


def recent_incidents(limit: int = 10, db_path: Path | str | None = None) -> list[dict]:
    try:
        with connect(db_path) as conn:
            conn.executescript(EXTRA_SCHEMA)
            rows = conn.execute("SELECT created_at, subject, message FROM incidents ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def cache_get(ticker: str, entry_date: str, role: str, db_path: Path | str | None = None) -> str | None:
    """Sortie déjà obtenue (et payée) d'un agent pour cette séance, ou None."""
    try:
        with connect(db_path) as conn:
            conn.executescript(EXTRA_SCHEMA)
            row = conn.execute("SELECT payload FROM agent_cache WHERE ticker = ? AND entry_date = ? AND role = ?",
                               (ticker.upper(), entry_date, role)).fetchone()
        return row["payload"] if row else None
    except Exception:
        return None


def cache_put(ticker: str, entry_date: str, role: str, model: str, payload: str, db_path: Path | str | None = None) -> None:
    try:
        with connect(db_path) as conn:
            conn.executescript(EXTRA_SCHEMA)
            conn.execute("INSERT OR REPLACE INTO agent_cache (ticker, entry_date, role, model, payload, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                         (ticker.upper(), entry_date, role, model, payload, datetime.now(timezone.utc).isoformat(timespec="seconds")))
    except Exception as exc:
        log.warning("étape non mise en réserve (%s)", exc)


CACHE_KEEP_DAYS = 3  # une réserve plus ancienne ne sert plus : la séance est passée


def cache_clear(ticker: str, entry_date: str, db_path: Path | str | None = None) -> None:
    """Vide la réserve d'une analyse enregistrée (son contenu est désormais dans `predictions`) et les
    réserves périmées, puis rend au disque la place libérée. La base est versionnée dans le dépôt :
    sans cela chaque analyse y laisserait deux fois ses textes, pour toujours. Ne lève jamais d'erreur."""
    try:
        limit = (datetime.now(timezone.utc) - timedelta(days=CACHE_KEEP_DAYS)).isoformat(timespec="seconds")
        with connect(db_path) as conn:
            conn.executescript(EXTRA_SCHEMA)
            conn.execute("DELETE FROM agent_cache WHERE (ticker = ? AND entry_date = ?) OR created_at < ?",
                         (ticker.upper(), entry_date, limit))
            free = conn.execute("PRAGMA freelist_count").fetchone()[0] * conn.execute("PRAGMA page_size").fetchone()[0]
        if free > 64 * 1024:
            conn = sqlite3.connect(Path(db_path or get_settings().db_path))
            try:
                conn.execute("VACUUM")
            finally:
                conn.close()
    except Exception as exc:
        log.warning("réserve non vidée (%s)", exc)


def last_entry_date(ticker: str, db_path: Path | str | None = None) -> str | None:
    """Séance de la dernière analyse enregistrée pour cet actif, ou None."""
    with connect(db_path) as conn:
        row = conn.execute("SELECT MAX(entry_date) AS d FROM predictions WHERE ticker = ?", (ticker.upper(),)).fetchone()
    return row["d"] if row else None


def latest_per_ticker(db_path: Path | str | None = None) -> list[dict]:
    """Dernière recommandation complète de chaque actif (pour la page HTML)."""
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT p.* FROM predictions p
            JOIN (SELECT ticker, MAX(entry_date) AS d FROM predictions GROUP BY ticker) last
              ON last.ticker = p.ticker AND last.d = p.entry_date
            ORDER BY p.ticker
            """
        ).fetchall()
    return [dict(r) for r in rows]
