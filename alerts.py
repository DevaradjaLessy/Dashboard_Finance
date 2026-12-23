"""Alertes paramétrables sur les actifs suivis.

Chaque règle porte sur un actif et un seuil. Elles sont vérifiées par le workflow
quotidien (`python main.py --alerts`) ou depuis le tableau de bord, et envoyées sur
Telegram. Pour rester utiles, les alertes sont rares par construction :
- une règle ne se déclenche qu'une fois par séance ;
- après un déclenchement, elle se tait pendant sa période de silence (7 jours par défaut).

Les règles sont enregistrées dans la base des recommandations (table `alert_rules`).
Elles ne contiennent que des symboles et des seuils, jamais vos positions. Le workflow
lit la base présente dans le dépôt : une règle ajoutée sur votre machine n'est vue par
lui qu'une fois `predictions_log.db` envoyé sur GitHub (git add, commit, push).

Non couvert, faute de source gratuite fiable : dates de publication de résultats,
dégradation des comptes en cours d'exercice, actualités « importantes ».
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

import database
from agents.quant_agent import compute_indicators
from config import get_settings
from data_provider import fetch_closed_ohlcv

KINDS = {
    "prix_au_dessus": "Cours au-dessus de",
    "prix_en_dessous": "Cours au-dessous de",
    "rsi_au_dessus": "RSI au-dessus de (surachat)",
    "rsi_en_dessous": "RSI au-dessous de (survente)",
    "croisement_haussier": "Le cours repasse au-dessus de sa moyenne 200 jours",
    "croisement_baissier": "Le cours passe sous sa moyenne 200 jours",
    "variation_inhabituelle": "Variation du jour supérieure à N fois l'ATR",
    "volume_anormal": "Volume supérieur à N fois sa moyenne de 20 séances",
    "repli_depuis_plus_haut": "Repli depuis le plus haut d'un an supérieur à N %",
}
NO_THRESHOLD = ("croisement_haussier", "croisement_baissier")

SCHEMA = """
CREATE TABLE IF NOT EXISTS alert_rules (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker        TEXT NOT NULL,
    kind          TEXT NOT NULL,
    threshold     REAL,
    cooldown_days INTEGER NOT NULL DEFAULT 7,
    note          TEXT NOT NULL DEFAULT '',
    active        INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alert_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_id    INTEGER NOT NULL REFERENCES alert_rules (id) ON DELETE CASCADE,
    bar_date   TEXT NOT NULL,                 -- séance qui a déclenché l'alerte
    message    TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (rule_id, bar_date)
);
"""


class Rule(BaseModel):
    id: int | None = None
    ticker: str
    kind: str
    threshold: float | None = None
    cooldown_days: int = 7
    note: str = ""
    active: bool = True


class AlertError(ValueError):
    """Règle refusée."""


@contextmanager
def _connect(db_path: Path | str | None):
    """Connexion à la base des recommandations, tables d'alertes créées au besoin."""
    with database.connect(db_path or get_settings().db_path) as conn:
        conn.executescript(SCHEMA)
        yield conn


def add_rule(rule: Rule, db_path: Path | str | None = None) -> int:
    if rule.kind not in KINDS:
        raise AlertError(f"type d'alerte inconnu : {rule.kind}")
    if rule.kind not in NO_THRESHOLD and (rule.threshold is None or rule.threshold <= 0):
        raise AlertError("cette alerte demande un seuil positif")
    if not rule.ticker.strip():
        raise AlertError("symbole manquant")
    with _connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO alert_rules (ticker, kind, threshold, cooldown_days, note, active, created_at) "
            "VALUES (?, ?, ?, ?, ?, 1, ?)",
            (rule.ticker.strip().upper(), rule.kind, None if rule.kind in NO_THRESHOLD else rule.threshold,
             max(int(rule.cooldown_days), 1), rule.note, datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        return cursor.lastrowid


def list_rules(db_path: Path | str | None = None) -> list[Rule]:
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM alert_rules ORDER BY ticker, id").fetchall()
    return [Rule(**{k: row[k] for k in Rule.model_fields}) for row in rows]


def delete_rule(rule_id: int, db_path: Path | str | None = None) -> None:
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM alert_events WHERE rule_id = ?", (rule_id,))
        conn.execute("DELETE FROM alert_rules WHERE id = ?", (rule_id,))


def recent_events(limit: int = 50, db_path: Path | str | None = None) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT e.bar_date, r.ticker, e.message FROM alert_events e JOIN alert_rules r ON r.id = e.rule_id "
            "ORDER BY e.bar_date DESC, e.id DESC LIMIT ?", (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def _num(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def evaluate(rule: Rule, data: pd.DataFrame) -> str | None:
    """Message d'alerte si la règle est vérifiée sur la dernière séance close, sinon None.

    `data` : cours enrichis des indicateurs (sortie de `compute_indicators`).
    """
    if len(data) < 2:
        return None
    last, previous = data.iloc[-1], data.iloc[-2]
    close, t, x = float(last["Close"]), rule.ticker, rule.threshold
    if rule.kind == "prix_au_dessus" and close > x:
        return f"{t} cote {_num(close)}, au-dessus de votre seuil de {_num(x)}."
    if rule.kind == "prix_en_dessous" and close < x:
        return f"{t} cote {_num(close)}, au-dessous de votre seuil de {_num(x)}."
    if rule.kind == "rsi_au_dessus" and pd.notna(last["rsi14"]) and last["rsi14"] > x:
        return f"{t} : RSI à {_num(last['rsi14'], 1)}, au-dessus de {_num(x, 0)} (surachat)."
    if rule.kind == "rsi_en_dessous" and pd.notna(last["rsi14"]) and last["rsi14"] < x:
        return f"{t} : RSI à {_num(last['rsi14'], 1)}, au-dessous de {_num(x, 0)} (survente)."
    if rule.kind in NO_THRESHOLD and pd.notna(last["sma200"]) and pd.notna(previous["sma200"]):
        above_now, above_before = close > last["sma200"], previous["Close"] > previous["sma200"]
        below_now, below_before = close < last["sma200"], previous["Close"] < previous["sma200"]
        if rule.kind == "croisement_haussier" and above_now and not above_before:
            return f"{t} repasse au-dessus de sa moyenne 200 jours ({_num(close)} contre {_num(last['sma200'])})."
        if rule.kind == "croisement_baissier" and below_now and not below_before:
            return f"{t} passe sous sa moyenne 200 jours ({_num(close)} contre {_num(last['sma200'])})."
    if rule.kind == "variation_inhabituelle" and pd.notna(previous["atr14"]) and previous["atr14"] > 0:
        move = close - float(previous["Close"])
        if abs(move) > x * previous["atr14"]:
            return (f"{t} : variation de {move / previous['Close'] * 100:+.1f} % sur la séance, soit "
                    f"{_num(abs(move) / previous['atr14'], 1)} fois son amplitude habituelle.").replace(".", ",", 1)
    if rule.kind == "volume_anormal":
        average = float(data["Volume"].iloc[-21:-1].mean())
        if average > 0 and last["Volume"] > x * average:
            return f"{t} : volume de {_num(last['Volume'] / average, 1)} fois sa moyenne de 20 séances."
    if rule.kind == "repli_depuis_plus_haut":
        import forecasting

        year = int(round(forecasting.bars_per_year(data["Close"]))) if len(data) > 30 else 252  # 365 séances pour une crypto
        high = float(data["Close"].tail(year).max())
        drop = (close / high - 1) * 100
        if drop < -x:
            return f"{t} est à {_num(drop, 1)} % de son plus haut d'un an ({_num(high)})."
    return None


def check_all(
    db_path: Path | str | None = None, fetch=None, today: date | None = None, deliver=None
) -> tuple[list[str], dict[str, str]]:
    """Vérifie toutes les règles actives.

    Args:
        deliver: fonction qui remet les messages (envoi Telegram) et renvoie True si
            l'envoi a réussi. Si elle échoue, rien n'est enregistré : les alertes seront
            représentées à la prochaine vérification au lieu d'être perdues puis tues
            pendant leur période de silence. Sans `deliver`, les alertes sont enregistrées
            (cas du tableau de bord, où elles s'affichent à l'écran).

    Returns:
        (nouveaux messages d'alerte, erreurs par actif).
    """
    fetch = fetch or (lambda ticker: fetch_closed_ohlcv(ticker, years=2)[0])
    today = today or datetime.now(timezone.utc).date()
    rules = [r for r in list_rules(db_path) if r.active]
    pending: list[tuple[int, str, str]] = []  # (règle, séance, message)
    messages, errors, cache = [], {}, {}
    for rule in rules:
        if rule.ticker not in cache:
            try:
                cache[rule.ticker] = compute_indicators(fetch(rule.ticker))
            except Exception as exc:
                errors[rule.ticker] = str(exc)
                cache[rule.ticker] = None
        data = cache[rule.ticker]
        if data is None:
            continue
        message = evaluate(rule, data)
        if message is None:
            continue
        bar_date = data.index[-1].strftime("%Y-%m-%d")
        with _connect(db_path) as conn:
            # Période de silence : pas de nouvelle alerte si la règle a parlé récemment.
            since = (date.fromisoformat(bar_date) - timedelta(days=rule.cooldown_days)).isoformat()
            recent = conn.execute(
                "SELECT 1 FROM alert_events WHERE rule_id = ? AND bar_date > ?", (rule.id, since)
            ).fetchone()
        if recent:
            continue
        pending.append((rule.id, bar_date, message))
        note = f" — {rule.note}" if rule.note else ""
        messages.append(f"{message} (séance du {bar_date}){note}")

    if messages and deliver is not None and not deliver(messages):
        errors["envoi"] = "les alertes n'ont pas pu être envoyées ; elles seront représentées à la prochaine vérification"
        return messages, errors
    with _connect(db_path) as conn:
        for rule_id, bar_date, message in pending:
            conn.execute(
                "INSERT OR IGNORE INTO alert_events (rule_id, bar_date, message, created_at) VALUES (?, ?, ?, ?)",
                (rule_id, bar_date, message, datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )
    return messages, errors


def portfolio_loss_alerts(summary, threshold_pct: float = 15.0) -> list[str]:
    """Positions dont la perte latente dépasse un seuil (portefeuille local uniquement)."""
    return [
        f"{p.ticker} : perte latente de {p.pnl_pct:.1f} %, au-delà de votre seuil de {threshold_pct:g} %.".replace(".", ",", 1)
        for p in summary.positions
        if p.quantity > 0 and p.pnl_pct is not None and p.pnl_pct < -threshold_pct
    ]
