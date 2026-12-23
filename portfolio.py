"""Portefeuille : journal de transactions, positions, valorisation et performance.

Tout part d'un journal de transactions (achats, ventes, dividendes) tenu dans un
fichier SQLite LOCAL, `portfolio.db`, qui n'est jamais envoyé sur GitHub. Positions,
prix de revient et performances en sont déduits : rien d'autre n'est stocké.

Conventions :
- prix de revient : méthode du coût moyen pondéré, frais d'achat inclus ;
- chaque opération est convertie dans la devise du portefeuille au taux du jour de
  l'opération, si bien que l'effet de change fait partie de la performance ;
- les positions sont valorisées aux cours réellement cotés (non ajustés des
  dividendes) : les dividendes sont comptés à part, à partir du journal ;
- les cours fournis par la source sont recalculés après chaque division d'actions :
  les opérations antérieures à une division sont donc converties automatiquement
  (quantité multipliée, cours divisé), sans toucher au journal que vous avez saisi.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from pydantic import BaseModel

from config import Settings, get_settings
from data_provider import fetch_closed_ohlcv, get_metadata

log = logging.getLogger(__name__)

KINDS = ("ACHAT", "VENTE", "DIVIDENDE")
STALE_DAYS = 7  # au-delà, un cours est signalé comme périmé
LATE_DAYS = 4  # retard, par rapport à l'actif le plus à jour, qui mérite d'être signalé
CLASS_LABELS = {
    "EQUITY": "Actions",
    "ETF": "ETF",
    "MUTUALFUND": "Fonds",
    "CRYPTOCURRENCY": "Crypto",
    "FUTURE": "Matières premières",
    "CURRENCY": "Devises",
    "INDEX": "Indices",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,                       -- AAAA-MM-JJ
    ticker     TEXT NOT NULL,
    kind       TEXT NOT NULL CHECK (kind IN ('ACHAT', 'VENTE', 'DIVIDENDE')),
    quantity   REAL NOT NULL DEFAULT 0,             -- 0 pour un dividende
    price      REAL NOT NULL,                       -- cours unitaire ; montant total pour un dividende
    fees       REAL NOT NULL DEFAULT 0,
    currency   TEXT NOT NULL,                       -- devise de cotation de l'actif
    note       TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

-- Fiche de chaque actif, complétée à la main : ces informations (secteur, zone,
-- frais d'un ETF) ne sont pas disponibles de façon fiable dans les données gratuites.
CREATE TABLE IF NOT EXISTS assets (
    ticker      TEXT PRIMARY KEY,
    name        TEXT NOT NULL DEFAULT '',
    asset_class TEXT NOT NULL DEFAULT '',
    sector      TEXT NOT NULL DEFAULT '',
    zone        TEXT NOT NULL DEFAULT '',
    ter_pct     REAL,                                -- frais annuels d'un ETF, en %
    note        TEXT NOT NULL DEFAULT ''
);
"""


class PortfolioError(ValueError):
    """Opération refusée (saisie incohérente)."""


class Transaction(BaseModel):
    id: int | None = None
    trade_date: str
    ticker: str
    kind: str
    quantity: float = 0.0
    price: float
    fees: float = 0.0
    currency: str
    note: str = ""


class Position(BaseModel):
    ticker: str
    name: str
    currency: str
    asset_class: str
    sector: str
    zone: str
    quantity: float
    avg_cost: float  # prix de revient unitaire, devise de l'actif, frais inclus
    invested_base: float  # coût des titres encore détenus, devise du portefeuille
    last_price: float | None
    price_date: str | None
    stale: bool  # cours absent ou trop ancien
    value_base: float
    pnl_base: float  # plus-value latente
    pnl_pct: float | None
    pnl_local_pct: float | None  # même plus-value sans l'effet de change
    realized_base: float  # plus-values déjà encaissées sur cet actif
    dividends_base: float
    weight_pct: float


class Slice(BaseModel):
    label: str
    value_base: float
    weight_pct: float


class PortfolioSummary(BaseModel):
    base_currency: str
    as_of: str
    positions: list[Position]
    value_base: float
    invested_base: float
    unrealized_base: float
    realized_base: float
    dividends_base: float
    fees_base: float
    total_gain_base: float
    by_class: list[Slice]
    by_currency: list[Slice]
    by_sector: list[Slice]
    by_zone: list[Slice]
    missing: list[str]  # actifs dont le cours n'a pas pu être obtenu
    notes: list[str] = []  # divisions d'actions appliquées, devises incohérentes
    late: list[str] = []  # actifs dont le dernier cours est en retard sur les autres


@dataclass
class MarketData:
    """Données de marché nécessaires au portefeuille, chargées une fois."""

    base: str
    prices: dict[str, pd.Series] = field(default_factory=dict)  # clôtures réellement cotées
    adjusted: dict[str, pd.Series] = field(default_factory=dict)  # clôtures ajustées (rendements)
    fx: dict[str, pd.Series] = field(default_factory=dict)  # valeur d'une unité de devise, en devise de base
    meta: dict[str, dict] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    def quote_currency(self, ticker: str, fallback: str) -> str:
        """Devise dans laquelle la source cote l'actif (à défaut, celle saisie dans le journal)."""
        return self.meta.get(ticker, {}).get("currency") or fallback

    def rate(self, currency: str, when: pd.Timestamp | None = None) -> float:
        """Taux de conversion vers la devise du portefeuille, à une date (ou le dernier connu)."""
        if currency == self.base:
            return 1.0
        series = self.fx.get(currency)
        if series is None or series.empty:
            raise PortfolioError(f"taux de change {currency}/{self.base} indisponible")
        if when is None:
            return float(series.iloc[-1])
        known = series.loc[:when]
        return float(known.iloc[-1] if len(known) else series.iloc[0])


# --------------------------------------------------------------------------- #
# Journal
# --------------------------------------------------------------------------- #
@contextmanager
def connect(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    path = Path(db_path or get_settings().portfolio_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_transactions(db_path: Path | str | None = None) -> list[Transaction]:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM transactions ORDER BY trade_date, id").fetchall()
    return [Transaction(**{k: row[k] for k in Transaction.model_fields}) for row in rows]


def _check_journal(transactions: list[Transaction], splits: dict[str, list] | None = None) -> None:
    """Refuse un journal où l'on vendrait plus de titres qu'on n'en détient.

    `splits` (par symbole : liste de (date, rapport)) met les quantités à l'échelle d'aujourd'hui,
    comme le fait la synthèse : 10 titres achetés avant une division 10 pour 1 en valent 100 ensuite.
    """
    held: dict[str, float] = {}
    for tx in sorted(transactions, key=lambda t: (t.trade_date, t.id or 0)):
        factor = 1.0
        for when, ratio in (splits or {}).get(tx.ticker, []):
            if tx.trade_date < when:
                factor *= ratio
        if tx.kind == "ACHAT":
            held[tx.ticker] = held.get(tx.ticker, 0.0) + tx.quantity * factor
        elif tx.kind == "VENTE":
            held[tx.ticker] = held.get(tx.ticker, 0.0) - tx.quantity * factor
            if held[tx.ticker] < -1e-9:
                raise PortfolioError(
                    f"vente de {tx.quantity:g} {tx.ticker} le {tx.trade_date} : "
                    "la quantité détenue à cette date est insuffisante"
                )


def _known_splits(tickers: set[str]) -> dict[str, list]:
    """Divisions d'actions connues de la source de cours pour ces symboles (vide si indisponibles)."""
    import data_provider

    out = {}
    for ticker in tickers:
        try:
            if "splits" not in data_provider.get_metadata(ticker):
                data_provider.fetch_ohlcv(ticker, years=1)  # renseigne la fiche de l'actif
            out[ticker] = list(data_provider.get_metadata(ticker).get("splits") or [])
        except Exception:
            out[ticker] = []
    return out


def _check_with_splits(transactions: list[Transaction]) -> None:
    """Contrôle du journal ; s'il échoue sur les quantités saisies, il est refait à l'échelle des divisions
    d'actions avant de refuser (une vente saisie après une division porte sur des titres multipliés)."""
    try:
        _check_journal(transactions)
    except PortfolioError:
        splits = _known_splits({t.ticker for t in transactions if t.kind == "VENTE"})
        if not any(splits.values()):
            raise
        _check_journal(transactions, splits)


def add_transaction(tx: Transaction, db_path: Path | str | None = None) -> int:
    """Ajoute une opération après contrôle de cohérence. Renvoie son identifiant."""
    tx = tx.model_copy(update={"ticker": tx.ticker.strip().upper(), "kind": tx.kind.strip().upper(),
                               "currency": tx.currency.strip() or get_settings().base_currency})
    if tx.kind not in KINDS:
        raise PortfolioError(f"type d'opération inconnu : {tx.kind}")
    if not tx.ticker:
        raise PortfolioError("symbole manquant")
    try:
        when = date.fromisoformat(tx.trade_date)
    except ValueError as exc:
        raise PortfolioError("date invalide (format attendu : AAAA-MM-JJ)") from exc
    if when > datetime.now(timezone.utc).date() + timedelta(days=1):
        raise PortfolioError("la date de l'opération est dans le futur")
    if tx.price <= 0 or tx.fees < 0:
        raise PortfolioError("le prix doit être positif et les frais ne peuvent pas être négatifs")
    if not re.fullmatch(r"[A-Z]{3}|GBp", tx.currency):
        raise PortfolioError(
            f"devise « {tx.currency} » non reconnue : utilisez un code à trois lettres (EUR, USD, GBP…), "
            "ou GBp pour un cours en pence"
        )
    if tx.kind == "DIVIDENDE":
        tx = tx.model_copy(update={"quantity": 0.0})
    elif tx.quantity <= 0:
        raise PortfolioError("la quantité doit être positive")

    _check_with_splits(list_transactions(db_path) + [tx])
    with connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO transactions (trade_date, ticker, kind, quantity, price, fees, currency, note, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (tx.trade_date, tx.ticker, tx.kind, tx.quantity, tx.price, tx.fees, tx.currency, tx.note,
             datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        return cursor.lastrowid


def delete_transaction(transaction_id: int, db_path: Path | str | None = None) -> None:
    """Supprime une opération, sauf si cela rendait une vente ultérieure impossible."""
    remaining = [t for t in list_transactions(db_path) if t.id != transaction_id]
    _check_with_splits(remaining)
    with connect(db_path) as conn:
        conn.execute("DELETE FROM transactions WHERE id = ?", (transaction_id,))


def get_assets(db_path: Path | str | None = None) -> dict[str, dict]:
    with connect(db_path) as conn:
        return {row["ticker"]: dict(row) for row in conn.execute("SELECT * FROM assets")}


def save_asset(ticker: str, db_path: Path | str | None = None, **fields) -> None:
    """Complète la fiche d'un actif (nom, classe, secteur, zone, frais annuels, note)."""
    allowed = {"name", "asset_class", "sector", "zone", "ter_pct", "note"}
    unknown = set(fields) - allowed
    if unknown:
        raise PortfolioError(f"champ inconnu : {sorted(unknown)}")
    ticker = ticker.strip().upper()
    with connect(db_path) as conn:
        conn.execute("INSERT OR IGNORE INTO assets (ticker) VALUES (?)", (ticker,))
        for key, value in fields.items():
            conn.execute(f"UPDATE assets SET {key} = ? WHERE ticker = ?", (value, ticker))


# --------------------------------------------------------------------------- #
# Données de marché
# --------------------------------------------------------------------------- #
def load_market_data(
    tickers: list[str], base: str, start: date, currencies: dict[str, str] | None = None
) -> MarketData:
    """Charge cours (réels et ajustés), fiches et taux de change. Une panne sur un
    actif est consignée dans `errors` sans arrêter les autres."""
    market = MarketData(base=base)
    begin = datetime.combine(start, datetime.min.time()) - timedelta(days=10)
    needed = set((currencies or {}).values())
    for ticker in dict.fromkeys(tickers):
        try:
            raw, _ = fetch_closed_ohlcv(ticker, start=begin, adjusted=False)
            adjusted, _ = fetch_closed_ohlcv(ticker, start=begin, adjusted=True)
            market.prices[ticker] = raw["Close"]
            market.adjusted[ticker] = adjusted["Close"]
            market.meta[ticker] = get_metadata(ticker)
            needed.add(market.meta[ticker].get("currency") or (currencies or {}).get(ticker, base))
        except Exception as exc:
            log.warning("cours indisponibles pour %s : %s", ticker, exc)
            market.errors[ticker] = str(exc)

    for currency in sorted(c for c in needed if c and c != base):
        # Londres cote en pence (« GBp ») : un centième de livre.
        pair, scale = (f"GBP{base}=X", 0.01) if currency == "GBp" else (f"{currency}{base}=X", 1.0)
        try:
            fx, _ = fetch_closed_ohlcv(pair, start=begin)
            market.fx[currency] = fx["Close"] * scale
        except Exception as exc:
            log.warning("taux de change indisponible pour %s : %s", currency, exc)
            market.errors[f"change {currency}"] = str(exc)
    return market


# --------------------------------------------------------------------------- #
# Positions et synthèse
# --------------------------------------------------------------------------- #
def adjust_for_splits(transactions: list[Transaction], market: MarketData) -> tuple[list[Transaction], list[str]]:
    """Met les opérations à l'échelle des cours actuels.

    Après une division 10 pour 1, la source divise par 10 tous ses cours passés. Une
    opération saisie avant la division (10 titres à 1 150) doit donc devenir 100 titres
    à 115 pour rester comparable. Les dividendes, saisis en montant total, ne changent pas.

    Returns:
        (opérations converties, messages décrivant les conversions appliquées).
    """
    adjusted, notes = [], []
    for tx in transactions:
        factor = 1.0
        for when, ratio in market.meta.get(tx.ticker, {}).get("splits", []):
            if tx.trade_date < when and tx.kind != "DIVIDENDE":
                factor *= ratio
        if factor != 1.0:
            notes.append(
                f"{tx.ticker} : opération du {tx.trade_date} convertie après division d'actions "
                f"({tx.quantity:g} titres à {tx.price:g} deviennent {tx.quantity * factor:g} à {tx.price / factor:g})."
            )
            tx = tx.model_copy(update={"quantity": tx.quantity * factor, "price": tx.price / factor})
        adjusted.append(tx)
    return adjusted, notes


def _slices(positions: list[Position], key: str, total: float) -> list[Slice]:
    groups: dict[str, float] = {}
    for p in positions:
        label = getattr(p, key) or "Non renseigné"
        groups[label] = groups.get(label, 0.0) + p.value_base
    return [
        Slice(label=label, value_base=round(value, 2), weight_pct=round(value / total * 100, 1) if total else 0.0)
        for label, value in sorted(groups.items(), key=lambda item: -item[1])
    ]


def situation(ticker: str, settings=None) -> dict | None:
    """Situation de l'utilisateur sur un actif, pour éclairer une analyse : détenu ou non, poids, plus-value.

    Renvoie None quand aucun portefeuille n'est enregistré (cas du workflow GitHub, qui ne voit jamais
    `portfolio.db`). Une panne de données renvoie aussi None : l'analyse se fait alors sans cette information.
    """
    try:
        transactions, market, assets = load(settings)
        if market is None or not transactions:
            return None
        summary = summarize(transactions, market, assets)
    except Exception:
        return None
    position = next((p for p in summary.positions if p.ticker == ticker.upper() and p.quantity > 0), None)
    if position is None:
        return {"detenu": False, "valeur_du_portefeuille": round(summary.value_base, 2), "devise": summary.base_currency}
    return {
        "detenu": True, "quantite": position.quantity, "prix_de_revient": round(position.avg_cost, 4),
        "poids_dans_le_portefeuille_pct": round(position.weight_pct, 1),
        "plus_value_latente_pct": position.pnl_pct, "valeur_de_la_position": round(position.value_base, 2),
        "valeur_du_portefeuille": round(summary.value_base, 2), "devise": summary.base_currency,
    }


def summarize(
    transactions: list[Transaction],
    market: MarketData,
    assets: dict[str, dict] | None = None,
    today: date | None = None,
) -> PortfolioSummary:
    """Calcule positions, plus-values et répartitions à partir du journal."""
    assets = assets or {}
    today = today or datetime.now(timezone.utc).date()
    transactions, notes = adjust_for_splits(transactions, market)
    state: dict[str, dict] = {}
    fees_total = 0.0

    for tx in sorted(transactions, key=lambda t: (t.trade_date, t.id or 0)):
        s = state.setdefault(
            tx.ticker,
            {"qty": 0.0, "cost_local": 0.0, "cost_base": 0.0, "realized": 0.0, "dividends": 0.0, "currency": tx.currency},
        )
        rate = market.rate(tx.currency, pd.Timestamp(tx.trade_date))
        fees_total += tx.fees * rate
        if tx.kind == "ACHAT":
            s["qty"] += tx.quantity
            s["cost_local"] += tx.quantity * tx.price + tx.fees
            s["cost_base"] += (tx.quantity * tx.price + tx.fees) * rate
        elif tx.kind == "VENTE":
            share = tx.quantity / s["qty"]
            s["realized"] += (tx.quantity * tx.price - tx.fees) * rate - s["cost_base"] * share
            s["cost_local"] -= s["cost_local"] * share
            s["cost_base"] -= s["cost_base"] * share
            s["qty"] -= tx.quantity
        else:  # DIVIDENDE : le montant total est dans `price`
            s["dividends"] += (tx.price - tx.fees) * rate

    positions: list[Position] = []
    missing: list[str] = []
    for ticker, s in state.items():
        held = s["qty"] > 1e-9
        prices = market.prices.get(ticker)
        meta = market.meta.get(ticker, {})
        card = assets.get(ticker, {})
        last_price = price_date = None
        value = 0.0
        stale = True
        # La valeur se calcule dans la devise de COTATION (celle du cours téléchargé), le
        # coût dans la devise saisie au journal : une action de Londres saisie en livres
        # alors qu'elle cote en pence reste ainsi correctement valorisée.
        quote = market.quote_currency(ticker, s["currency"])
        if quote != s["currency"] and {quote, s["currency"]} != {"GBP", "GBp"}:
            notes.append(
                f"{ticker} : opérations saisies en {s['currency']} alors que l'actif cote en {quote}. "
                "Vérifiez la devise de ces lignes : le prix de revient affiché peut être faux."
            )
        value_local = 0.0
        if prices is not None and len(prices):
            last_price = float(prices.iloc[-1])
            price_date = prices.index[-1].strftime("%Y-%m-%d")
            stale = (today - prices.index[-1].date()).days > STALE_DAYS
            # Taux de change à la date du cours, pour rester cohérent avec l'historique.
            value = s["qty"] * last_price * market.rate(quote, prices.index[-1])
            value_local = value / market.rate(s["currency"], prices.index[-1])
        elif held:
            missing.append(ticker)
        if not held and abs(s["realized"]) < 1e-9 and abs(s["dividends"]) < 1e-9:
            continue
        positions.append(
            Position(
                ticker=ticker,
                name=card.get("name") or meta.get("name") or ticker,
                currency=s["currency"],
                asset_class=card.get("asset_class") or CLASS_LABELS.get(meta.get("instrument_type", ""), "Autre"),
                sector=card.get("sector", ""),
                zone=card.get("zone", ""),
                quantity=round(s["qty"], 8),
                avg_cost=round(s["cost_local"] / s["qty"], 6) if held else 0.0,
                invested_base=round(s["cost_base"], 2),
                last_price=last_price,
                price_date=price_date,
                stale=stale and held,
                value_base=round(value, 2),
                pnl_base=round(value - s["cost_base"], 2) if held and last_price else 0.0,
                pnl_pct=round((value / s["cost_base"] - 1) * 100, 2) if held and last_price and s["cost_base"] else None,
                pnl_local_pct=round((value_local / s["cost_local"] - 1) * 100, 2)
                if held and last_price and s["cost_local"]
                else None,
                realized_base=round(s["realized"], 2),
                dividends_base=round(s["dividends"], 2),
                weight_pct=0.0,
            )
        )

    total = sum(p.value_base for p in positions)
    for p in positions:
        p.weight_pct = round(p.value_base / total * 100, 1) if total else 0.0
    # Cours en retard : la source a parfois des trous de plusieurs séances sur un actif.
    newest = max((p.price_date for p in positions if p.price_date and p.quantity > 0), default=None)
    late = [
        f"{p.ticker} (cours du {p.price_date})"
        for p in positions
        if p.quantity > 0 and p.price_date and newest
        and (date.fromisoformat(newest) - date.fromisoformat(p.price_date)).days >= LATE_DAYS
    ]
    positions.sort(key=lambda p: -p.value_base)
    open_positions = [p for p in positions if p.quantity > 0]
    invested = sum(p.invested_base for p in open_positions)
    unrealized = sum(p.pnl_base for p in open_positions)
    realized = sum(p.realized_base for p in positions)
    dividends = sum(p.dividends_base for p in positions)
    return PortfolioSummary(
        base_currency=market.base,
        as_of=max((p.price_date for p in positions if p.price_date), default=today.isoformat()),
        positions=positions,
        value_base=round(total, 2),
        invested_base=round(invested, 2),
        unrealized_base=round(unrealized, 2),
        realized_base=round(realized, 2),
        dividends_base=round(dividends, 2),
        fees_base=round(fees_total, 2),
        total_gain_base=round(unrealized + realized + dividends, 2),
        by_class=_slices(open_positions, "asset_class", total),
        by_currency=_slices(open_positions, "currency", total),
        by_sector=_slices(open_positions, "sector", total),
        by_zone=_slices(open_positions, "zone", total),
        missing=missing,
        late=late,
        notes=list(dict.fromkeys(notes)),
    )


# --------------------------------------------------------------------------- #
# Historique et performance
# --------------------------------------------------------------------------- #
def value_history(transactions: list[Transaction], market: MarketData) -> pd.DataFrame:
    """Valeur quotidienne du portefeuille et flux, en devise de base.

    Colonnes : `value` (valeur des titres), `flow` (argent apporté ce jour-là :
    achats moins ventes), `dividends`, `index` (performance hors apports, base 100).

    La performance est « pondérée par le temps » : elle neutralise l'effet des
    versements et des retraits, ce qui la rend comparable à un indice.
    """
    transactions, _ = adjust_for_splits(transactions, market)
    priced = [t for t in transactions if t.ticker in market.prices]
    if not priced:
        return pd.DataFrame(columns=["value", "flow", "dividends", "index"])
    first = pd.Timestamp(min(t.trade_date for t in priced))
    dates = sorted(set().union(*(market.prices[t].index for t in {x.ticker for x in priced})))
    dates = pd.DatetimeIndex([d for d in dates if d >= first])
    if dates.empty:
        return pd.DataFrame(columns=["value", "flow", "dividends", "index"])

    quantity = pd.DataFrame(0.0, index=dates, columns=sorted({t.ticker for t in priced}))
    flow = pd.Series(0.0, index=dates)
    inflow = pd.Series(0.0, index=dates)  # achats du jour, frais inclus
    dividends = pd.Series(0.0, index=dates)
    for tx in priced:
        # Opération un jour sans cotation : rattachée à la séance suivante.
        position = min(int(dates.searchsorted(pd.Timestamp(tx.trade_date))), len(dates) - 1)
        day = dates[position]
        rate = market.rate(tx.currency, pd.Timestamp(tx.trade_date))
        if tx.kind == "ACHAT":
            quantity.loc[day:, tx.ticker] += tx.quantity
            flow.loc[day] += (tx.quantity * tx.price + tx.fees) * rate
            inflow.loc[day] += (tx.quantity * tx.price + tx.fees) * rate
        elif tx.kind == "VENTE":
            quantity.loc[day:, tx.ticker] -= tx.quantity
            flow.loc[day] -= (tx.quantity * tx.price - tx.fees) * rate
        else:
            dividends.loc[day] += (tx.price - tx.fees) * rate

    value = pd.Series(0.0, index=dates)
    currency = {t.ticker: market.quote_currency(t.ticker, t.currency) for t in priced}
    for ticker in quantity.columns:
        price = market.prices[ticker].reindex(dates).ffill().bfill()
        if currency[ticker] == market.base:
            rate = 1.0
        else:
            rate = market.fx[currency[ticker]].reindex(dates).ffill().bfill()
        value += quantity[ticker] * price * rate

    # Rendement du jour hors apports. L'argent investi dans la journée travaille dès son
    # achat : il entre donc dans la base de calcul, avec la valeur de la veille.
    #   rendement = (valeur du soir - valeur de la veille - apports nets + dividendes)
    #               / (valeur de la veille + achats du jour)
    previous = value.shift(1).fillna(0.0)
    base = previous + inflow
    gain = value - previous - flow + dividends
    daily = (gain / base.where(base > 0)).fillna(0.0)
    index = 100 * (1 + daily).cumprod()
    return pd.DataFrame({"value": value, "flow": flow, "dividends": dividends, "index": index})


def benchmark_equivalent(history: pd.DataFrame, benchmark_base: pd.Series) -> pd.Series:
    """Valeur qu'aurait le portefeuille si chaque apport était allé dans l'indice de référence.

    Chaque achat achète des parts de l'indice au cours du jour, chaque vente en revend
    pour le même montant. C'est l'étalon « et si je n'avais rien choisi ? ».
    """
    if history.empty:
        return pd.Series(dtype=float)
    price = benchmark_base.reindex(history.index).ffill().bfill()
    units = 0.0
    values = []
    for flow, quote in zip(history["flow"], price):
        # On ne peut pas revendre plus de parts de l'indice qu'on n'en détient.
        units = max(units + flow / quote, 0.0)
        values.append(units * quote)
    return pd.Series(values, index=history.index)


def _as_of(series: pd.Series, when: pd.Timestamp) -> float | None:
    """Dernière valeur connue à une date."""
    known = series.loc[:when]
    return float(known.iloc[-1]) if len(known) else None


def performance_table(index: pd.Series, benchmark_base: pd.Series | None = None) -> list[dict]:
    """Performance sur plusieurs périodes, face à l'indice de référence.

    Une période plus longue que l'existence du portefeuille n'est pas affichée.
    """
    if index.empty:
        return []
    origin = index.index[0] - pd.Timedelta(days=1)
    portfolio_index = pd.concat([pd.Series([100.0], index=[origin]), index])
    last = index.index[-1]
    periods = [
        ("1 jour", index.index[-2] if len(index) > 1 else origin),
        ("30 jours", last - pd.Timedelta(days=30)),
        ("Depuis le 1er janvier", pd.Timestamp(year=last.year, month=1, day=1) - pd.Timedelta(days=1)),
        ("1 an", last - pd.Timedelta(days=365)),
        ("Depuis l'origine", origin),
    ]
    rows = []
    for label, start in periods:
        if start < origin:
            continue
        row = {"Période": label, "Portefeuille (%)": round((float(index.iloc[-1]) / _as_of(portfolio_index, start) - 1) * 100, 2)}
        if benchmark_base is not None and len(benchmark_base):
            # Sans cotation de l'indice à la date de départ, on part de la première disponible ensuite.
            later = benchmark_base.loc[start:]
            begin = _as_of(benchmark_base, start) or (float(later.iloc[0]) if len(later) else None)
            end = _as_of(benchmark_base, last)
            row["Indice de référence (%)"] = round((end / begin - 1) * 100, 2) if begin and end else None
        rows.append(row)
    return rows


def to_base(series: pd.Series, currency: str, market: MarketData) -> pd.Series:
    """Convertit une série de cours dans la devise du portefeuille."""
    if currency == market.base:
        return series
    rate = market.fx[currency].reindex(series.index).ffill().bfill()
    return series * rate


def load(settings: Settings | None = None, db_path: Path | str | None = None):
    """Charge le journal et les données de marché du portefeuille.

    Returns:
        (transactions, données de marché, fiches des actifs), ou (liste vide, None, {}).
    """
    settings = settings or get_settings()
    transactions = list_transactions(db_path or settings.portfolio_db_path)
    assets = get_assets(db_path or settings.portfolio_db_path)
    if not transactions:
        return [], None, assets
    start = min(date.fromisoformat(t.trade_date) for t in transactions)
    # Trois ans d'historique au moins, pour les mesures de risque.
    start = min(start, datetime.now(timezone.utc).date() - timedelta(days=3 * 365))
    tickers = list(dict.fromkeys([t.ticker for t in transactions] + [settings.benchmark]))
    market = load_market_data(
        tickers, settings.base_currency, start, {t.ticker: t.currency for t in transactions}
    )
    return transactions, market, assets
