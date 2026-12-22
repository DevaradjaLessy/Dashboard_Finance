"""Analyse fondamentale : croissance, rentabilité, solidité du bilan, valorisation.

Source : états financiers annuels (et trimestriels quand ils existent) publiés par
Yahoo Finance via yfinance. Couverture constatée : quatre à cinq exercices pour les
sociétés américaines et européennes ; les trimestres manquent souvent hors États-Unis.
Un fonds, un indice ou une crypto n'a pas d'états financiers.

Tous les ratios sont CALCULÉS ici à partir des comptes ; aucun n'est repris tel quel
d'une source tierce, et un chiffre absent des comptes donne un ratio absent, jamais
une estimation. Limites à connaître :
- Londres cote en pence : le cours est converti en livres avant tout ratio ;
- quand les comptes sont publiés dans une autre devise que celle de la cotation
  (certificat de dépôt américain, double cotation), ou quand la valorisation obtenue
  est invraisemblable, les ratios mêlant cours et comptes ne sont PAS affichés : un
  certificat peut représenter plusieurs actions, et une simple conversion de devise
  donnerait un chiffre faux ;
- le nombre d'actions est celui de la dernière clôture annuelle ;
- la « qualité du management » ou les « avantages concurrentiels » ne se lisent pas
  dans les comptes : ils relèvent du jugement, pas de ce module.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone

import pandas as pd
from pydantic import BaseModel

from data_provider import fetch_closed_ohlcv, get_metadata

log = logging.getLogger(__name__)

STALE_MONTHS = 18  # comptes plus anciens : signalés comme périmés
_CACHE: dict[str, tuple[float, "Fundamentals"]] = {}
CACHE_SECONDS = 6 * 3600


class FundamentalsError(RuntimeError):
    """États financiers indisponibles pour cet actif."""


class YearFigures(BaseModel):
    year_end: str
    revenue: float | None
    operating_income: float | None
    ebitda: float | None
    net_income: float | None
    eps: float | None  # bénéfice par action dilué
    free_cash_flow: float | None
    equity: float | None
    net_debt: float | None
    per_at_close: float | None  # cours de fin d'exercice / bénéfice par action de l'exercice


class Signal(BaseModel):
    tone: str  # "favorable", "défavorable" ou "neutre"
    text: str


class Fundamentals(BaseModel):
    ticker: str
    name: str
    currency: str  # devise de cotation
    last_fiscal_year: str
    stale: bool
    years: list[YearFigures]
    price: float | None
    price_date: str | None
    market_cap: float | None
    # Croissance (%)
    revenue_growth_pct: float | None
    revenue_cagr_3y_pct: float | None
    net_income_growth_pct: float | None
    eps_growth_pct: float | None
    # Rentabilité (%)
    gross_margin_pct: float | None
    operating_margin_pct: float | None
    net_margin_pct: float | None
    fcf_margin_pct: float | None
    roe_pct: float | None
    roic_pct: float | None
    # Bilan
    net_debt: float | None
    net_debt_to_ebitda: float | None
    debt_to_equity: float | None
    interest_coverage: float | None
    current_ratio: float | None
    # Valorisation
    per: float | None
    per_basis: str  # "12 derniers mois" ou "dernier exercice"
    per_median_history: float | None
    peg: float | None
    price_to_book: float | None
    price_to_sales: float | None
    ev_to_ebitda: float | None
    fcf_yield_pct: float | None
    dividend_yield_pct: float | None
    payout_ratio_pct: float | None
    signals: list[Signal]
    missing: list[str]
    notes: list[str]
    statements_currency: str | None = None  # devise des comptes, si la source la donne
    valuation_reliable: bool = True  # False : ratios de valorisation masqués


# --------------------------------------------------------------------------- #
# Outils
# --------------------------------------------------------------------------- #
def _value(frame: pd.DataFrame, labels: tuple[str, ...], column: int = 0) -> float | None:
    """Première ligne disponible parmi `labels`, pour la colonne (exercice) demandée."""
    if frame is None or frame.empty or column >= len(frame.columns):
        return None
    for label in labels:
        if label in frame.index:
            value = frame.loc[label].iloc[column]
            if pd.notna(value):
                return float(value)
    return None


def _ratio(numerator: float | None, denominator: float | None, scale: float = 1.0, digits: int = 2) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return round(numerator / denominator * scale, digits)


def _growth(current: float | None, previous: float | None) -> float | None:
    """Croissance en %, seulement si la base de départ est positive (sinon le chiffre n'a pas de sens)."""
    if current is None or previous is None or previous <= 0:
        return None
    return round((current / previous - 1) * 100, 1)


def _average(a: float | None, b: float | None) -> float | None:
    if a is None:
        return None
    return (a + b) / 2 if b is not None else a


REVENUE = ("Total Revenue", "Operating Revenue")
NET_INCOME = ("Net Income Common Stockholders", "Net Income")
EBITDA = ("EBITDA", "Normalized EBITDA")
EQUITY = ("Common Stock Equity", "Stockholders Equity")
CASH = ("Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents")
SHARES = ("Ordinary Shares Number", "Share Issued")


# --------------------------------------------------------------------------- #
# Calcul (pur : testable sans réseau)
# --------------------------------------------------------------------------- #
def build(
    ticker: str,
    income: pd.DataFrame,
    balance: pd.DataFrame,
    cashflow: pd.DataFrame,
    quarterly_income: pd.DataFrame | None = None,
    prices: pd.Series | None = None,
    dividends: pd.Series | None = None,
    name: str = "",
    currency: str = "",
    today: datetime | None = None,
    statements_currency: str | None = None,
) -> Fundamentals:
    """Calcule tous les ratios à partir des états financiers (colonnes : exercices, du plus récent au plus ancien)."""
    if income is None or income.empty or balance is None or balance.empty:
        raise FundamentalsError(f"pas d'états financiers pour {ticker} (fonds, indice, crypto ou société non couverte)")
    today = today or datetime.now(timezone.utc).replace(tzinfo=None)
    missing: list[str] = []
    notes: list[str] = []
    # Londres cote en pence ; les comptes et le bénéfice par action sont en livres.
    scale = 0.01 if currency == "GBp" else 1.0
    quote_currency = "GBP" if currency == "GBp" else currency
    if prices is not None and len(prices):
        prices = prices * scale
    price = float(prices.iloc[-1]) if prices is not None and len(prices) else None
    price_date = prices.index[-1].strftime("%Y-%m-%d") if prices is not None and len(prices) else None

    def close_at(when: pd.Timestamp) -> float | None:
        if prices is None or prices.empty:
            return None
        known = prices.loc[:when]
        return float(known.iloc[-1]) if len(known) else None

    # --- Historique par exercice ---
    years: list[YearFigures] = []
    for i, column in enumerate(income.columns):
        b = list(balance.columns).index(column) if column in balance.columns else None
        c = list(cashflow.columns).index(column) if cashflow is not None and column in cashflow.columns else None
        debt = _value(balance, ("Total Debt",), b) if b is not None else None
        cash = _value(balance, CASH, b) if b is not None else None
        eps = _value(income, ("Diluted EPS", "Basic EPS"), i)
        end_price = close_at(pd.Timestamp(column))
        years.append(
            YearFigures(
                year_end=pd.Timestamp(column).strftime("%Y-%m-%d"),
                revenue=_value(income, REVENUE, i),
                operating_income=_value(income, ("Operating Income",), i),
                ebitda=_value(income, EBITDA, i),
                net_income=_value(income, NET_INCOME, i),
                eps=eps,
                free_cash_flow=_value(cashflow, ("Free Cash Flow",), c) if c is not None else None,
                equity=_value(balance, EQUITY, b) if b is not None else None,
                net_debt=debt - cash if debt is not None and cash is not None else None,
                per_at_close=round(end_price / eps, 1) if end_price and eps and eps > 0 else None,
            )
        )
    years = [y for y in years if y.revenue is not None or y.net_income is not None]
    if not years:
        raise FundamentalsError(f"états financiers vides pour {ticker}")
    last, previous = years[0], years[1] if len(years) > 1 else None

    # --- Compte de résultat et bilan du dernier exercice ---
    revenue, net_income, ebitda = last.revenue, last.net_income, last.ebitda
    gross = _value(income, ("Gross Profit",))
    ebit = _value(income, ("EBIT", "Operating Income"))
    interest = _value(income, ("Interest Expense",))
    pretax = _value(income, ("Pretax Income",))
    tax = _value(income, ("Tax Provision",))
    equity, equity_prev = last.equity, previous.equity if previous else None
    debt = _value(balance, ("Total Debt",))
    invested = _value(balance, ("Invested Capital",))
    invested_prev = _value(balance, ("Invested Capital",), 1)
    shares = _value(balance, SHARES)
    current_assets, current_liabilities = _value(balance, ("Current Assets",)), _value(balance, ("Current Liabilities",))

    roic = None
    if ebit is not None and pretax and tax is not None and invested:
        tax_rate = min(max(tax / pretax, 0.0), 0.5) if pretax > 0 else 0.25
        roic = _ratio(ebit * (1 - tax_rate), _average(invested, invested_prev), 100, 1)

    # --- Bénéfice par action : 12 derniers mois si les trimestres existent ---
    eps, per_basis = last.eps, "dernier exercice"
    if quarterly_income is not None and not quarterly_income.empty and "Diluted EPS" in quarterly_income.index:
        quarters = quarterly_income.loc["Diluted EPS"].iloc[:4].dropna()
        if len(quarters) == 4 and pd.Timestamp(quarterly_income.columns[0]) > pd.Timestamp(income.columns[0]):
            eps, per_basis = float(quarters.sum()), "12 derniers mois"

    market_cap = price * shares if price and shares else None
    per = round(price / eps, 1) if price and eps and eps > 0 else None
    eps_growth = _growth(last.eps, previous.eps if previous else None)
    history = [y.per_at_close for y in years if y.per_at_close is not None]
    per_median = round(float(pd.Series(history).median()), 1) if len(history) >= 3 else None
    enterprise_value = market_cap + last.net_debt if market_cap is not None and last.net_debt is not None else None

    dividend_yield = payout = None
    if dividends is not None and len(dividends) and price:
        index = pd.DatetimeIndex(dividends.index)
        index = index.tz_localize(None) if index.tz is not None else index
        paid = pd.Series(dividends.to_numpy(dtype=float), index=index)
        # Société qui a cessé de verser un dividende depuis plus d'un an : rendement non affiché.
        if (pd.Timestamp(today) - paid.index[-1]).days < 400:
            # Dividende annuel = les N derniers versements, N étant le rythme constaté
            # l'année civile précédente (2 pour un acompte et un solde, 4 pour un
            # trimestriel). Une fenêtre glissante de 365 jours compterait parfois un
            # versement de trop quand les dates bougent d'une année à l'autre.
            per_year = int((paid.index.year == pd.Timestamp(today).year - 1).sum())
            if per_year:
                per_share = float(paid.iloc[-per_year:].sum())
            else:
                per_share = float(paid[paid.index > pd.Timestamp(today) - pd.Timedelta(days=365)].sum())
            per_share *= scale  # dividendes publiés dans l'unité de cotation (pence à Londres)
            dividend_yield = round(per_share / price * 100, 2)
            payout = _ratio(per_share, eps, 100, 0) if eps and eps > 0 else None

    cagr = None
    if len(years) >= 4 and years[3].revenue and years[3].revenue > 0 and revenue and revenue > 0:
        cagr = round(((revenue / years[3].revenue) ** (1 / 3) - 1) * 100, 1)

    result = Fundamentals(
        ticker=ticker,
        name=name or ticker,
        currency=currency,
        last_fiscal_year=last.year_end,
        stale=(today - datetime.fromisoformat(last.year_end)).days > STALE_MONTHS * 30.5,
        years=years,
        price=price,
        price_date=price_date,
        market_cap=market_cap,
        revenue_growth_pct=_growth(revenue, previous.revenue if previous else None),
        revenue_cagr_3y_pct=cagr,
        net_income_growth_pct=_growth(net_income, previous.net_income if previous else None),
        eps_growth_pct=eps_growth,
        gross_margin_pct=_ratio(gross, revenue, 100, 1),
        operating_margin_pct=_ratio(last.operating_income, revenue, 100, 1),
        net_margin_pct=_ratio(net_income, revenue, 100, 1),
        fcf_margin_pct=_ratio(last.free_cash_flow, revenue, 100, 1),
        roe_pct=_ratio(net_income, _average(equity, equity_prev), 100, 1) if equity and equity > 0 else None,
        roic_pct=roic,
        net_debt=last.net_debt,
        net_debt_to_ebitda=_ratio(last.net_debt, ebitda) if ebitda and ebitda > 0 else None,
        debt_to_equity=_ratio(debt, equity) if equity and equity > 0 else None,
        interest_coverage=_ratio(ebit, interest, digits=1) if interest and interest > 0 else None,
        current_ratio=_ratio(current_assets, current_liabilities),
        per=per,
        per_basis=per_basis,
        per_median_history=per_median,
        peg=round(per / eps_growth, 2) if per and eps_growth and eps_growth > 0 else None,
        price_to_book=_ratio(market_cap, equity) if equity and equity > 0 else None,
        price_to_sales=_ratio(market_cap, revenue),
        ev_to_ebitda=_ratio(enterprise_value, ebitda, digits=1) if ebitda and ebitda > 0 else None,
        fcf_yield_pct=_ratio(last.free_cash_flow, market_cap, 100, 2),
        dividend_yield_pct=dividend_yield,
        payout_ratio_pct=payout,
        signals=[],
        missing=missing,
        notes=notes,
    )
    labels = {
        "per": "PER", "roe_pct": "rentabilité des capitaux propres", "net_debt_to_ebitda": "dette nette / EBITDA",
        "fcf_margin_pct": "flux de trésorerie disponible", "revenue_growth_pct": "croissance du chiffre d'affaires",
        "price_to_book": "cours / actif net", "ev_to_ebitda": "valeur d'entreprise / EBITDA",
    }
    # --- La valorisation est-elle digne de confiance ? ---
    mismatch = statements_currency is not None and statements_currency != quote_currency
    implausible = statements_currency is None and (
        (result.per is not None and result.per < 3)
        or (result.price_to_sales is not None and result.price_to_sales < 0.05)
        or (result.dividend_yield_pct is not None and result.dividend_yield_pct > 25)
    )
    result.statements_currency = statements_currency
    if mismatch or implausible:
        for field in ("per", "per_median_history", "peg", "price_to_book", "price_to_sales", "ev_to_ebitda",
                      "fcf_yield_pct", "dividend_yield_pct", "payout_ratio_pct", "market_cap"):
            setattr(result, field, None)
        for year in result.years:
            year.per_at_close = None
        result.valuation_reliable = False
        result.notes.append(
            f"Valorisation non affichée : les comptes sont publiés en {statements_currency} et l'action cote en "
            f"{quote_currency} (certificat de dépôt ou double cotation)."
            if mismatch else
            "Valorisation non affichée : les ratios obtenus sont invraisemblables, signe probable de comptes "
            "publiés dans une autre devise que la cotation, ou d'un certificat représentant plusieurs actions."
        )
    elif statements_currency is None:
        result.notes.append(
            "Devise des comptes non confirmée par la source : si la société publie dans une autre devise que "
            "celle de sa cotation, les ratios de valorisation sont faux."
        )
    if currency == "GBp":
        result.notes.append("Cours de Londres converti de pence en livres pour les ratios.")
    result.missing = [label for field, label in labels.items() if getattr(result, field) is None]
    if result.stale:
        result.notes.append(f"Derniers comptes au {last.year_end} : ils datent de plus de {STALE_MONTHS} mois.")
    if per_basis == "dernier exercice":
        result.notes.append("PER calculé sur le dernier exercice clos (pas de comptes trimestriels disponibles).")
    result.signals = read_signals(result)
    return result


def read_signals(f: Fundamentals) -> list[Signal]:
    """Lecture commentée des comptes : des constats à seuils fixes, pas un jugement d'ensemble."""
    out: list[Signal] = []

    def add(tone: str, text: str) -> None:
        out.append(Signal(tone=tone, text=text))

    def num(value: float, digits: int = 1) -> str:
        return f"{value:.{digits}f}".replace(".", ",")

    if f.revenue_growth_pct is not None:
        tone = "favorable" if f.revenue_growth_pct > 5 else "défavorable" if f.revenue_growth_pct < 0 else "neutre"
        add(tone, f"Chiffre d'affaires : {f.revenue_growth_pct:+.1f} % sur le dernier exercice.".replace(".", ",", 1))
    margins = [y.operating_income / y.revenue for y in f.years[:3] if y.operating_income is not None and y.revenue]
    if len(margins) == 3 and margins[0] < margins[1] < margins[2]:
        add("défavorable", "Marge opérationnelle en baisse depuis deux exercices.")
    elif len(margins) == 3 and margins[0] > margins[1] > margins[2]:
        add("favorable", "Marge opérationnelle en hausse depuis deux exercices.")
    if f.net_margin_pct is not None and f.net_margin_pct < 0:
        add("défavorable", "Société déficitaire sur le dernier exercice.")
    if f.roe_pct is not None:
        tone = "favorable" if f.roe_pct >= 15 else "défavorable" if f.roe_pct < 5 else "neutre"
        add(tone, f"Rentabilité des capitaux propres : {num(f.roe_pct)} %.")
    if f.net_debt is not None and f.net_debt <= 0:
        add("favorable", "Trésorerie supérieure à la dette (dette nette négative).")
    elif f.net_debt_to_ebitda is not None:
        tone = "défavorable" if f.net_debt_to_ebitda > 3 else "favorable" if f.net_debt_to_ebitda < 1.5 else "neutre"
        add(tone, f"Dette nette : {num(f.net_debt_to_ebitda)} fois l'EBITDA.")
    if f.interest_coverage is not None and f.interest_coverage < 3:
        add("défavorable", f"Le résultat d'exploitation ne couvre que {num(f.interest_coverage)} fois les intérêts.")
    if f.fcf_margin_pct is not None and f.fcf_margin_pct < 0:
        add("défavorable", "Flux de trésorerie disponible négatif : l'activité consomme du capital.")
    if f.per is not None and f.per_median_history is not None:
        gap = (f.per / f.per_median_history - 1) * 100
        tone = "défavorable" if gap > 25 else "favorable" if gap < -25 else "neutre"
        add(tone, f"PER de {num(f.per)}, contre une médiane de {num(f.per_median_history)} en fin d'exercice "
                  f"sur {len([y for y in f.years if y.per_at_close])} ans ({gap:+.0f} %).")
    elif f.per is not None:
        add("neutre", f"PER de {num(f.per)} ({f.per_basis}).")
    if f.payout_ratio_pct is not None and f.payout_ratio_pct > 100:
        add("défavorable", "Le dividende dépasse le bénéfice : il n'est pas couvert par les résultats.")
    return out


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def fetch(ticker: str) -> Fundamentals:
    """Télécharge les états financiers et calcule les ratios (cache de six heures)."""
    ticker = ticker.strip().upper()
    cached = _CACHE.get(ticker)
    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1]
    import yfinance as yf

    try:
        prices_frame, _ = fetch_closed_ohlcv(ticker, years=6, adjusted=False)
    except Exception as exc:
        raise FundamentalsError(f"cours indisponibles pour {ticker} : {exc}") from exc
    meta = get_metadata(ticker)
    stock = yf.Ticker(ticker)
    try:
        income, balance, cashflow = stock.income_stmt, stock.balance_sheet, stock.cashflow
    except Exception as exc:
        raise FundamentalsError(f"états financiers indisponibles pour {ticker} : {exc}") from exc
    try:
        quarterly = stock.quarterly_income_stmt
    except Exception:
        quarterly = None
    try:
        dividends = stock.dividends
    except Exception:
        dividends = None
    try:  # la devise des comptes vient d'une requête que la source refuse parfois
        statements_currency = (stock.info or {}).get("financialCurrency") or None
    except Exception:
        statements_currency = None
    result = build(
        ticker, income, balance, cashflow, quarterly, prices_frame["Close"], dividends,
        meta.get("name", ""), meta.get("currency", ""), statements_currency=statements_currency,
    )
    _CACHE[ticker] = (time.time(), result)
    return result


def compare(tickers: list[str]) -> tuple[list[Fundamentals], dict[str, str]]:
    """Fondamentaux de plusieurs sociétés ; les échecs sont renvoyés à part."""
    results, errors = [], {}
    for ticker in dict.fromkeys(t.strip().upper() for t in tickers if t.strip()):
        try:
            results.append(fetch(ticker))
        except FundamentalsError as exc:
            errors[ticker] = str(exc)
        except Exception as exc:
            log.warning("fondamentaux %s : %s", ticker, exc)
            errors[ticker] = f"erreur inattendue ({type(exc).__name__})"
    return results, errors
