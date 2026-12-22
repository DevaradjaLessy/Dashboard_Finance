"""Risque du portefeuille et taille de position.

Les mesures décrivent la RÉPARTITION ACTUELLE : on applique les poids d'aujourd'hui
aux rendements passés des actifs (trois ans), pour voir ce que ce portefeuille-là
aurait subi. Ce n'est pas l'historique réel du compte, et ce n'est pas une prévision :
les corrélations montent quand les marchés chutent, et le pire cas passé peut être dépassé.

Tout est calculé en devise du portefeuille, change inclus.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel

from config import Settings, get_settings
from portfolio import MarketData, PortfolioSummary, to_base

MIN_HISTORY = 60  # séances communes nécessaires pour mesurer quoi que ce soit
FUND_CLASSES = ("ETF", "Fonds")  # déjà diversifiés : exclus du plafond par position
CRASH_PCT = -20.0
FX_SHOCK_PCT = -10.0


class StressLine(BaseModel):
    scenario: str
    loss_base: float  # négatif = perte
    loss_pct: float
    method: str


class RiskReport(BaseModel):
    available: bool
    reason: str = ""  # pourquoi les mesures manquent, le cas échéant
    n_sessions: int = 0
    tickers: list[str] = []
    excluded: list[str] = []  # positions sans historique suffisant
    top_weight_pct: float = 0.0
    effective_positions: float = 0.0  # nombre de positions « équivalentes » (1 / somme des poids²)
    volatility_pct: float | None = None  # annualisée
    max_drawdown_pct: float | None = None
    var95_1d_pct: float | None = None  # perte quotidienne dépassée un jour sur vingt
    cvar95_1d_pct: float | None = None  # perte moyenne ces jours-là
    worst_30d_pct: float | None = None
    beta: float | None = None  # sensibilité à l'indice de référence
    correlation: dict[str, dict[str, float]] = {}
    high_pairs: list[tuple[str, str, float]] = []
    foreign_pct: float = 0.0  # part exposée à une devise autre que celle du portefeuille
    stress: list[StressLine] = []
    warnings: list[str] = []


class PositionSize(BaseModel):
    quantity: float
    amount_base: float  # montant de l'achat, frais inclus
    risk_base: float  # perte si le stop est touché, frais d'aller-retour inclus
    risk_pct: float
    position_pct: float  # part du capital engagée
    capped: bool  # la taille a été réduite par le plafond par position
    warnings: list[str]


def assess(
    summary: PortfolioSummary, market: MarketData, settings: Settings | None = None
) -> RiskReport:
    """Mesure le risque de la répartition actuelle du portefeuille."""
    settings = settings or get_settings()
    held = [p for p in summary.positions if p.quantity > 0 and p.value_base > 0]
    warnings: list[str] = []
    if not held:
        return RiskReport(available=False, reason="aucune position ouverte")

    total = sum(p.value_base for p in held)
    weights_all = {p.ticker: p.value_base / total for p in held}
    top = max(held, key=lambda p: p.value_base)
    effective = 1 / sum(w**2 for w in weights_all.values())
    foreign = sum(p.value_base for p in held if p.currency != summary.base_currency) / total * 100

    # --- Avertissements de concentration (calculables sans historique) ---
    # Le plafond par position vise les titres individuels : un fonds indiciel est
    # déjà diversifié, il n'est donc pas signalé ici.
    for p in held:
        if p.asset_class not in FUND_CLASSES and weights_all[p.ticker] * 100 > settings.max_position_pct:
            warnings.append(
                f"{p.ticker} pèse {weights_all[p.ticker] * 100:.1f} % du portefeuille, "
                f"au-dessus de votre plafond de {settings.max_position_pct:g} % par position."
            )
    for piece in summary.by_currency:
        if piece.label != summary.base_currency and piece.weight_pct > settings.max_currency_pct:
            warnings.append(
                f"{piece.weight_pct:.1f} % du portefeuille dépend du {piece.label} : "
                f"une baisse de cette devise face au {summary.base_currency} pèserait directement sur sa valeur."
            )
    single_names = sum(weights_all[p.ticker] for p in held if p.asset_class not in FUND_CLASSES)
    if effective < 5 and single_names > 0.5:
        warnings.append(
            f"Diversification faible : plus de la moitié du portefeuille est en titres individuels, et "
            f"l'ensemble se comporte comme {effective:.1f} position(s) de taille égale."
        )
    warnings.extend(summary.notes)
    for item in summary.late:
        warnings.append(
            f"Cours en retard pour {item} : la source n'a pas publié ses dernières séances, "
            "la valeur affichée est approximative."
        )
    for p in held:
        if p.stale:
            warnings.append(f"Cours périmé ou absent pour {p.ticker} : sa valeur affichée n'est pas fiable.")

    base = RiskReport(
        available=False,
        top_weight_pct=round(weights_all[top.ticker] * 100, 1),
        effective_positions=round(effective, 1),
        foreign_pct=round(foreign, 1),
        warnings=warnings,
    )

    # --- Rendements quotidiens en devise de base, sur les dates communes ---
    series = {}
    for p in held:
        adjusted = market.adjusted.get(p.ticker)
        if adjusted is None or len(adjusted) < MIN_HISTORY:
            continue
        try:
            series[p.ticker] = to_base(adjusted, market.quote_currency(p.ticker, p.currency), market)
        except KeyError:
            continue
    # Une position cotée depuis peu réduirait toutes les mesures à sa courte période :
    # on l'écarte du calcul (et on le dit) dès qu'elle couvre moins de 60 % de la plus longue.
    if series:
        longest = max(len(v) for v in series.values())
        series = {t: v for t, v in series.items() if len(v) >= 0.6 * longest}
    excluded = [p.ticker for p in held if p.ticker not in series]
    if not series:
        base.reason = "historique de cours insuffisant"
        base.excluded = excluded
        return base
    returns = pd.DataFrame(series).dropna().pct_change().dropna()
    if len(returns) < MIN_HISTORY:
        base.reason = f"seulement {len(returns)} séances communes entre les positions"
        base.excluded = excluded
        return base
    if excluded:
        warnings.append(
            "Positions exclues des mesures de risque, faute d'historique : " + ", ".join(excluded) + "."
        )

    covered = sum(weights_all[t] for t in returns.columns)
    weights = np.array([weights_all[t] / covered for t in returns.columns])
    portfolio_returns = returns.to_numpy() @ weights
    curve = np.cumprod(1 + portfolio_returns)
    drawdown = curve / np.maximum.accumulate(curve) - 1
    sessions_per_year = len(returns) / max((returns.index[-1] - returns.index[0]).days, 1) * 365.25
    var = float(np.quantile(portfolio_returns, 0.05))
    window = max(int(round(sessions_per_year / 12)), 5)  # environ 30 jours calendaires
    rolling = pd.Series(curve).pct_change(window).dropna()

    correlation = returns.corr()
    high_pairs = [
        (a, b, round(float(correlation.loc[a, b]), 2))
        for i, a in enumerate(correlation.columns)
        for b in correlation.columns[i + 1:]
        if correlation.loc[a, b] >= settings.high_correlation
    ]
    for a, b, value in high_pairs:
        warnings.append(
            f"{a} et {b} évoluent presque ensemble (corrélation {value:.2f}) : "
            "détenir les deux diversifie peu."
        )

    # --- Sensibilité à l'indice de référence et scénarios ---
    beta = None
    stress: list[StressLine] = []
    years = max((returns.index[-1] - returns.index[0]).days / 365.25, 0.1)
    period = f"sur la période mesurée ({years:.1f} ans)".replace(".", ",")
    bench = market.adjusted.get(settings.benchmark)
    if bench is not None and len(bench) >= MIN_HISTORY:
        bench_currency = market.quote_currency(settings.benchmark, summary.base_currency)
        try:
            bench_returns = to_base(bench, bench_currency, market).pct_change()
            joined = pd.concat(
                [pd.Series(portfolio_returns, index=returns.index), bench_returns], axis=1, join="inner"
            ).dropna()
            if len(joined) >= MIN_HISTORY and joined.iloc[:, 1].var() > 0:
                beta = float(joined.iloc[:, 0].cov(joined.iloc[:, 1]) / joined.iloc[:, 1].var())
                loss_pct = beta * CRASH_PCT
                stress.append(
                    StressLine(
                        scenario=f"L'indice de référence perd {abs(CRASH_PCT):.0f} %",
                        loss_base=round(total * loss_pct / 100, 2),
                        loss_pct=round(loss_pct, 1),
                        method=f"estimation par la sensibilité mesurée (bêta {beta:.2f}) ; en krach réel, "
                               "les actifs chutent souvent plus ensemble que ne le dit ce chiffre",
                    )
                )
        except KeyError:
            pass
    if len(rolling):
        worst = float(rolling.min()) * 100
        stress.append(
            StressLine(
                scenario=f"Répétition du pire mois {period}",
                loss_base=round(total * worst / 100, 2),
                loss_pct=round(worst, 1),
                method="pire variation sur 30 jours de la répartition actuelle, appliquée aux cours passés",
            )
        )
    stress.append(
        StressLine(
            scenario=f"Pire baisse sommet-creux {period}",
            loss_base=round(total * float(drawdown.min()), 2),
            loss_pct=round(float(drawdown.min()) * 100, 1),
            method="répartition actuelle appliquée aux cours passés",
        )
    )
    if foreign > 0:
        loss_pct = foreign * FX_SHOCK_PCT / 100
        stress.append(
            StressLine(
                scenario=f"Les devises étrangères perdent {abs(FX_SHOCK_PCT):.0f} % face au {summary.base_currency}",
                loss_base=round(total * loss_pct / 100, 2),
                loss_pct=round(loss_pct, 1),
                method="exposition par devise de cotation ; un ETF Monde coté en euros reste exposé au dollar "
                       "par ses composants, ce que ce calcul ne voit pas",
            )
        )

    return RiskReport(
        available=True,
        n_sessions=len(returns),
        tickers=list(returns.columns),
        excluded=excluded,
        top_weight_pct=base.top_weight_pct,
        effective_positions=base.effective_positions,
        volatility_pct=round(float(portfolio_returns.std(ddof=1)) * math.sqrt(sessions_per_year) * 100, 1),
        max_drawdown_pct=round(float(drawdown.min()) * 100, 1),
        var95_1d_pct=round(var * 100, 2),
        cvar95_1d_pct=round(float(portfolio_returns[portfolio_returns <= var].mean()) * 100, 2),
        worst_30d_pct=round(float(rolling.min()) * 100, 1) if len(rolling) else None,
        beta=round(beta, 2) if beta is not None else None,
        correlation={a: {b: round(float(correlation.loc[a, b]), 2) for b in correlation.columns} for a in correlation.columns},
        high_pairs=high_pairs,
        foreign_pct=base.foreign_pct,
        stress=stress,
        warnings=warnings,
    )


def size_position(
    capital: float,
    entry: float,
    stop: float,
    risk_pct: float = 1.0,
    max_position_pct: float = 20.0,
    fee_per_order: float = 0.0,
    fx_rate: float = 1.0,
    allow_fractions: bool = False,
) -> PositionSize:
    """Combien de titres acheter pour ne perdre que `risk_pct` % du capital si le stop est touché.

    Args:
        capital: capital total, en devise du portefeuille.
        entry, stop: cours d'entrée et seuil d'invalidation, en devise de l'actif.
        risk_pct: part du capital que l'on accepte de perdre sur cette opération.
        max_position_pct: plafond de la position, en % du capital.
        fee_per_order: frais fixes par ordre (comptés à l'achat et à la vente).
        fx_rate: valeur d'une unité de la devise de l'actif en devise du portefeuille.
        allow_fractions: autorise les fractions de titres (cryptos, certains courtiers).
    """
    if capital <= 0 or entry <= 0 or stop <= 0:
        raise ValueError("capital, cours d'entrée et stop doivent être positifs")
    if stop >= entry:
        raise ValueError("pour un achat, le stop doit être sous le cours d'entrée")
    warnings: list[str] = []
    loss_per_share = (entry - stop) * fx_rate
    budget = capital * risk_pct / 100 - 2 * fee_per_order
    if budget <= 0:
        return PositionSize(
            quantity=0, amount_base=0, risk_base=0, risk_pct=0, position_pct=0, capped=False,
            warnings=["Les frais d'aller-retour dépassent à eux seuls le risque accepté : opération trop petite."],
        )
    quantity = budget / loss_per_share
    cap_quantity = (capital * max_position_pct / 100 - fee_per_order) / (entry * fx_rate)
    capped = quantity > cap_quantity
    quantity = max(min(quantity, cap_quantity), 0.0)
    if not allow_fractions:
        quantity = math.floor(quantity)
    amount = quantity * entry * fx_rate + (fee_per_order if quantity else 0.0)
    risk = quantity * loss_per_share + (2 * fee_per_order if quantity else 0.0)
    if quantity == 0:
        warnings.append("Capital insuffisant pour acheter un seul titre en respectant ces règles.")
    if capped:
        warnings.append(
            f"Le stop est proche : la règle du risque seule conduirait à engager plus de "
            f"{max_position_pct:g} % du capital. La taille est ramenée au plafond."
        )
    distance = (entry - stop) / entry * 100
    if distance < 1:
        warnings.append(
            f"Stop à {distance:.2f} % du cours : le bruit quotidien suffit à le déclencher."
        )
    if amount and fee_per_order and 2 * fee_per_order / amount > 0.01:
        warnings.append(
            f"Les frais d'aller-retour représentent {2 * fee_per_order / amount * 100:.1f} % du montant engagé."
        )
    return PositionSize(
        quantity=quantity,
        amount_base=round(amount, 2),
        risk_base=round(risk, 2),
        risk_pct=round(risk / capital * 100, 2),
        position_pct=round(amount / capital * 100, 1),
        capped=capped,
        warnings=warnings,
    )
