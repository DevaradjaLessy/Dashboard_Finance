"""Non-régression des défauts relevés par le troisième audit (portefeuille, fondamentaux, alertes, simulateur)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import alerts
import etf
import fundamentals as F
import portfolio as pf
import portfolio_risk as pr
import simulator as sim
from config import get_settings
from tests.test_fundamentals import TODAY, statements
from tests.test_opportunity_alerts import frame
from tests.test_portfolio import DATES, flat, market, random_walk, tx


# --- Divisions d'actions ------------------------------------------------------------------
def test_division_d_actions_appliquee_aux_operations_anterieures():
    # La source affiche des cours déjà divisés par 10 : 115 au lieu de 1 150 avant la division.
    m = market(AAA=[115.0] * 100 + [140.0] * 100)
    m.meta["AAA"]["splits"] = [(DATES[50].strftime("%Y-%m-%d"), 10.0)]
    journal = [tx(10, "AAA", "ACHAT", 10, 1150.0), tx(60, "AAA", "ACHAT", 5, 115.0)]
    summary = pf.summarize(journal, m, today=DATES[-1].date())
    position = summary.positions[0]
    assert position.quantity == 105 and position.avg_cost == pytest.approx(115.0)
    assert position.pnl_pct == pytest.approx((140 / 115 - 1) * 100, abs=0.01)  # +21,7 %, et non -88 %
    assert any("division d'actions" in note for note in summary.notes)
    history = pf.value_history(journal, m)
    assert history["value"].iloc[-1] == pytest.approx(105 * 140)
    assert history["index"].iloc[-1] == pytest.approx(100 * 140 / 115, rel=1e-6)


# --- Devises ------------------------------------------------------------------------------
def test_action_de_londres_saisie_en_livres():
    m = market(TSCO=flat(350.0))  # cotée 350 pence
    m.meta["TSCO"]["currency"] = "GBp"
    m.fx["GBp"] = pd.Series(0.0118, index=DATES)
    m.fx["GBP"] = pd.Series(1.18, index=DATES)
    journal = [pf.Transaction(trade_date=DATES[0].strftime("%Y-%m-%d"), ticker="TSCO", kind="ACHAT",
                              quantity=100, price=3.0, currency="GBP")]
    position = pf.summarize(journal, m, today=DATES[-1].date()).positions[0]
    assert position.invested_base == pytest.approx(354.0)  # 100 × 3 £ × 1,18
    assert position.value_base == pytest.approx(413.0)  # 100 × 350 pence × 0,0118, et non 41 300
    assert position.pnl_local_pct == pytest.approx(16.67, abs=0.01)


def test_devise_incoherente_signalee_et_devise_invalide_refusee(tmp_path):
    m = market(AAA=flat(100.0))
    summary = pf.summarize([tx(0, "AAA", "ACHAT", 1, 100, currency="USD")], m, today=DATES[-1].date())
    assert any("saisies en USD alors que l'actif cote en EUR" in note for note in summary.notes)
    with pytest.raises(pf.PortfolioError, match="non reconnue"):
        pf.add_transaction(tx(0, "AAA", "ACHAT", 1, 100, currency="US$"), tmp_path / "p.db")
    pf.add_transaction(tx(0, "AAA", "ACHAT", 1, 100, currency="GBp"), tmp_path / "p.db")


def test_taux_de_change_pris_a_la_date_du_cours():
    m = market(BBB=flat(100.0, 150))  # cotation arrêtée au 150e jour ; le dollar passe de 0,90 à 0,99 au 100e
    m.fx["USD"] = pd.Series([0.90] * 100 + [0.99] * 60 + [1.50] * 40, index=DATES)
    journal = [tx(0, "BBB", "ACHAT", 10, 100, currency="USD")]
    summary = pf.summarize(journal, m, today=DATES[-1].date())
    history = pf.value_history(journal, m)
    assert summary.value_base == pytest.approx(990.0) == pytest.approx(history["value"].iloc[-1])


# --- Performance pondérée par le temps -------------------------------------------------------
def test_gros_versement_le_jour_d_une_hausse():
    prices = [100.0] * 50 + [102.0] * 150
    m = market(AAA=prices)
    # 1 000 déjà en portefeuille ; 10 000 de plus achetés à 100 le jour où le cours finit à 102.
    journal = [tx(0, "AAA", "ACHAT", 10, 100), tx(50, "AAA", "ACHAT", 100, 100)]
    history = pf.value_history(journal, m)
    assert history["index"].iloc[-1] == pytest.approx(102.0)  # +2 %, et non +20 %
    with_fees = pf.value_history([tx(0, "AAA", "ACHAT", 10, 100), tx(50, "AAA", "ACHAT", 100, 102, fees=50)], m)
    # Ce jour-là : +20 sur l'ancienne position, -50 de frais, rapportés à 1 000 + 10 250 investis.
    assert with_fees["index"].iloc[-1] == pytest.approx(100 * (1 - 30 / 11250), rel=1e-6)


def test_etalon_indice_jamais_negatif():
    m = market(AAA=[100.0] * 100 + [200.0] * 100, IDX=flat(100.0))
    history = pf.value_history([tx(0, "AAA", "ACHAT", 10, 100), tx(150, "AAA", "VENTE", 10, 200)], m)
    equivalent = pf.benchmark_equivalent(history, m.adjusted["IDX"])
    assert equivalent.min() >= 0 and equivalent.iloc[-1] == 0.0


# --- Risque -------------------------------------------------------------------------------
def test_position_recente_ecartee_des_mesures_de_risque():
    old, other = random_walk(1), random_walk(2)
    m = market(AAA=old, DDD=other)
    recent = pd.Series(random_walk(3, 80), index=DATES[-80:])
    m.prices["NEW"] = m.adjusted["NEW"] = recent
    m.meta["NEW"] = {"name": "Récente", "instrument_type": "EQUITY", "currency": "EUR"}
    journal = [tx(0, "AAA", "ACHAT", 50, old[0]), tx(0, "DDD", "ACHAT", 50, other[0]),
               tx(125, "NEW", "ACHAT", 1, float(recent.iloc[5]))]
    report = pr.assess(pf.summarize(journal, m, today=DATES[-1].date()), m, get_settings())
    assert report.excluded == ["NEW"] and report.n_sessions == 199  # et non 79
    assert any("NEW" in w and "exclues" in w for w in report.warnings)
    assert all("trois dernières années" not in s.scenario for s in report.stress)


# --- Alertes ------------------------------------------------------------------------------
def test_alerte_non_remise_est_representee(tmp_path):
    db = tmp_path / "a.db"
    alerts.add_rule(alerts.Rule(ticker="AAA", kind="prix_au_dessus", threshold=110), db)
    data = frame([100.0] * 260 + [112.0])
    fetch = lambda ticker: data  # noqa: E731

    messages, errors = alerts.check_all(db, fetch, deliver=lambda found: False)  # Telegram en panne
    assert len(messages) == 1 and "envoi" in errors and alerts.recent_events(db_path=db) == []
    sent: list[str] = []
    messages, errors = alerts.check_all(db, fetch, deliver=lambda found: sent.extend(found) or True)
    assert len(sent) == 1 and errors == {} and len(alerts.recent_events(db_path=db)) == 1
    assert alerts.check_all(db, fetch, deliver=lambda found: True)[0] == []  # déjà remise : silence


# --- Simulateur -----------------------------------------------------------------------------
def test_fenetres_sans_versement_en_trop():
    prices = pd.Series(100.0, index=pd.bdate_range("2020-01-01", "2023-12-29"))
    latest, rolling = sim.compare_strategies(prices, total=12_000, months=12)
    monthly = next(r for r in latest if r.key == "mensuel")
    assert monthly.orders == 12 and monthly.invested == pytest.approx(12_000)
    window = prices.loc[(prices.index >= "2021-03-01") & (prices.index < "2022-03-01")]
    assert sim.run_strategy("mensuel", window, 12_000).orders == 12


def test_monte_carlo_tire_tous_les_mois_avec_le_meme_poids():
    history = pd.Series(np.r_[np.zeros(108), np.full(12, 0.01)])  # les 12 derniers mois sont reconnaissables
    result = sim.monte_carlo(history, initial=1000, monthly=0, years=10, n_paths=4000, seed=2)
    # Part attendue des mois « récents » dans les tirages : 12 / 120 = 10 %.
    mean_growth = np.log(result.p50[-1] / 1000) / (120 * np.log(1.01))
    assert mean_growth == pytest.approx(0.10, abs=0.025)


# --- ETF ------------------------------------------------------------------------------------
def test_risque_des_fonds_mesure_sur_la_periode_commune():
    dates = pd.bdate_range("2019-01-01", periods=1600)
    rng = np.random.default_rng(8)
    path = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, 1600)))
    path[200:260] *= np.linspace(1, 0.6, 60)  # krach ancien, antérieur au second fonds
    path[260:] *= 0.6
    m = pf.MarketData(base="EUR")
    for ticker, start in (("LONG", 0), ("COURT", 800)):
        m.adjusted[ticker] = m.prices[ticker] = pd.Series(path[start:], index=dates[start:])
        m.meta[ticker] = {"name": ticker, "instrument_type": "ETF", "currency": "EUR"}
    lines = {line.ticker: line for line in etf.compare(["LONG", "COURT"], m).lines}
    assert lines["LONG"].max_drawdown_pct == lines["COURT"].max_drawdown_pct
    assert lines["LONG"].volatility_pct == lines["COURT"].volatility_pct


# --- Fondamentaux -----------------------------------------------------------------------------
def pence_prices() -> pd.Series:
    index = pd.to_datetime(["2022-12-30", "2023-12-29", "2024-12-31", "2025-12-31", "2026-06-29"])
    return pd.Series([6000.0, 9000.0, 18000.0, 24000.0, 30000.0], index=index)  # en pence


def test_cours_en_pence_converti_en_livres():
    income, balance, cashflow = statements()
    paid = pd.Series([200.0, 400.0], index=pd.to_datetime(["2025-06-01", "2026-06-01"]))  # dividendes en pence
    f = F.build("TSCO.L", income, balance, cashflow, prices=pence_prices(), dividends=paid, currency="GBp", today=TODAY)
    assert f.per == 25.0 and f.valuation_reliable  # 300 £ / 12 £, et non 2 500
    assert f.dividend_yield_pct == pytest.approx(1.33, abs=0.01) and f.payout_ratio_pct == 33.0
    assert any("pence" in note for note in f.notes)


def test_valorisation_masquee_si_devise_differente_ou_invraisemblable():
    income, balance, cashflow = statements()
    index = pd.to_datetime(["2022-12-30", "2023-12-29", "2024-12-31", "2025-12-31", "2026-06-29"])
    usd_prices = pd.Series([60.0, 90.0, 180.0, 240.0, 300.0], index=index)
    adr = F.build("TSM", income, balance, cashflow, prices=usd_prices, currency="USD", today=TODAY, statements_currency="TWD")
    assert not adr.valuation_reliable and adr.per is None and adr.price_to_book is None and adr.market_cap is None
    assert all(y.per_at_close is None for y in adr.years) and adr.roe_pct is not None  # les ratios de comptes restent
    assert any("TWD" in note for note in adr.notes) and "PER" in adr.missing

    tiny = pd.Series([6.0, 9.0, 18.0, 24.0, 12.0], index=index)  # PER de 1 : invraisemblable
    odd = F.build("NVO", income, balance, cashflow, prices=tiny, currency="USD", today=TODAY)
    assert not odd.valuation_reliable and odd.per is None
    assert any("invraisemblables" in note for note in odd.notes)

    same = F.build("MC.PA", income, balance, cashflow, prices=usd_prices, currency="EUR", today=TODAY, statements_currency="EUR")
    assert same.valuation_reliable and same.per == 25.0


# --- Dernière séance publiée sans clôture -----------------------------------------------------
def test_cloture_manquante_completee_par_la_fiche_de_l_actif():
    import data_provider as dp

    index = pd.DatetimeIndex(["2026-12-18", "2026-12-21", "2026-12-22"]).tz_localize("America/New_York")
    frame = pd.DataFrame({"Open": [716.97, 731.34, 728.90], "High": [728.45, 733.45, 729.05], "Low": [714.69, 728.35, 724.55],
                          "Close": [727.39, 731.48, np.nan], "Volume": [1e8, 5e7, 4e7]}, index=index)

    class Ticker:
        def __init__(self, meta):
            self.meta = meta

        def get_history_metadata(self):
            return self.meta

    close_time = pd.Timestamp("2026-12-22 16:00", tz="America/New_York")
    filled = dp._fill_last_close(frame, Ticker({"regularMarketPrice": 728.7, "regularMarketTime": close_time}), "SPY")
    assert filled["Close"].iloc[-1] == 728.7 and filled["Open"].iloc[-1] == 728.90  # le reste de la ligne n'est pas touché
    assert pd.isna(frame["Close"].iloc[-1])  # l'original n'est pas modifié
    # Horodatage en secondes, comme le renvoie parfois la source.
    assert dp._fill_last_close(frame, Ticker({"regularMarketPrice": 728.7, "regularMarketTime": int(close_time.timestamp())}))["Close"].iloc[-1] == 728.7
    # Cours daté d'un autre jour, ou fiche vide : la ligne incomplète reste telle quelle (elle sera écartée).
    stale = Ticker({"regularMarketPrice": 731.48, "regularMarketTime": pd.Timestamp("2026-12-21 16:00", tz="America/New_York")})
    assert pd.isna(dp._fill_last_close(frame, stale)["Close"].iloc[-1])
    assert pd.isna(dp._fill_last_close(frame, Ticker({}))["Close"].iloc[-1])
    complete = frame.iloc[:-1]
    assert dp._fill_last_close(complete, stale) is complete  # rien à faire quand la clôture est là
