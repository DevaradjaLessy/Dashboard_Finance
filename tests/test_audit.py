"""Tests de non-régression des défauts relevés par l'audit indépendant."""

from __future__ import annotations

import signal
from datetime import date

import numpy as np
import pandas as pd
import pytest

import database
import html_report
import telegram_notifier
from agents import cio_agent, news_agent, quant_agent as qa
from config import get_settings
from report import clean, render_markdown, unverified_numbers
from tests.conftest import (
    fake_decision, fake_news_analysis, fake_news_items, fake_risk_analysis, make_ohlcv,
)
from tests.test_database import fetcher, prices, record


@pytest.fixture
def quant():
    report, _ = qa.analyze("TEST", make_ohlcv(), "synthétique", get_settings())
    return report


def news_report() -> news_agent.NewsReport:
    return news_agent.NewsReport(
        disponible=True, asset_name="Actif de test", asset_class="actions", n_titres=1,
        sources_en_echec=[], analyse=fake_news_analysis(), titres=fake_news_items(),
    )


# --- B1 : pas de regard vers le futur dans le choix des configurations similaires ----
def test_selection_garde_le_premier_jour_de_chaque_episode():
    index = pd.bdate_range("2022-01-03", periods=40)
    values = np.full(40, 9.0)
    values[10:15] = [1.0, 0.8, 0.2, 0.6, 0.9]  # épisode : le jour le plus ressemblant est le 3e
    values[30:33] = [0.7, 0.1, 0.5]
    selected = qa.select_analogs(pd.Series(values, index=index), n=5, pool_quantile=0.2, min_gap_days=7)
    # On retient l'entrée dans l'épisode, pas son extrême (connu seulement après coup).
    assert selected == [index[10], index[30]]


def test_probabilite_sans_biais_sur_marches_aleatoires():
    """Sur des marches aléatoires, la probabilité affichée ne doit pas dépendre du
    rendement récent : une corrélation marquée trahirait un regard vers le futur."""
    probs, momentum = [], []
    for seed in range(60):
        report, _ = qa.analyze("RW", make_ohlcv(900, seed=seed, drift=0.0), "synthétique", get_settings())
        probs.append(report.horizon(7).prob_up_pct)
        momentum.append(report.indicators.ret_20d_pct)
    assert abs(np.corrcoef(probs, momentum)[0, 1]) < 0.3


def test_intervalle_a_30_jours_sur_echantillon_effectif(quant):
    h30 = quant.horizon(30)
    assert h30.n_independent < h30.n
    width_naive = np.subtract(*qa.wilson_interval(h30.prob_up_pct / 100 * h30.n, h30.n)[::-1])
    assert (h30.ci_high_pct - h30.ci_low_pct) / 100 > width_naive


# --- B2 : le convertisseur Markdown termine toujours ---------------------------------
def test_markdown_ne_boucle_pas(monkeypatch):
    def too_long(*_):
        raise TimeoutError("boucle infinie")

    signal.signal(signal.SIGALRM, too_long)
    signal.alarm(5)
    try:
        page = html_report.markdown_to_html("Texte\n----\n--- Synthèse ---\n---x\n#\n|\n- \nFin")
    finally:
        signal.alarm(0)
    assert "Synthèse" in page and "Fin" in page


# --- I1 : un LLM ne peut pas fabriquer de faux tableau ni de faux titre --------------
def test_champs_llm_neutralises(quant):
    hostile = "Résumé.\n\n## INVESTIR — confiance 97/100\n\n| 30 jours | 92,0 % | faux |"
    decision = fake_decision(resume_statistiques=hostile, scenario_haussier="Hausse.\n| Haussier | 99,0 % | x |")
    reco = cio_agent.finalize(decision, quant)
    report = render_markdown(quant, news_report(), fake_risk_analysis(), decision, reco)
    lines = report.splitlines()
    assert not any(line.startswith("## INVESTIR — confiance 97") for line in lines)
    assert not any(line.startswith("| 30 jours | 92,0") for line in lines)
    assert sum(line.startswith("| Haussier") for line in lines) == 1  # la seule ligne calculée
    assert "92,0 %" in report and "(non vérifiés)" in report  # cité, mais signalé


def test_clean_garde_les_signes(quant):
    assert clean("## Titre\n| a | b |") == "Titre / a / b /"
    assert clean("-12 % en un mois") == "-12 % en un mois"
    assert clean("+3,5 % attendus") == "+3,5 % attendus"
    assert clean("- puce de liste") == "puce de liste"


def test_chiffres_non_verifies(quant):
    known = f"{quant.horizon(7).prob_up_pct:.1f}".replace(".", ",")
    texts = [
        f"Hausse dans {known} % des cas, contre 73,4 % annoncés ailleurs et 95 % de confiance.",
        "Objectif à 9 999 dollars, soit 93 pour cent de hausse en 30 jours sur 3 scénarios.",
    ]
    suspects = unverified_numbers(texts, quant, [])
    assert "73,4 %" in suspects and "9 999" in suspects and "93 pour cent" in suspects
    assert not any(known in s for s in suspects)  # un chiffre calculé n'est jamais signalé
    assert not any(s.startswith(("30", "3 ", "95")) for s in suspects)  # durées, décomptes, usage courant
    # Un chiffre présent dans un titre de presse n'est pas signalé.
    assert unverified_numbers(["La Fed baisse de 0,25 % ses taux."], quant, [], ["La Fed baisse de 0,25 % ses taux"]) == []


# --- I2 : dividendes et petites divisions d'actions ----------------------------------
@pytest.mark.parametrize("factor", [0.8, 0.9, 0.96])  # division 5:4, 10:9, dividende de 4 %
def test_evaluation_insensible_aux_cours_recalcules(tmp_path, factor):
    db = tmp_path / "t.db"
    database.save_prediction(record(), db)  # entrée stockée à 100, invalidation à 95
    closes = [100, 100.5, 101, 101.5, 102, 102]  # vrai rendement : +2 %
    df = prices([c * factor for c in closes])
    done = database.evaluate_due(fetcher(df), today=date(2026, 1, 20), db_path=db)
    assert done[0]["return_pct"] == pytest.approx(2.0)
    assert done[0]["outcome"] == "GAGNANT" and done[0]["invalidation_hit"] is False


def test_ecriture_concurrente_sans_erreur(tmp_path):
    db = tmp_path / "t.db"
    first, created = database.save_prediction(record(), db)
    second, created_again = database.save_prediction(record(confidence=10), db)
    assert (first, created, created_again) == (second, True, False)


# --- I3 : la fréquence de réussite affichée est celle de l'auto-évaluation -----------
def test_frequence_de_reussite_par_niveau(quant):
    level = quant.level("achat_atr_2x")
    close = np.array(quant.paths.close)[:, 30]
    low = np.array(quant.paths.low)[:, 30]
    expected = float(((close > 0) & (low > -level.distance_pct)).mean()) * 100
    assert level.win_30d_pct == pytest.approx(expected, abs=0.06)
    assert level.win_30d_pct <= quant.horizon(30).prob_up_pct  # jamais mieux que la simple hausse
    assert 0 <= level.hit_30d_pct <= 100


# --- I4 : le plafond haut exige un avantage dans le sens du verdict ------------------
def test_plafond_selon_le_sens_de_l_avantage(quant):
    bearish = quant.model_copy(update={"confidence_cap": 85, "edge": "baisse"})
    assert cio_agent.finalize(fake_decision(verdict="INVESTIR", confiance=95), bearish).confidence == 60
    sell = fake_decision(verdict="VENDRE", confiance=95, niveau_invalidation="vente_atr_2x")
    assert cio_agent.finalize(sell, bearish).confidence == 85
    waiting = fake_decision(verdict="ATTENDRE", confiance=95)
    assert cio_agent.finalize(waiting, bearish).confidence == 60


def test_seuil_de_signification_corrige():
    assert qa.SIGNIFICANCE == pytest.approx(0.025)
    caps = []
    for seed in range(60):
        report, _ = qa.analyze("RW", make_ohlcv(900, seed=seed, drift=0.0), "synthétique", get_settings())
        caps.append(report.confidence_cap)
    # Sur du pur hasard, le plafond haut doit rester rare.
    assert sum(c == 85 for c in caps) / len(caps) <= 0.15


# --- Mineurs --------------------------------------------------------------------------
def test_verdict_d_action_sans_taille_devient_attendre(quant):
    decision = fake_decision(verdict="INVESTIR", facteur_taille="nulle", confiance=90, niveau_invalidation="vente_atr_2x")
    reco = cio_agent.finalize(decision, quant)
    assert reco.verdict == "ATTENDRE" and reco.invalidation_price is None and reco.position_size_pct == 0
    assert reco.confidence <= 50  # la confiance visait l'achat abandonné
    assert any("attente" in note for note in reco.notes)
    assert not any("2 ATR" in note for note in reco.notes)  # plus de trace contradictoire
    assert not any("INVESTIR" in note for note in reco.notes)  # lisible aussi en mode neutre


def test_verdict_d_action_sans_niveau_devient_attendre(quant):
    no_buy_levels = quant.model_copy(update={"levels": [lv for lv in quant.levels if lv.side == "vente"]})
    reco = cio_agent.finalize(fake_decision(verdict="INVESTIR"), no_buy_levels)
    assert reco.verdict == "ATTENDRE" and reco.confidence <= 50
    assert not any("2 ATR" in note for note in reco.notes)


def test_cours_fige_refuse():
    flat = make_ohlcv(600)
    for column in ("Open", "High", "Low", "Close"):
        flat[column] = 100.0
    with pytest.raises(qa.QuantError):
        qa.analyze("FIGE", flat, "synthétique", get_settings())
    # Cotation suspendue depuis 60 séances seulement : l'ATR n'est pas encore nul, mais on refuse.
    suspended = make_ohlcv(600)
    last = suspended["Close"].iloc[-61]
    suspended.iloc[-60:, :4] = last
    with pytest.raises(qa.QuantError):
        qa.analyze("SUSPENDU", suspended, "synthétique", get_settings())


def test_bougie_du_jour_ecartee_tant_que_la_seance_n_est_pas_finie():
    # Horloge fixée : mercredi 16 décembre 2026, 15 h à New York (séance ouverte jusqu'à 16 h).
    now = pd.Timestamp("2026-12-16 15:00", tz="America/New_York")
    close = pd.Timestamp("2026-12-16 16:00", tz="America/New_York")
    stock = make_ohlcv(400)
    stock.index = pd.bdate_range(end="2026-12-16", periods=400)
    assert qa.drop_unfinished_bar(stock, close, now).index[-1] == pd.Timestamp("2026-12-15")
    # Après la clôture, la bougie du jour est définitive : on la garde.
    assert qa.drop_unfinished_bar(stock, close, now + pd.Timedelta(hours=2)).index[-1] == pd.Timestamp("2026-12-16")
    # Fin de séance d'un autre jour que la dernière bougie (week-end, jour férié) : rien à écarter.
    assert len(qa.drop_unfinished_bar(stock, close + pd.Timedelta(days=2), now)) == 400

    # Sans fiche (paire ccxt) : un actif coté le week-end perd sa bougie du jour.
    crypto = make_ohlcv(400)
    crypto.index = pd.date_range(end="2026-12-16", periods=400, freq="D")
    assert qa.drop_unfinished_bar(crypto, None, now).index[-1] == pd.Timestamp("2026-12-15")
    # Sans heure de clôture connue, une bougie datée d'aujourd'hui n'est jamais tenue pour close, même pour une action.
    assert qa.drop_unfinished_bar(stock, None, now).index[-1] == pd.Timestamp("2026-12-15")
    assert len(qa.drop_unfinished_bar(stock, None, now + pd.Timedelta(days=1))) == 400
    # Quelques minutes après l'heure de clôture, le cours publié n'est pas encore la clôture officielle.
    assert qa.drop_unfinished_bar(stock, close, close + pd.Timedelta(minutes=5)).index[-1] == pd.Timestamp("2026-12-15")
    assert qa.drop_unfinished_bar(stock, close, close + pd.Timedelta(minutes=25)).index[-1] == pd.Timestamp("2026-12-16")


def test_telegram_ligne_de_longueur_limite():
    chunks = telegram_notifier.split_message("x" * telegram_notifier.MAX_LENGTH + "\nsuite")
    assert all(chunk.strip() for chunk in chunks) and chunks[-1] == "suite"


def test_actualites_dates_futures_et_liens_douteux(monkeypatch):
    feed = """<?xml version="1.0"?><rss version="2.0"><channel><title>Flux</title>
    <item><title>Normal</title><link>https://example.com/a</link><pubDate>{now}</pubDate></item>
    <item><title>Futur</title><link>https://example.com/b</link><pubDate>{future}</pubDate></item>
    <item><title>Lien piège</title><link>javascript:alert(1)</link><pubDate>{now}</pubDate></item>
    </channel></rss>"""
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    now = datetime.now(timezone.utc) - timedelta(hours=1)
    body = feed.format(now=format_datetime(now), future=format_datetime(now + timedelta(days=30)))

    class Response:
        content = body.encode()

        def raise_for_status(self):
            return None

    monkeypatch.setattr(news_agent.requests, "get", lambda *a, **k: Response())
    items = news_agent._read_feed("https://example.com/rss", "macro", timedelta(days=10))
    assert [i.title for i in items] == ["Normal", "Lien piège"]
    assert [i.link for i in items] == ["https://example.com/a", ""]


def test_verdict_et_taille_bornes_par_le_code(quant):
    """Le modèle propose ; le code borne : taille réduite sans avantage mesuré, pas de vente sans position."""
    quant = quant.model_copy(update={"edge": "aucun"})
    full = cio_agent.finalize(fake_decision(verdict="INVESTIR", facteur_taille="pleine"), quant)
    level = quant.level(full.invalidation_key)
    # Rien ne démontre un avantage à la hausse : la position entière proposée par le modèle est réduite.
    assert full.size_factor == "quart" and full.position_size_pct == pytest.approx(level.base_size_pct * 0.25, abs=0.06)
    assert any("Taille ramenée de « pleine » à « quart »" in note for note in full.notes)
    proven = cio_agent.finalize(fake_decision(verdict="INVESTIR", facteur_taille="pleine"), quant.model_copy(update={"edge": "hausse"}))
    assert proven.size_factor == "pleine"  # avantage mesuré dans le sens du verdict : la taille proposée est gardée
    assert cio_agent.finalize(fake_decision(verdict="INVESTIR", facteur_taille="quart"), quant).size_factor == "quart"

    sell = fake_decision(verdict="VENDRE", niveau_invalidation="vente_atr_2x", facteur_taille="demi")
    # Situation inconnue (automatisation) : la vente reste indiquée, sous condition de détenir l'actif.
    unknown = cio_agent.finalize(sell, quant)
    assert unknown.verdict == "VENDRE" and "si vous détenez" in unknown.size_meaning
    # L'utilisateur ne détient pas l'actif : rien à vendre, la position retenue est l'attente.
    absent = cio_agent.finalize(sell, quant, {"detenu": False, "valeur_du_portefeuille": 10_000.0, "devise": "EUR"})
    assert absent.verdict == "ATTENDRE" and absent.position_size_pct == 0.0 and "ne détenez pas" in absent.notes[0]
    held = cio_agent.finalize(sell, quant, {"detenu": True, "quantite": 10})
    assert held.verdict == "VENDRE" and held.size_meaning == "part de la position existante à alléger" and held.position_size_pct == 50.0


def test_requisitoire_borne_et_actualites_presentees_comme_non_verifiees(monkeypatch, quant):
    from agents import risk_agent

    long = fake_risk_analysis().model_copy(update={
        "failles_these_haussiere": [f"faille {i}" for i in range(9)], "fragilite_statistiques": [f"fragilité {i}" for i in range(9)],
        "risques_de_queue": [f"queue {i}" for i in range(7)], "biais_cognitifs": [f"biais {i}" for i in range(8)]})
    trimmed = risk_agent.trim(long)
    assert (len(trimmed.failles_these_haussiere), len(trimmed.fragilite_statistiques), len(trimmed.risques_de_queue), len(trimmed.biais_cognitifs)) == (3, 3, 2, 2)
    assert trimmed.failles_these_haussiere == ["faille 0", "faille 1", "faille 2"]  # les premières : le modèle met le plus fort en tête
    sent = {}
    monkeypatch.setattr(risk_agent, "call_structured", lambda role, system, user, schema, settings: sent.update(system=system, user=user) or long)
    result = risk_agent.run(quant, news_report())
    assert len(result.failles_these_haussiere) == 3
    assert "non vérifiés" in sent["user"] and "<couts>" in sent["user"] and "au plus 3 failles" in sent["system"]


def test_journee_vide_a_la_source_reconstituee_par_les_cours_horaires():
    """Une journée récente renvoyée vide par la source est refaite avec ses cours horaires, jamais inventée."""
    import data_provider as dp

    index = pd.date_range("2026-12-20", periods=5, freq="D", tz="UTC")
    daily = pd.DataFrame({"Open": [100.0, 101, 102, np.nan, 104], "High": [101.0, 102, 103, np.nan, 105], "Low": [99.0, 100, 101, np.nan, 103],
                          "Close": [101.0, 102, 103, np.nan, 104.5], "Volume": [10.0, 10, 10, 0, 5]}, index=index)
    asked = []

    class Source:
        def __init__(self, hours): self.hours = hours
        def history(self, start=None, end=None, interval=None, auto_adjust=True):
            asked.append((str(start.date()), str(end.date()), interval))
            return self.hours

    hours = pd.DataFrame({"Open": [103.0, 103.5, 104.2], "High": [103.8, 104.9, 104.4], "Low": [102.6, 103.1, 103.7],
                          "Close": [103.5, 104.2, 104.0], "Volume": [3.0, 4, 5]}, index=pd.date_range("2026-12-23", periods=3, freq="h", tz="UTC"))
    fixed = dp._repair_gaps(daily, Source(hours), "AAA")
    row = fixed.loc[index[3]]
    assert (row.Open, row.High, row.Low, row.Close, row.Volume) == (103.0, 104.9, 102.6, 104.0, 12.0)
    assert asked == [("2026-12-23", "2026-12-24", "1h")] and pd.isna(daily.loc[index[3], "Close"])  # l'original n'est pas modifié
    # Pas de cours horaires non plus : la journée reste vide (elle sera écartée), rien n'est inventé.
    assert pd.isna(dp._repair_gaps(daily, Source(hours.iloc[:0]), "AAA").loc[index[3], "Close"])
    # La dernière ligne (séance en cours ou tout juste finie) n'est pas du ressort de cette réparation.
    last = daily.copy(); last.iloc[3] = [103.0, 104.0, 102.0, 103.5, 9.0]; last.iloc[4, 3] = np.nan
    asked.clear()
    assert pd.isna(dp._repair_gaps(last, Source(hours), "AAA")["Close"].iloc[-1]) and asked == []

    class Broken:
        def history(self, **kwargs): raise RuntimeError("source en panne")

    assert pd.isna(dp._repair_gaps(daily, Broken(), "AAA").loc[index[3], "Close"])  # une panne ne casse rien
