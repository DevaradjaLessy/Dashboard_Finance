"""Tests de la chaîne complète avec des agents LLM simulés (aucun appel réseau)."""

from __future__ import annotations

import pytest

import database
import html_report
import orchestrator
import telegram_notifier
from agents import cio_agent, news_agent, quant_agent
from agents.news_agent import NewsReport
from config import get_settings
from simulation import simulate
from tests.conftest import (
    fake_decision, fake_news_analysis, fake_news_items, fake_risk_analysis, make_ohlcv,
)


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    """Branche des données synthétiques et des réponses LLM fixes sur l'orchestrateur."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    calls: list[str] = []
    state = {"decision": fake_decision()}

    def fake_quant_run(ticker, settings=None):
        return quant_agent.analyze(ticker, make_ohlcv(), "synthétique", settings)

    def fake_llm(role, system, user, schema, settings=None):
        calls.append(role)
        return {"news": fake_news_analysis(), "risk": fake_risk_analysis(), "cio": state["decision"]}[role]

    monkeypatch.setattr(quant_agent, "run", fake_quant_run)
    monkeypatch.setattr(orchestrator, "load_fundamentals", lambda ticker: state.get("fundamentals"))
    monkeypatch.setattr(news_agent, "describe_asset", lambda ticker: ("Actif de test", "actions"))
    monkeypatch.setattr(news_agent, "fetch_news", lambda *a, **k: (fake_news_items(), []))
    for module in ("agents.news_agent", "agents.risk_agent", "agents.cio_agent"):
        monkeypatch.setattr(f"{module}.call_structured", fake_llm)
    return calls, state


def test_analyse_complete_et_garde_fous(pipeline):
    calls, _ = pipeline
    result = orchestrator.run_analysis("TEST", get_settings())
    assert calls == ["news", "risk", "cio"]
    assert result.saved and result.prediction_id is not None

    reco, quant = result.reco, result.quant
    # Le LLM annonçait 90 : la confiance est ramenée au plafond statistique.
    assert reco.confidence == min(90, quant.confidence_cap) and reco.confidence_llm == 90
    # Le prix d'invalidation vient du calcul, pas du LLM.
    level = quant.level("achat_atr_2x")
    assert reco.invalidation_price == level.price < quant.last_close
    # Le modèle proposait une demi-position ; aucun avantage statistique n'étant mesuré en faveur de la
    # hausse, le code la ramène à un quart et le dit.
    expected = 0.5 if quant.edge == "hausse" else 0.25
    assert reco.position_size_pct == pytest.approx(level.base_size_pct * expected, abs=0.06)
    assert quant.edge == "hausse" or any("Taille ramenée" in note for note in reco.notes)

    for section in ("Statistiques et probabilités", "Thèse haussière", "Avocat du diable", "Limites"):
        assert section in result.report_md
    assert "INVESTIR" in result.report_md

    stored = database.get_prediction(result.prediction_id, get_settings().db_path)
    assert stored["verdict"] == "INVESTIR" and stored["entry_price"] == quant.last_close
    reloaded = orchestrator.load_stored(stored)
    assert reloaded.reco == reco and reloaded.quant.paths.dates == quant.paths.dates


def test_deja_enregistre_ne_rappelle_pas_le_llm(pipeline):
    calls, _ = pipeline
    orchestrator.run_analysis("TEST", get_settings())
    calls.clear()
    again = orchestrator.run_analysis("TEST", get_settings(), skip_if_recorded=True)
    assert again.skipped and calls == []


def test_niveau_incoherent_remplace(pipeline):
    _, state = pipeline
    state["decision"] = fake_decision(verdict="VENDRE", niveau_invalidation="achat_atr_2x", facteur_taille="quart")
    result = orchestrator.run_analysis("TEST", get_settings(), save=False)
    assert result.reco.invalidation_key == "vente_atr_2x"
    assert result.reco.invalidation_price > result.quant.last_close
    assert result.reco.position_size_pct == 25.0
    assert any("2 ATR" in note for note in result.reco.notes)


def test_attendre_sans_invalidation_ni_taille(pipeline):
    _, state = pipeline
    state["decision"] = fake_decision(verdict="ATTENDRE", niveau_invalidation="achat_atr_2x", facteur_taille="pleine")
    result = orchestrator.run_analysis("TEST", get_settings(), save=False)
    reco = result.reco
    assert reco.invalidation_price is None and reco.position_size_pct == 0.0
    assert reco.band_low < result.quant.last_close < reco.band_high
    assert "Seuils de révision" in result.report_md


def test_mode_neutre_sans_recommandation(pipeline, monkeypatch):
    monkeypatch.setenv("DISPLAY_MODE", "neutre")
    result = orchestrator.run_analysis("TEST", get_settings(), save=False)
    assert "Scénario central : haussier" in result.report_md
    assert "INVESTIR" not in result.report_md


def test_sans_actualites_le_llm_news_n_est_pas_appele(pipeline, monkeypatch):
    calls, _ = pipeline
    monkeypatch.setattr(news_agent, "fetch_news", lambda *a, **k: ([], ["news.google.com (actif)"]))
    result = orchestrator.run_analysis("TEST", get_settings(), save=False)
    assert calls == ["risk", "cio"]
    assert isinstance(result.news, NewsReport) and result.news.analyse is None
    assert "Aucune actualité exploitable" in result.report_md


def test_page_html_echappe_le_contenu_externe(pipeline):
    _, state = pipeline
    state["decision"] = fake_decision(resume_statistiques='<script>alert("x")</script> [lien](javascript:alert(1))')
    result = orchestrator.run_analysis("TEST", get_settings())
    page = html_report.build_html([result], get_settings())
    assert "<script>alert" not in page and "&lt;script&gt;" in page
    assert 'href="javascript' not in page
    assert "Historique des recommandations" in page and "TEST" in page


def test_simulation_achat_vente_stop_et_levier(pipeline):
    result = orchestrator.run_analysis("TEST", get_settings(), save=False)
    paths = result.quant.paths
    buy = simulate(paths, 1000, "achat", None, round_trip_cost_pct=0.0)
    sell = simulate(paths, 1000, "vente", None, round_trip_cost_pct=0.0)
    # Sans coût ni stop, la vente est le miroir exact de l'achat.
    assert buy.final == pytest.approx([-x for x in sell.final])
    assert buy.mean_final == pytest.approx(10 * result.quant.horizon(30).mean_return_pct, abs=0.05)

    stopped = simulate(paths, 1000, "achat", 2.0, round_trip_cost_pct=0.2)
    assert stopped.stopped_pct > 0
    assert min(stopped.final) >= -1000 * 0.02 - 2.0 - 1e-6  # perte bornée : stop + coûts
    assert stopped.cost_total == 2.0

    levered = simulate(paths, 1000, "achat", None, leverage=5.0)
    assert min(levered.final) >= -1000.0  # on ne perd jamais plus que la mise
    assert levered.p10[-1] <= buy.p10[-1]

    with pytest.raises(ValueError):
        simulate(paths, 1000, "ailleurs")


def test_finalize_borne_la_confiance():
    quant, _ = quant_agent.analyze("TEST", make_ohlcv(), "synthétique", get_settings())
    reco = cio_agent.finalize(fake_decision(confiance=250), quant)
    assert reco.confidence_llm == 100 and reco.confidence <= quant.confidence_cap
    assert cio_agent.finalize(fake_decision(confiance=-5), quant).confidence == 0


def test_telegram_decoupage_et_texte():
    text = "\n".join(f"ligne {i} " + "x" * 80 for i in range(200))
    chunks = telegram_notifier.split_message(text)
    assert all(len(c) <= telegram_notifier.MAX_LENGTH for c in chunks)
    assert "\n".join(chunks) == text
    assert telegram_notifier.split_message("y" * 9000)[0] == "y" * telegram_notifier.MAX_LENGTH
    plain = telegram_notifier.markdown_to_text("## Titre\n\n**gras** et _italique_\n\n| a | b |\n|---|---|\n| 1 | 2 |")
    assert plain == "Titre\n\ngras et italique\n\n| a | b |\n| 1 | 2 |"


def test_telegram_non_configure(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert telegram_notifier.send_report("bonjour", get_settings()) is False


def test_fondamentaux_dans_le_rapport_et_la_base(pipeline):
    import pandas as pd
    import fundamentals as F
    from tests.test_fundamentals import TODAY, prices, statements

    _, state = pipeline
    income, balance, cashflow = statements()
    state["fundamentals"] = F.build("TEST", income, balance, cashflow, prices=prices(), currency="EUR", today=TODAY)
    state["decision"] = fake_decision(
        these_haussiere=["Croissance de 25,0 % du chiffre d'affaires, PER de 25,0 et 987,6 % inventés."]
    )
    result = orchestrator.run_analysis("TEST", get_settings())
    report = result.report_md
    assert "## 2. Fondamentaux" in report and "Dette nette / EBITDA : 1,00" in report
    assert "| 2025-12-31 |" in report and "Lecture des comptes" in report
    # Les ratios des comptes sont reconnus ; le chiffre inventé est signalé.
    limits = report.split("## 11. Limites")[1]
    assert "987,6 %" in limits and "25,0" not in limits.split("(non vérifiés)")[1].split(".")[0]
    reloaded = orchestrator.load_stored(database.get_prediction(result.prediction_id, get_settings().db_path))
    assert reloaded.fundamentals is not None and reloaded.fundamentals.per == 25.0


def test_sans_fondamentaux_le_rapport_le_dit(pipeline):
    result = orchestrator.run_analysis("TEST", get_settings(), save=False)
    assert result.fundamentals is None
    assert "uniquement technique" in result.report_md


def test_analyse_lancee_au_niveau_choisi_avec_la_question(pipeline, monkeypatch, capsys):
    import budget
    import main
    import orchestrator

    calls, state = pipeline
    monkeypatch.setattr(budget, "interpret", lambda text, settings=None, ask=None: {
        "actifs": ["TEST"], "niveau": "rapide", "question": "Faut-il renforcer TEST ?", "raison": "Point de situation.", "interpreted": True})
    seen = {}
    real = orchestrator.cio_agent.decide
    monkeypatch.setattr(orchestrator.cio_agent, "decide", lambda *args, **kwargs: seen.update(question=args[6] if len(args) > 6 else kwargs.get("question")) or real(*args, **kwargs))
    code = main.main(["--from-question", "--question", "je renforce test ?", "--manual", "--no-save"])
    out = capsys.readouterr().out
    assert code == 0 and "niveau « rapide »" in out and "Votre question :** Faut-il renforcer TEST ?" in out
    assert seen["question"] == "Faut-il renforcer TEST ?"
    assert get_settings().model_for("cio") == "claude-sonnet-5-6" and get_settings().effort_for("risk") == "low"  # modèles du niveau rapide
