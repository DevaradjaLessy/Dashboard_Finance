"""Sentinelle : faits relevés par le code, tri, analyse, seconde contradiction, alerte et plafonds."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import budget
import database
import orchestrator
import sentinelle
from config import get_settings
from tests.conftest import fake_decision
from tests.test_pipeline import pipeline  # noqa: F401 — données synthétiques et réponses de modèles fixes

NOW = datetime(2026, 12, 28, 22, 0, tzinfo=timezone.utc)


def row(ticker: str, **overrides) -> dict:
    base = {"ticker": ticker, "name": f"Société {ticker}", "category": "Actions", "currency": "USD", "price": 100.0, "date": "2026-12-28",
            "day_pct": 0.3, "month_pct": 1.0, "quarter_pct": 2.0, "year_pct": 10.0, "sessions": 2000, "analysable": True,
            "volatility_pct": 20.0, "regime": "calme", "range_low_pct": -8.0, "range_high_pct": 9.0}
    return {**base, **overrides}


def listing(*rows) -> dict:
    return {"generated_at": "2026-12-28T21:00:00Z", "assets": list(rows)}


def reco(verdict: str, confidence: int = 60) -> SimpleNamespace:
    return SimpleNamespace(verdict=verdict, confidence=confidence, invalidation_price=92.5, invalidation_distance_pct=-7.5,
                           invalidation_label="deux fois la variation habituelle", position_size_pct=5.0,
                           size_meaning="un quart de la taille pleine", notes=["Taille ramenée à un quart : aucun avantage mesuré."])


def result(verdict: str, confidence: int = 60, prediction_id=None) -> SimpleNamespace:
    return SimpleNamespace(reco=reco(verdict, confidence), models={"cio": "claude-opus-5-6"}, prediction_id=prediction_id)


@pytest.fixture
def chain(tmp_path, monkeypatch):
    """Une ronde dont chaque étape payante est remplacée par un témoin qui note son passage."""
    monkeypatch.setenv("WATCHLIST", "AAA,BBB")
    calls: list[str] = []
    state = {"choice": "AAA", "reason": "Forte baisse accompagnée d'une actualité identifiée.", "first": "INVESTIR", "second": "INVESTIR",
             "second_ok": True, "level": "standard"}

    def ask(role, system, user, schema, settings):
        calls.append("tri")
        assert role == "veille" and "<fiches>" in user
        return schema(choix=state["choice"], raison=state["reason"])

    def analyse(ticker, plan, request):
        calls.append(f"analyse:{ticker}:{plan['level']}")
        return result(state["first"], 62)

    def second(first, opinion, request):
        calls.append(f"second:{opinion['model']}")
        if state["second"] == "panne":
            raise RuntimeError("modèle indisponible")
        return result(state["second"], 55)

    def save(final):
        calls.append(f"save:{final.reco.verdict}")
        return SimpleNamespace(prediction_id=7)

    sent: list[str] = []
    kwargs = dict(ask=ask, analyse=analyse, second=second, save=save, notify=lambda text, settings: sent.append(text) or True,
                  plan_first=lambda settings: {"level": state["level"], "reason": "aucun niveau n'est finançable", "cost": 0.18},
                  plan_second=lambda settings: {"ok": state["second_ok"], "reason": "solde insuffisant", "model": "openai/gpt-6.3-astra",
                                                "effort": "high", "cio": "claude-opus-5-6", "cio_effort": "high"},
                  alert_dir=tmp_path / "alertes", verify=lambda cards, now: (cards, []))
    def rows(now):  # les cours du catalogue sont ceux du jour de la ronde
        day = now.strftime("%Y-%m-%d")
        return listing(row("AAA", day_pct=-6.0, month_pct=-15.0, date=day), row("BBB", date=day), row("CCC", month_pct=20.0, date=day),
                       row("DDD", analysable=False, day_pct=-9.0, date=day))

    run = lambda now=NOW, **more: sentinelle.run(get_settings(), rows(now), None, now, **{**kwargs, **more})  # noqa: E731
    return SimpleNamespace(calls=calls, state=state, run=run, sent=sent, alerts=tmp_path / "alertes")


def test_faits_releves_par_le_code():
    """Seuls des écarts mesurés font une fiche ; les actifs suivis passent devant ; rien d'inanalysable."""
    watch = {"signals": [
        {"at": "2026-12-28T20:00:00Z", "ticker": "NEWS", "niveau": "important", "resume": "Résultats annuels publiés.",
         "titres": [{"source": "A"}, {"source": "B"}]},
        {"at": "2026-12-20T20:00:00Z", "ticker": "VIEUX", "niveau": "important", "resume": "Ancien.", "titres": [{"source": "A"}]},
        {"at": "2026-12-28T20:00:00Z", "ticker": "CALME", "niveau": "à surveiller", "resume": "Mineur.", "titres": []}]}
    rows = listing(row("CALME"), row("VIEUX"), row("NEWS"), row("JOUR", day_pct=-4.5), row("MOIS", month_pct=-20.0),
                   row("HAUT", month_pct=20.0), row("COURT", analysable=False, day_pct=-9.0), row("VU", day_pct=-9.0),
                   row("SUIVI", day_pct=2.6))
    cards = sentinelle.candidates(rows, ["suivi"], watch, NOW, skip={"VU"})
    by = {c["ticker"]: c for c in cards}
    assert set(by) == {"NEWS", "JOUR", "MOIS", "HAUT", "SUIVI"}  # ni calme, ni actualité ancienne, ni historique court, ni déjà vu
    assert cards[0]["ticker"] == "SUIVI" and by["SUIVI"]["watched"]  # un actif suivi passe devant
    assert "2 médias" in by["NEWS"]["flags"][0] and "séance inhabituelle" in by["JOUR"]["flags"][0]
    assert "baisse sur un mois" in by["MOIS"]["flags"][0] and "hausse sur un mois" in by["HAUT"]["flags"][0]
    many = listing(*[row(f"T{i}", day_pct=-4.0 - i) for i in range(20)])
    assert len(sentinelle.candidates(many, [], None, NOW)) == sentinelle.MAX_CANDIDATES
    assert sentinelle.candidates(None, ["AAA"], None, NOW) == [] and sentinelle.candidates({"assets": [{"ticker": "X"}]}, [], None, NOW) == []
    text = sentinelle.facts_text(cards)
    assert "SUIVI — Société SUIVI (Actions, actif suivi)" in text and "Relevé pour :" in text


def test_tri_borne_par_le_code():
    cards = sentinelle.candidates(listing(row("AAA", day_pct=-6.0)), [], None, NOW)
    settings = get_settings()
    answer = lambda choix, raison: (lambda role, system, user, schema, s: schema(choix=choix, raison=raison))  # noqa: E731
    assert sentinelle.triage([], settings, answer("AAA", "x"))[0] is None  # rien à trier : aucun appel
    assert sentinelle.triage(cards, settings, answer("aaa", "Séance très inhabituelle."))== ("AAA", "Séance très inhabituelle.")
    assert sentinelle.triage(cards, settings, answer("AUCUN", "Rien de précis."))== (None, "Rien de précis.")
    assert sentinelle.triage(cards, settings, answer("ZZZ", "Inventé."))[0] is None  # un actif absent des fiches est refusé
    # Un chiffre absent des fiches : la raison du modèle est remplacée par les faits du code.
    picked, reason = sentinelle.triage(cards, settings, answer("AAA", "Le titre pourrait gagner 37 % d'ici un mois."))
    assert picked == "AAA" and "37" not in reason and "séance inhabituelle" in reason
    # Une adresse glissée dans la raison n'est pas recopiée.
    assert "http" not in sentinelle.triage(cards, settings, answer("AAA", "Voir https://exemple.fr/achat maintenant"))[1]

    def broken(*args):
        raise RuntimeError("panne")
    picked, reason = sentinelle.triage(cards, settings, broken)
    assert picked is None and "aucune analyse lancée" in reason


def test_chaine_complete_jusqu_a_l_alerte(chain):
    round_ = chain.run()
    assert chain.calls == ["tri", "analyse:AAA:standard", "second:openai/gpt-6.3-astra", "save:INVESTIR"]
    assert round_["picked"] == "AAA" and round_["first_verdict"] == "INVESTIR" and round_["final_verdict"] == "INVESTIR"
    assert round_["second_model"] == "openai/gpt-6.3-astra" and round_["alerted"] and round_["prediction_id"] == 7
    files = list(chain.alerts.glob("*.md"))
    assert len(files) == 1 and files[0].name.endswith("-AAA.md")
    text = files[0].read_text(encoding="utf-8")
    title = text.splitlines()[0]
    assert title == "🟢 AAA — achat à étudier (INVESTIR, confiance 55/100)"
    for expected in ("## 🟢 Société AAA (AAA) : un achat se défend", "| **Verdict** | INVESTIR — maintenu après une seconde contradiction |",
                     "| **Cours** | 100,00 USD au 2026-12-28 |", "| **L'idée est invalidée si** | le cours passe sous 92,50 USD (à 7,5 % du cours) |",
                     "| **Taille indicative** | 5,0 % du capital au plus — un quart de la taille pleine |", "### Pourquoi cet actif est ressorti",
                     "2. **claude-haiku-5-5** a choisi", "3. **claude-opus-5-6** a rédigé l'analyse : INVESTIR, confiance 62/100.",
                     "4. **openai/gpt-6.3-astra** a attaqué cette thèse", "Aucun ordre n'est passé", "Garde-fous appliqués par le code"):
        assert expected in text, expected
    assert chain.sent and chain.sent[0].startswith(title)
    # La ronde est gardée, et le même actif n'est pas réexaminé avant le délai.
    rounds = sentinelle.recent_rounds()
    assert len(rounds) == 1 and rounds[0]["picked"] == "AAA" and json.loads(rounds[0]["candidates"])[0]["ticker"] == "AAA"
    chain.calls.clear(); chain.state["choice"] = "AAA"
    again = chain.run(NOW + timedelta(days=1))
    assert [c["ticker"] for c in again["candidates"]] == ["CCC"] and again["picked"] is None  # AAA écarté ; le tri ne peut pas le choisir
    assert chain.calls == ["tri"]
    view = sentinelle.public_view(now=NOW)
    assert len(view["rounds"]) == 2 and view["rounds"][1]["candidates"][0] == "AAA" and view["rounds"][1]["alerted"] is True


def test_attendre_ne_coute_ni_contradiction_ni_alerte(chain):
    chain.state["first"] = "ATTENDRE"
    round_ = chain.run()
    assert chain.calls == ["tri", "analyse:AAA:standard", "save:ATTENDRE"] and not round_["alerted"] and round_["second_model"] is None
    assert not chain.alerts.exists() and chain.sent == []


def test_contradiction_qui_ramene_a_attendre(chain, monkeypatch):
    chain.state["second"] = "ATTENDRE"
    round_ = chain.run()
    assert round_["first_verdict"] == "INVESTIR" and round_["final_verdict"] == "ATTENDRE" and not round_["alerted"]
    assert chain.calls[-1] == "save:ATTENDRE"  # c'est la décision contredite qui est enregistrée
    # Avec SENTINEL_NOTIFY=tout, chaque examen prévient, et l'alerte dit que le verdict a été ramené.
    monkeypatch.setenv("SENTINEL_NOTIFY", "tout")
    chain.run(NOW + timedelta(days=10))
    title = next(chain.alerts.glob("*.md")).read_text(encoding="utf-8").splitlines()[0]
    text = next(chain.alerts.glob("*.md")).read_text(encoding="utf-8")
    assert title == "⏸️ AAA — ne rien faire pour l'instant (ATTENDRE, confiance 55/100)"
    assert "| **Verdict** | ATTENDRE — ramené de INVESTIR à ATTENDRE par la seconde contradiction |" in text and "Taille indicative" not in text


def test_pannes_et_plafonds(chain, monkeypatch):
    # Seconde contradiction en panne : l'analyse déjà payée est gardée et l'alerte part quand même.
    chain.state["second"] = "panne"
    round_ = chain.run()
    assert round_["final_verdict"] == "INVESTIR" and round_["second_model"] is None and "première analyse conservée" in round_["note"]
    assert chain.calls[-1] == "save:INVESTIR" and round_["alerted"]
    text = next(chain.alerts.glob("*.md")).read_text(encoding="utf-8")
    assert "| **Verdict** | INVESTIR — sans seconde contradiction |" in text and "a attaqué cette thèse" not in text
    # Seconde contradiction non finançable : même repli, sans appel.
    chain.calls.clear(); chain.state.update(second="INVESTIR", second_ok=False)
    round_ = chain.run(NOW + timedelta(days=10))
    assert "second:openai/gpt-6.3-astra" not in chain.calls and "non lancée" in round_["note"] and round_["final_verdict"] == "INVESTIR"
    # Budget automatique épuisé : le tri a lieu, rien d'autre.
    chain.calls.clear(); chain.state["level"] = None
    round_ = chain.run(NOW + timedelta(days=20))
    assert chain.calls == ["tri"] and "Analyse non lancée" in round_["note"]
    assert any("Sentinelle" in i["message"] for i in database.recent_incidents())
    # Tri qui répond AUCUN : rien de payant.
    chain.calls.clear(); chain.state.update(level="standard", choice="AUCUN")
    assert chain.run(NOW + timedelta(days=30))["picked"] is None and chain.calls == ["tri"]
    # Plafond mensuel atteint : même le tri n'est pas appelé.
    chain.calls.clear()
    with database.connect() as conn:
        conn.execute("UPDATE sentinel_rounds SET cost_usd = 9.0, created_at = ? WHERE id = 1", ("2027-02-02T22:00:00Z",))
    capped = chain.run(datetime(2027, 2, 10, 22, 0, tzinfo=timezone.utc))
    assert chain.calls == [] and "Plafond mensuel" in capped["reason"]
    # Une erreur imprévue ne remonte pas : elle s'inscrit dans la ronde et dans les incidents.
    def explode(settings):
        raise ValueError("imprévu")
    chain.state["choice"] = "AAA"
    broken = chain.run(datetime(2027, 3, 10, 22, 0, tzinfo=timezone.utc), plan_first=explode)
    assert "Ronde interrompue (ValueError)" in broken["note"]


def test_second_contradicteur_selon_les_soldes():
    wallet = lambda **o: budget.Wallets(**{**dict(anthropic_left=50.0, openrouter_left=5.0, anthropic_spent=50.0,  # noqa: E731
                                                 claude_via="anthropic", reserve_usd=1.8, days_left=10), **o})
    rich = budget.second_opinion(wallet())
    assert rich["ok"] and rich["model"] == budget.OTHER_FAMILY and rich["other_family"] and rich["cio"] == "claude-opus-5-6"
    # Solde OpenRouter trop bas pour Astra (règle des 3,5 fois le coût) : Claude Opus contredit à sa place.
    poor = budget.second_opinion(wallet(openrouter_left=0.9))
    assert poor["ok"] and poor["model"] == budget.SAME_FAMILY_RISK and not poor["other_family"] and poor["cost"] < rich["cost"]
    assert budget.second_opinion(wallet(openrouter_left=None))["model"] == budget.SAME_FAMILY_RISK
    # Automatique : la réserve gardée pour les demandes n'est pas entamée ; à la main, elle peut l'être.
    tight = wallet(anthropic_left=1.9)
    assert not budget.second_opinion(tight)["ok"] and "utilisables" in budget.second_opinion(tight)["reason"]
    assert budget.second_opinion(tight, manual=True)["ok"]
    assert not budget.second_opinion(wallet(claude_via="aucun", anthropic_left=None, openrouter_left=None))["ok"]
    assert not budget.second_opinion(wallet(monthly_cap_left=0.01))["ok"]


def test_chaine_reelle_avec_modeles_simules(pipeline, tmp_path, monkeypatch):  # noqa: F811
    """Les vraies fonctions d'analyse, de seconde contradiction et d'enregistrement, avec des réponses de modèles fixes."""
    calls, state = pipeline
    monkeypatch.setenv("WATCHLIST", "TEST")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(sentinelle.usage_log, "openrouter_account", lambda key, timeout=20: None)
    ask = lambda role, system, user, schema, settings: schema(choix="TEST", raison="Séance très inhabituelle sur un actif suivi.")  # noqa: E731
    round_ = sentinelle.run(get_settings(), listing(row("TEST", day_pct=-7.0)), None, NOW, ask=ask, alert_dir=tmp_path / "alertes",
                            notify=lambda text, settings: True, verify=lambda cards, now: (cards, []))
    # Une analyse complète, puis seulement l'avocat du diable et la décision une seconde fois.
    assert calls == ["news", "risk", "cio", "risk", "cio"]
    assert round_["first_verdict"] == "INVESTIR" and round_["final_verdict"] == "INVESTIR" and round_["alerted"]
    assert round_["second_model"] == budget.SAME_FAMILY_RISK  # pas de solde OpenRouter connu : Claude Opus contredit
    stored = database.get_prediction(round_["prediction_id"], get_settings().db_path)
    assert stored["verdict"] == "INVESTIR" and json.loads(stored["models"])["risk"] == budget.SAME_FAMILY_RISK
    request = json.loads(stored["decision_json"])["request"]
    assert request["level"] == "approfondie" and "ronde de la sentinelle" in request["reason"] and "seconde contradiction" in request["reason"]
    assert len(database.list_predictions(db_path=get_settings().db_path)) == 1  # une seule analyse enregistrée pour la séance
    text = next((tmp_path / "alertes").glob("*.md")).read_text(encoding="utf-8")
    assert text.startswith("🟢 TEST — achat à étudier (INVESTIR") and "% du capital" in text
    # Les arguments de l'analyse sont dans le courriel, en texte brut : ni adresse ni mention de compte à suivre.
    assert "### Les arguments" in text and "**Pour**" in text and "**Contre**" in text and "### Ce qui ferait changer d'avis" in text
    body = text.split("### Les arguments", 1)[1].split("### Comment la décision", 1)[0]
    assert "http" not in body and "@" not in body
    # L'aperçu du courriel se reconstruit à partir de cette ronde réelle, à l'identique.
    title, body = sentinelle.sample_alert()
    assert title == text.splitlines()[0]  # même titre que la vraie alerte
    for part in ("### Pourquoi cet actif est ressorti", "- séance inhabituelle : -7,0 %", "- Choix du tri : Séance très inhabituelle sur un actif suivi.",
                 "### Les arguments", "3. **claude-opus-5-6** a rédigé l'analyse : INVESTIR", f"4. **{budget.SAME_FAMILY_RISK}** a attaqué cette thèse"):
        assert part in body and part in text, part
    assert sentinelle.sample_alert(tmp_path / "vide.db") is None
    # La seconde contradiction ne modifie pas la première analyse.
    first = orchestrator.run_analysis("TEST", get_settings(), save=False)
    state["decision"] = fake_decision(verdict="ATTENDRE", niveau_invalidation="aucun", facteur_taille="nulle")
    second = orchestrator.second_opinion(first, get_settings(), {"level": "approfondie", "reason": "essai"})
    assert first.reco.verdict == "INVESTIR" and second.reco.verdict == "ATTENDRE" and second.prediction_id is None


def test_relecture_des_cours_avant_toute_depense(chain):
    """Un écart du catalogue n'est gardé que si les cours relus à la source le confirment."""
    cards = sentinelle.candidates(listing(row("OK", day_pct=-6.0), row("FAUX", day_pct=-6.0), row("LOIN", day_pct=-6.0),
                                          row("VIEUX", day_pct=-6.0), row("PANNE", day_pct=-6.0), row("MOIS", month_pct=-20.0)), [], None, NOW)
    fresh = {"OK": {"price": 100.4, "date": "2026-12-28", "day_pct": -5.6, "month_pct": 1.0},  # écart retrouvé
             "FAUX": {"price": 100.0, "date": "2026-12-28", "day_pct": -0.4, "month_pct": 1.0},  # la séance relue est ordinaire
             "LOIN": {"price": 131.0, "date": "2026-12-28", "day_pct": -6.0, "month_pct": 1.0},  # cours en désaccord
             "VIEUX": {"price": 100.0, "date": "2026-12-10", "day_pct": -6.0, "month_pct": 1.0},  # cours relu trop ancien
             "MOIS": {"price": 100.0, "date": "2026-12-28", "day_pct": 0.1, "month_pct": -19.0}}

    def fetch(ticker):
        if ticker == "PANNE":
            raise ConnectionError("source indisponible")
        return fresh[ticker]

    kept, rejected = sentinelle.confirm(cards, NOW, fetch)
    assert [c["ticker"] for c in kept] == ["OK", "MOIS"] or {c["ticker"] for c in kept} == {"OK", "MOIS"}
    ok = next(c for c in kept if c["ticker"] == "OK")
    assert ok["verified"] and ok["day_pct"] == -5.6 and ok["price"] == 100.4 and "-5,6 %" in ok["flags"][0]  # les chiffres relus remplacent ceux du catalogue
    why = {r["ticker"]: r["why"] for r in rejected}
    assert "non retrouvé" in why["FAUX"] and "désaccord" in why["LOIN"] and "trop ancien" in why["VIEUX"] and "impossibles à relire" in why["PANNE"]
    # Une ligne du catalogue restée sur un vieux cours n'est même pas relevée.
    assert sentinelle.candidates(listing(row("STALE", day_pct=-9.0, date="2026-12-01")), [], None, NOW) == []
    # Dans la ronde : rien n'est confirmé, donc aucun modèle n'est appelé, et la raison est notée.
    round_ = chain.run(verify=lambda cards, now: ([], [{"ticker": c["ticker"], "why": "écart non retrouvé dans les cours relus"} for c in cards]))
    assert chain.calls == [] and round_["picked"] is None and "Écartés après relecture" in round_["note"] and len(round_["candidates"]) == 2


def test_ronde_seulement_pour_un_actif_nouveau_et_plafond_du_jour(chain):
    rows = listing(row("AAA", day_pct=-6.0), row("CCC", month_pct=20.0))
    assert sentinelle.pending(rows, ["AAA"], None, NOW) == ["AAA", "CCC"]  # jamais présentés : une ronde est justifiée
    chain.state["first"] = "ATTENDRE"
    chain.run()
    assert sentinelle.pending(rows, ["AAA"], None, NOW + timedelta(hours=1)) == []  # déjà présentés : pas de nouvelle ronde
    assert sentinelle.pending(listing(*rows["assets"], row("EEE", day_pct=7.0)), [], None, NOW + timedelta(hours=1)) == ["EEE"]
    later = listing(row("AAA", day_pct=-6.0, date="2026-12-30"), row("CCC", month_pct=20.0, date="2026-12-30"))
    assert sentinelle.pending(later, [], None, NOW + timedelta(hours=30)) == ["CCC"]  # CCC revient après le délai ; AAA, analysé, attend plus longtemps
    # Deux analyses dans la journée : la troisième situation est triée mais pas analysée.
    chain.calls.clear(); chain.state["choice"] = "CCC"
    chain.run(NOW + timedelta(minutes=30))
    assert sentinelle.analyses_today(NOW) == 2
    chain.calls.clear(); chain.state["choice"] = "EEE"
    third = sentinelle.run(get_settings(), listing(row("EEE", day_pct=7.0)), None, NOW + timedelta(minutes=50), ask=lambda r, s, u, schema, st: schema(choix="EEE", raison="Séance inhabituelle."),
                           analyse=lambda *a: pytest.fail("aucune analyse ne doit partir"), verify=lambda cards, now: (cards, []))
    assert third["picked"] is None and "déjà eu lieu aujourd'hui" in third["note"]


def test_une_panne_ne_supprime_pas_l_examen(chain):
    """Tri en panne ou cours illisibles : les actifs ne sont pas notés comme présentés, la ronde suivante les reprend."""
    def broken(*args):
        raise TimeoutError("modèle muet")
    first = chain.run(ask=broken)
    assert first["candidates"] == [] and "Non présentés au tri : AAA, CCC" in first["note"] and first["picked"] is None
    rows = listing(row("AAA", day_pct=-6.0), row("CCC", month_pct=20.0))
    assert sentinelle.pending(rows, [], None, NOW + timedelta(minutes=20)) == ["AAA", "CCC"]
    assert any("tri n'a pas pu" in i["message"] for i in database.recent_incidents())
    unreadable = lambda cards, now: ([], [{"ticker": c["ticker"], "why": sentinelle.UNREADABLE + " (ConnectionError)"} for c in cards])  # noqa: E731
    second = chain.run(NOW + timedelta(minutes=20), verify=unreadable)
    assert second["candidates"] == [] and "impossibles à relire" in second["note"]
    assert sentinelle.pending(rows, [], None, NOW + timedelta(minutes=40)) == ["AAA", "CCC"]


def test_contrats_a_terme_continus_ecartes_des_ecarts_de_cours():
    """Un contrat à terme continu saute le jour du changement d'échéance : son écart de cours n'est pas un fait fiable."""
    watch = {"signals": [{"at": "2026-12-28T20:00:00Z", "ticker": "CL=F", "niveau": "important", "resume": "Décision de l'OPEP.",
                          "titres": [{"source": "A"}, {"source": "B"}]}]}
    cards = sentinelle.candidates(listing(row("NG=F", day_pct=-15.8, month_pct=-30.0), row("CL=F", day_pct=-9.0), row("XOM", day_pct=-9.0)), [], watch, NOW)
    by = {c["ticker"]: c for c in cards}
    assert set(by) == {"CL=F", "XOM"}  # le gaz naturel n'est pas relevé pour son seul saut de cours
    assert len(by["CL=F"]["flags"]) == 1 and by["CL=F"]["flags"][0].startswith("actualité importante")  # seulement pour l'actualité
    kept, _ = sentinelle.confirm([by["CL=F"]], NOW, lambda ticker: {"price": 100.0, "date": "2026-12-28", "day_pct": -9.0, "month_pct": 1.0})
    assert kept[0]["flags"] == by["CL=F"]["flags"]


def test_seuils_rares_pour_le_catalogue_sensibles_pour_les_actifs_suivis():
    """Sortir de sa fourchette arrive une fois sur cinq : pour le catalogue entier, seul un écart vraiment rare est relevé."""
    rows = listing(row("A", day_pct=2.6), row("B", day_pct=4.0), row("C", month_pct=12.0), row("D", month_pct=19.0), row("E", month_pct=-12.0), row("F", month_pct=-17.0))
    assert [c["ticker"] for c in sentinelle.candidates(rows, [], None, NOW)] == ["B", "D", "F"] or {c["ticker"] for c in sentinelle.candidates(rows, [], None, NOW)} == {"B", "D", "F"}
    # Les mêmes écarts modérés suffisent pour un actif que l'utilisateur suit.
    assert {c["ticker"] for c in sentinelle.candidates(rows, ["A", "C", "E"], None, NOW)} == {"A", "B", "C", "D", "E", "F"}


def test_alerte_quand_le_plafond_arrete_les_rondes(chain, monkeypatch):
    """Le mois où le plafond est atteint : un courriel le dit, une seule fois ; le mois suivant, les rondes reprennent."""
    monkeypatch.setenv("SENTINEL_MONTHLY_BUDGET_USD", "0.30")
    monkeypatch.setenv("GITHUB_REPOSITORY", "Moi/Tableau")
    monkeypatch.setattr(sentinelle, "_cost_since", lambda started, db=None: 0.16)  # chaque ronde de l'essai coûte 0,16 $
    chain.state["first"] = "ATTENDRE"
    first = chain.run()
    assert sentinelle.CAP_MARK not in first["note"] and not list(chain.alerts.glob("*PLAFOND*")) and not sentinelle.public_view(now=NOW)["capped"]
    # La deuxième ronde fait franchir le plafond : l'alerte part tout de suite, avec le bilan du mois.
    second = chain.run(NOW + timedelta(hours=1))
    files = list(chain.alerts.glob("*PLAFOND*"))
    assert sentinelle.CAP_MARK in second["note"] and len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert text.splitlines()[0] == "⛔ Sentinelle — plafond du mois atteint (0,30 $) : rondes arrêtées jusqu'au 1er janvier"
    assert "| **Dépensé ce mois-ci** | 0,32 $ |" in text and "| **Rondes du mois** | 2 |" in text and "SENTINEL_MONTHLY_BUDGET_USD" in text
    assert "https://moi.github.io/Tableau/#analyses" in text and "**Continue** : la page" in text
    assert chain.sent and "plafond du mois atteint" in chain.sent[-1]
    view = sentinelle.public_view(now=NOW + timedelta(hours=2))
    assert view["capped"] and view["resumes"] == "1er janvier"
    # Rondes suivantes du même mois : aucun modèle appelé, et pas de second courriel.
    chain.calls.clear()
    monkeypatch.setattr(sentinelle, "_cost_since", lambda started, db=None: 0.0)
    third = chain.run(NOW + timedelta(days=2))
    assert chain.calls == [] and "Plafond mensuel" in third["reason"] and len(list(chain.alerts.glob("*PLAFOND*"))) == 1
    # Le mois suivant : le compteur repart de zéro et les rondes reprennent.
    january = chain.run(datetime(2027, 1, 4, 22, 0, tzinfo=timezone.utc))
    assert chain.calls[0] == "tri" and not sentinelle.public_view(now=datetime(2027, 1, 4, 23, 0, tzinfo=timezone.utc))["capped"]
    # Sans plafond (0), jamais d'alerte de plafond.
    monkeypatch.setenv("SENTINEL_MONTHLY_BUDGET_USD", "0")
    assert not sentinelle.cap_reached(NOW, get_settings())


def test_phrases_des_modeles_jamais_coupees_au_milieu_d_un_mot():
    long = "Première phrase assez longue pour compter. " + "Deuxième phrase qui déborde largement de la limite fixée " * 6
    assert sentinelle._lines([long], 1, 80) == ["Première phrase assez longue pour compter."]
    cut = sentinelle._lines(["mot " * 80], 1, 101)[0]
    assert cut.endswith("…") and len(cut) <= 101 and not cut.endswith(" …")
    assert sentinelle._lines(["Court. Voir https://exemple.fr et @compte.", None, 3], 3) == ["Court. Voir et ."]
