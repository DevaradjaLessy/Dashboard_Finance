"""Suivi des dépenses de modèles : journal des appels, paliers d'alerte, plafond, cadence d'analyse."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from pydantic import BaseModel

import main
import usage_log as ul
from agents import openrouter_client as orc
from config import get_settings
from tests.test_openrouter import FakeResponse, answer, clear_keys

NOW = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


class Avis(BaseModel):
    resume: str
    note: int


def add(db, provider, model, cost, when="2026-12-23T08:00:00+00:00", tokens=(1000, 500), estimated=0):
    with ul._connect(db) as conn:
        conn.execute("INSERT INTO llm_usage (created_at, provider, model, role, input_tokens, output_tokens, cost_usd, estimated) "
                     "VALUES (?, ?, ?, 'cio', ?, ?, ?, ?)", (when, provider, model, *tokens, cost, estimated))


def test_cout_estime_et_enregistrement(tmp_path):
    db = tmp_path / "u.db"
    assert ul.estimate_cost("claude-opus-5-6", 10_000, 2_000) == pytest.approx(0.04 + 0.04)
    assert ul.estimate_cost("modele-inconnu", 1, 1) is None
    ul.record("anthropic", "claude-opus-5-6", "cio", 10_000, 2_000, db_path=db)  # coût estimé
    ul.record("openrouter", "openai/gpt-6.3-astra", "risk", 5_000, 4_000, 0.2278, db_path=db)  # coût exact
    ul.record("anthropic", "modele-inconnu", "news", None, None, db_path=db)  # tarif inconnu : jetons gardés, coût vide
    summary = ul.summary(db)
    assert summary["providers"]["anthropic"]["total"] == pytest.approx(0.08) and summary["providers"]["anthropic"]["estimated"]
    assert summary["providers"]["openrouter"]["total"] == pytest.approx(0.2278) and not summary["providers"]["openrouter"]["estimated"]
    assert summary["providers"]["anthropic"]["calls"] == 2 and summary["providers"]["anthropic"]["tokens_in"] == 10_000
    assert summary["models"][0]["model"] == "openai/gpt-6.3-astra" and len(summary["recent"]) == 3
    ul.record("openrouter", "m", "news", 1, 1, 0.1, db_path=tmp_path / "dossier_absent" / "x.db")  # ne lève jamais d'erreur


def test_periodes(tmp_path):
    db = tmp_path / "u.db"
    add(db, "openrouter", "m", 1.0, "2026-12-23T08:00:00+00:00")
    add(db, "openrouter", "m", 2.0, "2026-12-20T08:00:00+00:00")
    add(db, "openrouter", "m", 4.0, "2026-12-01T08:00:00+00:00")
    add(db, "openrouter", "m", 8.0, "2026-10-01T08:00:00+00:00")
    p = ul.summary(db, NOW)["providers"]["openrouter"]
    assert (p["today"], p["days_7"], p["days_30"], p["total"]) == (1.0, 3.0, 7.0, 15.0)
    assert [d["date"] for d in ul.summary(db, NOW)["daily"]] == ["2026-12-01", "2026-12-20", "2026-12-23"]


def test_paliers_plafond_et_solde_bas(tmp_path, monkeypatch):
    db = tmp_path / "u.db"
    clear_keys(monkeypatch)
    for name in ("SPEND_ALERT_STEP_EUR", "MONTHLY_BUDGET_EUR"):
        monkeypatch.delenv(name, raising=False)
    add(db, "openrouter", "m", 6.0)
    add(db, "anthropic", "claude-opus-5-6", 3.0, estimated=1)
    add(db, "openrouter", "m", 50.0, "2026-11-30T23:00:00+00:00")  # mois précédent : ne compte pas
    status = ul.spend_status(db, get_settings(), rate=0.9, now=NOW)
    assert status["amount"] == pytest.approx(8.1) and status["currency"] == "EUR" and status["level"] == 0
    assert status["messages"] == [] and status["next_level"] == 10 and not status["over_budget"]
    assert ul.new_spend_alerts(status, db) == []

    add(db, "openrouter", "m", 16.0)  # 25 $ = 22,5 € : le palier de 20 € est franchi
    status = ul.spend_status(db, get_settings(), rate=0.9, now=NOW)
    assert status["level"] == 20 and "palier de 20 EUR franchi" in status["messages"][0]
    assert len(ul.new_spend_alerts(status, db)) == 1 and ul.new_spend_alerts(status, db) == []  # signalé une seule fois

    monkeypatch.setenv("MONTHLY_BUDGET_EUR", "20")
    status = ul.spend_status(db, get_settings(), rate=0.9, account={"balance": 0.8}, now=NOW)
    assert status["over_budget"] and any("Plafond mensuel" in m for m in status["messages"])
    assert any("Solde OpenRouter bas : 0,80 $" in m for m in status["messages"])
    # Sans taux de change : montants en dollars, seuils comparés tels quels.
    assert ul.spend_status(db, get_settings(), rate=None, now=NOW)["currency"] == "USD"


def test_chaque_appel_openrouter_est_enregistre(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "u.db"))
    body = answer(json.dumps({"resume": "ok", "note": 1}))
    body["usage"] = {"prompt_tokens": 3000, "completion_tokens": 1500, "cost": 0.0084}
    monkeypatch.setattr(orc.requests, "post", lambda *a, **k: FakeResponse(body))
    orc.structured("google/gemini-3.8-flash", "medium", "k", "s", "u", Avis, "agent news", role="news")
    row = ul.summary()["recent"][0]
    assert (row["provider"], row["role"], row["input_tokens"], row["output_tokens"], row["cost_usd"], row["estimated"]) == (
        "openrouter", "news", 3000, 1500, 0.0084, 0)


def test_solde_openrouter(monkeypatch):
    class Reply:
        def __init__(self, status, data):
            self.status_code, self._data = status, data

        def json(self):
            return {"data": self._data}

    def get(url, headers=None, timeout=None):
        assert headers["Authorization"] == "Bearer k"
        return Reply(200, {"total_credits": 27, "total_usage": 24.5}) if url.endswith("/credits") else Reply(
            200, {"usage": 0.84, "limit": 50, "limit_remaining": 49.16})

    monkeypatch.setattr(ul.requests, "get", get)
    account = ul.openrouter_account("k")
    assert account["balance"] == pytest.approx(2.5) and account["key_limit_remaining"] == 49.16
    assert ul.openrouter_account(None) is None
    monkeypatch.setattr(ul.requests, "get", lambda *a, **k: Reply(401, {}))
    assert ul.openrouter_account("k") == {"error": "clé OpenRouter refusée"}


def test_plafond_et_cadence_suspendent_les_analyses(tmp_path, monkeypatch, capsys):
    import database

    db = tmp_path / "p.db"
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setattr(ul, "eur_per_usd", lambda: 1.0)
    called = []
    monkeypatch.setattr(main, "run_analysis", lambda ticker, **kwargs: called.append(ticker) or (_ for _ in ()).throw(main.LLMError("stop")))
    args = main.argparse.Namespace(force=False, no_save=False, telegram=False)

    # Plafond atteint : aucun appel de modèle, sauf avec --force.
    monkeypatch.setenv("MONTHLY_BUDGET_EUR", "5")
    add(db, "openrouter", "m", 6.0, datetime.now(timezone.utc).isoformat())
    assert main.analyse_tickers(["AAA"], args) == ([], 0) and called == []
    assert "Plafond mensuel de 5 EUR atteint" in capsys.readouterr().out
    args.force = True
    main.analyse_tickers(["AAA"], args)
    assert called == ["AAA"]

    # Cadence : un actif analysé il y a moins de N jours est sauté.
    monkeypatch.setenv("MONTHLY_BUDGET_EUR", "0")
    monkeypatch.setenv("ANALYSIS_EVERY_DAYS", "7")
    monkeypatch.setattr(database, "last_entry_date", lambda ticker, db_path=None: datetime.now(timezone.utc).date().isoformat()
                        if ticker == "AAA" else None)
    args.force, called[:] = False, []
    main.analyse_tickers(["AAA", "BBB"], args)
    assert called == ["BBB"] and "dernière analyse il y a 0 jour(s)" in capsys.readouterr().out


def test_secret_unique_contenant_les_deux_cles(monkeypatch, capsys):
    import config

    clear_keys(monkeypatch)
    for name in ("API", "API_KEYS", "GITHUB_ACTIONS"):
        monkeypatch.delenv(name, raising=False)
    or_key, ant_key = "sk-or-v1-" + "a1" * 20, "sk-ant-api03-" + "B2_" * 12
    monkeypatch.setenv("API", f"clée open routeur : {or_key}\nclé anthropic = {ant_key} (ne pas partager)")
    assert config.load_combined_keys() == ["OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"]
    settings = get_settings()
    assert settings.openrouter_key_for("risk") == or_key and settings.anthropic_key_available("cio")
    assert settings.provider_for("cio") == "openrouter" and settings.provider_for("risk") == "openrouter"
    assert capsys.readouterr().out == ""  # hors de GitHub, rien n'est écrit

    # Une clé déjà fournie sous son propre nom n'est pas remplacée ; dans GitHub, la clé extraite est masquée.
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-nommee")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert config.load_combined_keys() == ["ANTHROPIC_API_KEY"]
    assert get_settings().openrouter_key_for("cio") == "sk-or-nommee"
    assert capsys.readouterr().out.strip() == f"::add-mask::{ant_key}"
    monkeypatch.setenv("API", "texte sans clé")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert config.load_combined_keys() == []
