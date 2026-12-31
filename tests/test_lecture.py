"""Lecture d'articles en entier : plafond mensuel strict, replis, et transmission à l'analyste des actualités."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import database
import lecture
from agents import news_agent
from agents.news_agent import NewsItem
from config import get_settings

NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
KEY = "fc-" + "a" * 32
ARTICLE = "# Résultats annuels\n\n" + ("La société publie un chiffre d'affaires en hausse et relève ses objectifs pour l'année prochaine. " * 12)


def item(title: str, source: str, category: str = "actif", link: str | None = None, published: str = "2026-12-28 08:00") -> NewsItem:
    return NewsItem(title=title, source=source, published=published, category=category, link=link or f"https://{source.lower().replace(' ', '')}.fr/article")


class Service:
    """Faux service de lecture : note les demandes et répond ce qu'on lui a préparé."""

    def __init__(self, replies=None):
        self.calls, self.replies = [], list(replies or [])

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.calls.append(SimpleNamespace(url=url, headers=headers, json=json))
        reply = self.replies.pop(0) if self.replies else {"markdown": ARTICLE}
        if isinstance(reply, Exception):
            raise reply
        status = reply.get("status", 200) if isinstance(reply, dict) else 200
        return SimpleNamespace(status_code=status, json=lambda: {"success": True, "data": reply})


def test_sans_cle_rien_ne_part(monkeypatch):
    service = Service()
    assert lecture.key() == "" and not lecture.available(get_settings(), NOW)
    assert lecture.read("https://exemple.fr/a", "AAA", post=service, now=NOW) is None
    assert lecture.read_articles([item("Titre", "Journal A")], "AAA", post=service, now=NOW) == [] and service.calls == []
    assert lecture.used(NOW) == 0 and lecture.status(now=NOW)["configured"] is False


def test_lecture_et_demande_envoyee(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API", f"clé : {KEY}")   # la clé est reconnue à son préfixe, même entourée de texte
    service = Service([{"markdown": "[Menu](https://x.fr)\n\n![image](https://x.fr/i.png)\n\n" + ARTICLE + "\n\n[Lire aussi](https://x.fr/autre)"}])
    text = lecture.read("https://journal.fr/article", "AAA", post=service, now=NOW)
    call = service.calls[0]
    assert call.url == "https://api.firecrawl.dev/v2/scrape" and call.headers["Authorization"] == f"Bearer {KEY}"
    assert call.json == {"url": "https://journal.fr/article", "formats": ["markdown"], "onlyMainContent": True}   # lecture de page seulement
    assert text.startswith("# Résultats annuels") and "https://" not in text and "Menu" not in text and len(text) <= lecture.MAX_CHARS
    assert lecture.used(NOW) == 1
    status = lecture.status(now=NOW)
    assert status["configured"] and status["month_credits"] == 1 and status["month_read"] == 1 and status["recent"][0]["host"] == "journal.fr"
    assert KEY not in str(status)
    assert lecture.read("ftp://journal.fr/x", "AAA", post=service, now=NOW) is None and len(service.calls) == 1   # adresse refusée sans appel


def test_plafond_jamais_depasse(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API", KEY)
    assert lecture.cap() == 600
    monkeypatch.setenv("FIRECRAWL_MONTHLY_CREDITS", "5000")
    assert lecture.cap() == 1000                                   # jamais plus de 1 000, quel que soit le réglage
    monkeypatch.setenv("FIRECRAWL_MONTHLY_CREDITS", "n'importe quoi")
    assert lecture.cap() == 600
    monkeypatch.setenv("FIRECRAWL_MONTHLY_CREDITS", "3")
    service = Service([{"markdown": ARTICLE}, RuntimeError("panne"), {"markdown": "trop court"}])
    results = [lecture.read(f"https://site{i}.fr/a", "AAA", post=service, now=NOW) for i in range(5)]
    assert [bool(r) for r in results] == [True, False, False, False, False]
    assert len(service.calls) == 3 and lecture.used(NOW) == 3      # chaque tentative compte, réussie ou non ; au plafond, plus aucun appel
    assert not lecture.available(get_settings(), NOW)
    # Le mois suivant, le compteur repart de zéro.
    january = datetime(2027, 1, 2, 9, 0, tzinfo=timezone.utc)
    assert lecture.used(january) == 0 and lecture.available(get_settings(), january)
    # Compteur illisible : aucune lecture, par prudence.
    monkeypatch.setattr(database, "connect", lambda *a, **k: (_ for _ in ()).throw(OSError("base indisponible")))
    assert lecture.used(NOW) == lecture.HARD_CAP and lecture.read("https://x.fr/a", "AAA", post=service, now=NOW) is None and len(service.calls) == 3


def test_choix_des_articles_et_arret_demande_par_le_service(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API", KEY)
    items = [item("Ancien", "Journal A", published="2026-12-20 08:00"), item("Récent", "Journal A", published="2026-12-28 09:00"),
             item("Autre média", "Journal B", published="2026-12-27 09:00"), item("Marché général", "Journal C", category="marché"),
             item("Sans lien", "Journal D", link="pas une adresse"), item("Troisième", "Journal E", published="2026-12-26 09:00"),
             item("Quatrième", "Journal F", published="2026-12-25 09:00")]
    service = Service()
    read = lecture.read_articles(items, "AAA", post=service, now=NOW)
    # Trois au plus, les plus récents d'abord, un par média, seulement ce qui concerne l'actif.
    assert [a["title"] for a in read] == ["Récent", "Autre média", "Troisième"] and len(service.calls) == 3
    assert all(a["text"] and a["link"].startswith("https://") for a in read)
    # « Trop de requêtes » ou « crédits épuisés » : arrêt immédiat pour cette analyse, sans insister.
    for status in (429, 402):
        service = Service([{"status": status}])
        assert lecture.read_articles(items, "BBB", post=service, now=NOW) == [] and len(service.calls) == 1
    # Un média dont les lectures échouent toutes n'est plus tenté ce mois-ci. Les liens passent tous par Google
    # Actualités : l'échec est compté par média, pas par adresse, sinon toute la lecture serait écartée.
    google = "https://news.google.com/rss/articles/"
    for i in range(lecture.FAILURES_TO_SKIP_HOST):
        lecture.read_articles([item("Derrière un mur", "Mur", link=f"{google}mur{i}")], "CCC", post=Service([{"markdown": "mur de consentement"}]), now=NOW)
    service = Service()
    read = lecture.read_articles([item("Encore le mur", "Mur", link=google + "mur9"), item("Lisible", "Journal B", link=google + "b1")], "CCC", post=service, now=NOW)
    assert [a["title"] for a in read] == ["Lisible"] and [c.json["url"] for c in service.calls] == [google + "b1"]
    hosts = [r["host"] for r in lecture.status(now=NOW)["recent"]]
    assert hosts[0] == "Journal B" and hosts.count("Mur") == lecture.FAILURES_TO_SKIP_HOST   # rangé par média
    # Des échecs anciens rangés sous l'adresse de Google n'écartent rien.
    for i in range(lecture.FAILURES_TO_SKIP_HOST):
        lecture.read(f"{google}x{i}", "DDD", post=Service([{"markdown": "court"}]), now=NOW)
    service = Service()
    assert len(lecture.read_articles([item("Nouveau", "Journal G", link=google + "g1")], "DDD", post=service, now=NOW)) == 1


def test_articles_transmis_a_l_analyste(monkeypatch):
    """L'analyste des actualités reçoit le texte des articles lus ; sans lecture possible, il travaille sur les titres."""
    seen = {}

    def fake_llm(role, system, user, schema, settings=None):
        seen["system"], seen["user"] = system, user
        from tests.conftest import fake_news_analysis
        return fake_news_analysis()

    monkeypatch.setattr(news_agent, "call_structured", fake_llm)
    monkeypatch.setattr(news_agent, "describe_asset", lambda ticker: ("Actif de test", "actions"))
    monkeypatch.setattr(news_agent, "fetch_news", lambda *a, **k: ([item("Résultats annuels publiés", "Journal A")], []))
    report = news_agent.run("AAA", get_settings())
    assert report.articles_lus == [] and "<articles>" not in seen["user"] and "<titres>" in seen["user"]
    monkeypatch.setattr(lecture, "read_articles", lambda items, purpose, settings=None, **k: [
        {"title": "Résultats annuels publiés", "source": "Journal A", "link": "https://journala.fr/article", "text": "Le chiffre d'affaires progresse de 12 %."}])
    report = news_agent.run("AAA", get_settings())
    assert report.articles_lus == [{"title": "Résultats annuels publiés", "source": "Journal A", "link": "https://journala.fr/article"}]
    assert "<articles>\n[Journal A] Résultats annuels publiés\nLe chiffre d'affaires progresse de 12 %.\n</articles>" in seen["user"]
    assert "contenu externe" in seen["system"] and "`<articles>`" in seen["system"]
    # Le rapport enregistré se relit, y compris un ancien rapport sans ce champ.
    again = news_agent.NewsReport.model_validate_json(report.model_dump_json())
    assert again.articles_lus == report.articles_lus
    old = news_agent.NewsReport.model_validate({k: v for k, v in report.model_dump().items() if k != "articles_lus"})
    assert old.articles_lus == []
    # Une panne de la lecture n'empêche jamais l'analyse.
    monkeypatch.setattr(lecture, "read_articles", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("panne")))
    assert news_agent.run("AAA", get_settings()).articles_lus == []
