"""Santé des automatisations : relances de la boucle, signalements de panne, rétablissements."""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timedelta, timezone

import sante

NOW = datetime(2026, 12, 28, 11, 0, tzinfo=timezone.utc)   # un lundi, en pleine journée
NIGHT = datetime(2026, 12, 28, 23, 30, tzinfo=timezone.utc)
SUNDAY = datetime(2026, 12, 27, 11, 0, tzinfo=timezone.utc)


def run(minutes_ago: float, conclusion: str | None = "success", status: str = "completed", number: int = 1, now: datetime = NOW, lasted: float = 2) -> dict:
    created = now - timedelta(minutes=minutes_ago)
    updated = created + timedelta(minutes=lasted)
    return {"number": number, "event": "workflow_dispatch", "status": status, "conclusion": conclusion,
            "createdAt": created.strftime("%Y-%m-%dT%H:%M:%SZ"), "updatedAt": min(updated, now).strftime("%Y-%m-%dT%H:%M:%SZ")}


def healthy(now: datetime = NOW) -> dict:
    return {sante.LOOP: [run(5, None, "in_progress", now=now), run(20, now=now), run(35, now=now)],
            sante.PAGE: [run(4, now=now), run(19, now=now)], sante.TESTS: [run(60, now=now)],
            sante.ARCHIVE: [run(500, now=now)], sante.NIGHTLY: [run(520, now=now)]}


def test_tout_va_bien_rien_a_faire():
    assert sante.decide(healthy(), [], NOW) == {"relancer": [], "ouvrir": [], "fermer": []}
    assert sante.active_hours(NOW) and not sante.active_hours(NIGHT) and not sante.active_hours(SUNDAY)
    assert not sante.active_hours(NOW.replace(hour=5, minute=59)) and sante.active_hours(NOW.replace(hour=21, minute=59))


def test_boucle_arretee_relancee_puis_signalee():
    runs = healthy()
    runs[sante.LOOP] = [run(30), run(45)]                      # plus aucun tour en cours, le dernier date de 30 minutes
    decision = sante.decide(runs, [], NOW)
    assert decision["relancer"] == [sante.LOOP] and decision["ouvrir"] == []   # relancée, pas encore une panne
    runs[sante.LOOP] = [run(70), run(85)]                      # les relances n'ont pas pris
    runs[sante.PAGE] = [run(69)]
    decision = sante.decide(runs, [], NOW)
    assert decision["relancer"] == [sante.LOOP] and [p["cle"] for p in decision["ouvrir"]] == ["boucle"]
    assert "70 minutes" in decision["ouvrir"][0]["faits"]
    # Déjà signalée : pas de second courriel tant qu'elle dure.
    opened = [{"number": 12, "title": "⚠️ Panne (boucle) — La boucle du quart d'heure est arrêtée"}]
    assert sante.decide(runs, opened, NOW)["ouvrir"] == []
    # Repartie : le signalement est fermé.
    assert sante.decide(healthy(), opened, NOW)["fermer"] == [{"number": 12, "cle": "boucle"}]
    # La nuit et le week-end, la boucle est arrêtée exprès : ni relance, ni panne, ni rétablissement.
    for moment in (NIGHT, SUNDAY):
        quiet = {**healthy(moment), sante.LOOP: [run(200, now=moment)]}
        assert sante.decide(quiet, opened, moment) == {"relancer": [], "ouvrir": [], "fermer": []}
    # Une boucle en attente de démarrage compte comme vivante.
    runs[sante.LOOP] = [run(70, None, "queued")]
    assert sante.decide(runs, [], NOW)["relancer"] == []


def test_page_en_echec_ou_figee():
    runs = healthy()
    runs[sante.PAGE] = [run(4, "failure", number=90), run(19, "success")]
    assert sante.decide(runs, [], NOW)["ouvrir"] == []                       # un seul échec : pas encore une panne
    runs[sante.PAGE] = [run(4, "failure", number=91), run(19, "failure", number=90), run(34)]
    opened = sante.decide(runs, [], NOW)["ouvrir"]
    assert [p["cle"] for p in opened] == ["page"] and "n° 91" in opened[0]["faits"] and "échoue" in opened[0]["titre"]
    # Une publication annulée ou sautée ne compte pas comme un échec.
    runs[sante.PAGE] = [run(4, "cancelled"), run(6, "skipped"), run(19, "failure"), run(34, "success")]
    assert sante.decide(runs, [], NOW)["ouvrir"] == []
    # La boucle tourne mais rien n'est publié depuis longtemps : page figée.
    runs[sante.PAGE] = [run(3, None, "in_progress"), run(80)]
    opened = sante.decide(runs, [], NOW)["ouvrir"]
    assert [p["cle"] for p in opened] == ["page"] and "plus mise à jour" in opened[0]["titre"]
    # Au démarrage du matin (un seul tour de boucle récent), une vieille publication n'est pas une panne.
    runs[sante.LOOP] = [run(5, None, "in_progress"), run(600)]
    assert sante.decide(runs, [], NOW)["ouvrir"] == []


def test_tests_archive_et_travail_du_soir():
    runs = healthy()
    runs[sante.TESTS] = [run(10, "failure", number=53), run(60)]
    runs[sante.ARCHIVE] = [run(500, "failure", number=4)]
    runs[sante.NIGHTLY] = [run(520, "timed_out", number=11)]
    opened = {p["cle"]: p for p in sante.decide(runs, [], NOW)["ouvrir"]}
    assert set(opened) == {"tests", "archive", "soir"}
    assert "n° 53" in opened["tests"]["faits"] and "DONNEES_TOKEN" in opened["archive"]["geste"]
    # La nuit aussi : ces pannes ne dépendent pas des heures de la boucle.
    night = {**healthy(NIGHT), sante.ARCHIVE: [run(30, "failure", now=NIGHT)]}
    assert [p["cle"] for p in sante.decide(night, [], NIGHT)["ouvrir"]] == ["archive"]
    # Des tests en cours après un échec : la panne reste signalée jusqu'à un succès.
    issues = [{"number": 7, "title": "⚠️ Panne (tests) — Les tests automatiques échouent"}]
    runs[sante.TESTS] = [run(1, None, "in_progress"), run(10, "failure")]
    assert sante.decide(runs, issues, NOW)["fermer"] == [] and "tests" not in [p["cle"] for p in sante.decide(runs, issues, NOW)["ouvrir"]]
    runs[sante.TESTS] = [run(1, "success"), run(10, "failure")]
    assert {"number": 7, "cle": "tests"} in sante.decide(runs, issues, NOW)["fermer"]


def test_etat_illisible_ni_panne_ni_retablissement():
    issues = [{"number": 7, "title": "⚠️ Panne (tests) — x"}, {"number": 8, "title": "⚠️ Panne (page) — x"}, {"number": 9, "title": "Autre ticket"},
              {"number": 10, "title": "⚠️ Panne (inconnue) — x"}]
    runs = {**healthy(), sante.TESTS: None, sante.LOOP: None}
    decision = sante.decide(runs, issues, NOW)
    assert decision == {"relancer": [], "ouvrir": [], "fermer": []}          # ni la boucle ni les tests ne sont jugés ; la page dépend de la boucle
    # Sans la liste des signalements ouverts : la boucle est encore relancée, mais aucun courriel ne part.
    stopped = {**healthy(), sante.LOOP: [run(70)], sante.TESTS: [run(5, "failure")]}
    assert sante.decide(stopped, None, NOW) == {"relancer": [sante.LOOP], "ouvrir": [], "fermer": []}
    assert sante.decide({name: None for name in sante.WATCHED}, [], NOW) == {"relancer": [], "ouvrir": [], "fermer": []}


def test_texte_du_signalement_et_fichiers_ecrits(tmp_path, monkeypatch, capsys):
    problem = {"cle": "archive", **sante.problems({sante.ARCHIVE: [run(5, "failure", number=4)]}, NOW)["archive"]}
    title, body = sante.issue_text(problem, "Moi/Tableau", "https://moi.github.io/Tableau/")
    assert title == "⚠️ Panne (archive) — L'archive des données échoue" and sante.TITLE_KEY.search(title).group(1) == "archive"
    for part in ("| **Ce qui se passe** |", "| **Ce que ça change** |", "| **Ce qu'il faut faire** |", "https://moi.github.io/Tableau/#fiabilite",
                 "https://github.com/Moi/Tableau/actions/workflows/archive.yml", "Un seul message par panne"):
        assert part in body, part
    assert "Rétabli" in sante.recovery_text("archive", NOW) and "28/12 à 11 h 00 UTC" in sante.recovery_text("archive", NOW)
    # En ligne de commande : les fichiers que l'automatisation applique ensuite.
    now = datetime.now(timezone.utc)
    files = {sante.LOOP: [run(3, None, "in_progress", now=now)], sante.PAGE: [run(2, now=now)], sante.TESTS: [run(5, "failure", number=53, now=now)],
             sante.NIGHTLY: [run(500, now=now)]}
    for name, listed in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(listed), encoding="utf-8")
    (tmp_path / f"{sante.ARCHIVE}.json").write_text("pas du json", encoding="utf-8")
    (tmp_path / "pannes.json").write_text(json.dumps([{"number": 3, "title": "⚠️ Panne (soir) — Le travail du soir a échoué"}]), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["sante.py", "--dir", str(tmp_path), "--repo", "Moi/Tableau", "--site", "https://moi.github.io/Tableau/"])
    sante.main()
    assert (tmp_path / "ouvrir" / "tests.md").read_text(encoding="utf-8").startswith("⚠️ Panne (tests) — Les tests automatiques échouent\n\n## ")
    assert [p.name for p in (tmp_path / "ouvrir").iterdir()] == ["tests.md"]
    closing = (tmp_path / "fermer.txt").read_text(encoding="utf-8")
    assert closing.startswith("3|✅ **Rétabli**") and closing.count("\n") == 1
    assert "état illisible pour archive.yml" in capsys.readouterr().out


def test_reveil_patiente_jusqu_a_six_heures(monkeypatch, capsys):
    """Le réveil arrivé avant 6 h UTC un jour de semaine attend 6 h ; après, il démarre ; hors des heures, rien."""
    tuesday = datetime(2026, 12, 29, tzinfo=timezone.utc)
    early = sante.wake(tuesday.replace(hour=3, minute=2, second=25))          # cas réel du 29 décembre : réveil à 3 h 02
    assert early["action"] == "attendre" and early["secondes"] == 2 * 3600 + 57 * 60 + 40
    assert sante.wake(tuesday.replace(hour=5, minute=59, second=50)) == {"action": "attendre", "secondes": 15, "raison": "avant 6 h UTC : attente de 0 min, puis démarrage"}
    assert sante.wake(tuesday.replace(hour=1, minute=0, second=5))["action"] == "attendre"          # cinq heures au plus
    assert sante.wake(tuesday.replace(hour=0, minute=30))["action"] == "rien"                        # trop tôt : un passage plus tardif s'en chargera
    for hour in (6, 7, 13, 21):
        assert sante.wake(tuesday.replace(hour=hour, minute=30)) == {"action": "demarrer", "secondes": 0, "raison": "heures d'activité (semaine, 6 h à 22 h UTC)"}
    assert sante.wake(tuesday.replace(hour=22, minute=1))["action"] == "rien"
    for day in (26, 27):                                                                              # samedi et dimanche
        assert sante.wake(datetime(2026, 12, day, 4, 0, tzinfo=timezone.utc))["action"] == "rien"
        assert sante.wake(datetime(2026, 12, day, 10, 0, tzinfo=timezone.utc))["action"] == "rien"
    assert sante.wake(datetime(2026, 12, 28, 2, 0, tzinfo=timezone.utc))["action"] == "attendre"     # lundi à 2 h : la semaine commence à 6 h
    # L'attente ne dépasse jamais la durée permise à l'exécution (330 minutes dans reveil.yml).
    assert all(sante.wake(tuesday.replace(hour=h, minute=m))["secondes"] <= 300 * 60 for h in range(6) for m in range(0, 60, 7))
    # Ligne de commande utilisée par reveil.yml : « action secondes », puis la raison.
    import sys
    monkeypatch.setattr(sys, "argv", ["sante.py", "--reveil"])
    sante.main()
    first, reason = capsys.readouterr().out.strip().split("\n")
    assert first.split()[0] in ("demarrer", "attendre", "rien") and first.split()[1].isdigit() and reason


def test_reveil_branche_dans_l_automatisation():
    text = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / "reveil.yml").read_text(encoding="utf-8")
    assert "python3 sante.py --reveil" in text and "sante.py" in text.split("sparse-checkout:")[1][:60]
    assert "timeout-minutes: 330" in text and "group: reveil" in text and 'cron: "11,41 1-8 * * 1-5"' in text
    assert "vars.CADENCE != 'arret'" in text and "gh workflow run cadence.yml" in text

