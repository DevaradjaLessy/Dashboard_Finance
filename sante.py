"""Santé des automatisations : que relancer, quelle panne signaler, quelle panne déclarer rétablie.

La boucle de garde (garde.yml) relève l'état des automatisations auprès de GitHub, puis appelle ce script
pour décider. Les décisions sont ici, et non dans le fichier de l'automatisation, pour pouvoir être testées.

Trois sortes de décision :
- relancer la boucle du quart d'heure si elle s'est arrêtée pendant ses heures d'activité ;
- ouvrir un signalement de panne (un ticket du dépôt qui mentionne son propriétaire : GitHub le lui envoie
  par courriel), une seule fois par panne tant qu'elle dure ;
- fermer le signalement quand la panne a disparu, avec un mot de rétablissement.

Prudence : une automatisation dont l'état n'a pas pu être relevé n'est ni déclarée en panne ni déclarée
rétablie. Une exécution annulée ou sautée n'est pas un échec.

N'utilise que la bibliothèque standard de Python : l'automatisation qui l'exécute n'a rien à installer.
Aucun réseau, aucun modèle.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

LOOP, PAGE, TESTS, ARCHIVE, NIGHTLY = "cadence.yml", "site.yml", "ci.yml", "archive.yml", "daily_analysis.yml"
WATCHED = (LOOP, PAGE, TESTS, ARCHIVE, NIGHTLY)
KEYS = {"boucle": LOOP, "page": PAGE, "tests": TESTS, "archive": ARCHIVE, "soir": NIGHTLY}
ALIVE_MINUTES = 25      # une boucle sans exécution depuis ce délai est tenue pour arrêtée, et relancée
STOPPED_MINUTES = 50    # au-delà, les relances n'ont pas pris : c'est une panne
STALE_MINUTES = 50      # page sans publication réussie alors que la boucle tourne
TITLE_KEY = re.compile(r"Panne \((\w+)\)")
WAKE_MAX_WAIT_MINUTES = 300   # un réveil arrivé avant 6 h UTC patiente jusqu'à 6 h, s'il reste cinq heures au plus


def active_hours(now: datetime) -> bool:
    """Heures de la boucle : en semaine, de 6 h à 22 h UTC."""
    return now.weekday() < 5 and 6 <= now.hour < 22


def wake(now: datetime) -> dict:
    """Décision du réveil de la boucle (reveil.yml), à l'instant où il s'exécute.

    L'horloge de GitHub retarde de plusieurs heures les exécutions planifiées : le matin, aucune n'arrive à
    l'heure. Mais il en arrive presque toujours une dans la nuit. Un réveil arrivé avant 6 h UTC un jour de
    semaine patiente donc jusqu'à 6 h et démarre la boucle à l'heure, au lieu de ne rien faire.

    Returns:
        {"action": "demarrer" | "attendre" | "rien", "secondes": attente avant de démarrer, "raison": texte}
    """
    if now.weekday() >= 5:
        return {"action": "rien", "secondes": 0, "raison": "week-end : la boucle ne tourne pas"}
    if now.hour >= 22:
        return {"action": "rien", "secondes": 0, "raison": "après 22 h UTC : la journée de la boucle est finie"}
    if now.hour >= 6:
        return {"action": "demarrer", "secondes": 0, "raison": "heures d'activité (semaine, 6 h à 22 h UTC)"}
    wait = int((now.replace(hour=6, minute=0, second=5, microsecond=0) - now).total_seconds())
    if wait > WAKE_MAX_WAIT_MINUTES * 60:
        return {"action": "rien", "secondes": 0, "raison": "plus de cinq heures avant 6 h UTC : un passage plus tardif s'en chargera"}
    return {"action": "attendre", "secondes": wait, "raison": f"avant 6 h UTC : attente de {wait // 60} min, puis démarrage"}


def _when(text) -> datetime | None:
    try:
        return datetime.strptime(str(text), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _age(run: dict, now: datetime, field: str = "createdAt") -> float:
    """Ancienneté d'une exécution, en minutes (infinie si sa date est illisible)."""
    moment = _when(run.get(field)) or _when(run.get("createdAt"))
    return (now - moment).total_seconds() / 60 if moment else float("inf")


def _finished(runs: list[dict]) -> list[dict]:
    """Exécutions terminées par un succès ou un échec (une exécution annulée ou sautée ne dit rien)."""
    return [r for r in runs if r.get("status") == "completed" and r.get("conclusion") in ("success", "failure", "timed_out", "startup_failure")]


def _failed(run: dict) -> bool:
    return run.get("conclusion") != "success"


def _clock(run: dict) -> str:
    moment = _when(run.get("updatedAt")) or _when(run.get("createdAt"))
    return moment.strftime("%d/%m à %H h %M UTC") if moment else "date inconnue"


def problems(runs: dict[str, list | None], now: datetime) -> dict[str, dict]:
    """Pannes constatées, par clé. Une automatisation dont l'état est inconnu (None) n'en produit aucune."""
    found: dict[str, dict] = {}
    loop, page = runs.get(LOOP), runs.get(PAGE)

    if loop is not None and active_hours(now):
        newest = min((_age(r, now) for r in loop), default=float("inf"))
        running = any(r.get("status") != "completed" for r in loop)
        if not running and newest > STOPPED_MINUTES:
            since = f"{int(newest)} minutes" if newest != float("inf") else "une durée inconnue"
            found["boucle"] = {
                "titre": "La boucle du quart d'heure est arrêtée",
                "faits": f"Aucun tour de la boucle depuis {since}, alors qu'elle devrait tourner (semaine, 6 h à 22 h UTC). Les relances automatiques n'ont pas pris.",
                "effet": "La page n'est plus mise à jour tous les quarts d'heure : elle retombe sur ses passages planifiés, toutes les deux heures environ. La sentinelle ne réagit plus dans la journée.",
                "geste": "Rien d'urgent : la garde continue d'essayer de la relancer. Si ce message n'est pas suivi d'un « Rétabli » dans l'heure, prévenez Claude."}

    if page is not None:
        done = _finished(page)
        if len(done) >= 2 and _failed(done[0]) and _failed(done[1]):
            found["page"] = {
                "titre": "La publication de la page échoue",
                "faits": f"Les deux dernières publications ont échoué (la dernière le {_clock(done[0])}, exécution n° {done[0].get('number')}).",
                "effet": "La page reste affichée dans son dernier état réussi : les cours et les analyses n'y sont plus mis à jour.",
                "geste": "Prévenez Claude : c'est en général une erreur introduite par une modification récente, ou la source de cours indisponible."}
        elif loop is not None and active_hours(now):
            turns = sum(1 for r in loop if _age(r, now) <= 40)
            fresh = any(r.get("conclusion") == "success" and _age(r, now, "updatedAt") <= STALE_MINUTES for r in page)
            if turns >= 2 and not fresh:
                found["page"] = {
                    "titre": "La page n'est plus mise à jour",
                    "faits": f"La boucle tourne, mais aucune publication n'a réussi depuis plus de {STALE_MINUTES} minutes.",
                    "effet": "La page affiche des données anciennes.",
                    "geste": "Prévenez Claude si ce message n'est pas suivi d'un « Rétabli » dans l'heure."}

    def last_failed(name: str) -> dict | None:
        listed = runs.get(name)
        done = _finished(listed) if listed is not None else []
        return done[0] if done and _failed(done[0]) else None

    run = last_failed(TESTS)
    if run:
        found["tests"] = {
            "titre": "Les tests automatiques échouent",
            "faits": f"La dernière série de tests a échoué le {_clock(run)} (exécution n° {run.get('number')}).",
            "effet": "La page continue de fonctionner, mais la dernière modification du code n'est pas validée.",
            "geste": "Prévenez Claude : une modification récente est à corriger."}
    run = last_failed(ARCHIVE)
    if run:
        found["archive"] = {
            "titre": "L'archive des données échoue",
            "faits": f"La dernière archive vers le dépôt privé a échoué le {_clock(run)} (exécution n° {run.get('number')}).",
            "effet": "Les données restent dans la base du projet, mais ne sont plus recopiées dans le dépôt privé. L'archive reprendra là où elle s'est arrêtée.",
            "geste": "Cause la plus fréquente : le jeton d'accès au dépôt privé a expiré. Il faut en créer un nouveau et le ranger dans le secret DONNEES_TOKEN ; Claude peut vous guider."}
    run = last_failed(NIGHTLY)
    if run:
        found["soir"] = {
            "titre": "Le travail du soir a échoué",
            "faits": f"La dernière exécution du travail du soir a échoué le {_clock(run)} (exécution n° {run.get('number')}).",
            "effet": "Le jugement des analyses passées, le journal des prévisions ou l'enregistrement de la base n'ont peut-être pas été faits. Une copie de secours de la base est jointe à l'exécution.",
            "geste": "Prévenez Claude. Il sera retenté de lui-même la nuit suivante."}
    return found


def decide(runs: dict[str, list | None], open_issues: list | None, now: datetime) -> dict:
    """Décisions du tour : {"relancer": [...], "ouvrir": [{cle, titre, faits, effet, geste}], "fermer": [{number, cle}]}."""
    out = {"relancer": [], "ouvrir": [], "fermer": []}
    loop = runs.get(LOOP)
    if loop is not None and active_hours(now):
        running = any(r.get("status") != "completed" for r in loop)
        newest = min((_age(r, now) for r in loop), default=float("inf"))
        if not running and newest > ALIVE_MINUTES:
            out["relancer"].append(LOOP)
    if open_issues is None:  # sans la liste des signalements ouverts, impossible de savoir ce qui est déjà signalé
        return out
    found = problems(runs, now)
    already: dict[str, int] = {}
    for issue in open_issues:
        match = TITLE_KEY.search(str(issue.get("title", "")))
        if match and isinstance(issue.get("number"), int):
            already.setdefault(match.group(1), issue["number"])
    for key, problem in found.items():
        if key not in already:
            out["ouvrir"].append({"cle": key, **problem})
    for key, number in already.items():
        workflow = KEYS.get(key)
        known = workflow is not None and runs.get(workflow) is not None and (key != "page" or runs.get(LOOP) is not None)
        # La boucle n'est jugée que pendant ses heures : hors de celles-ci, sa panne n'est ni confirmée ni levée.
        if known and key not in found and (key != "boucle" or active_hours(now)):
            out["fermer"].append({"number": number, "cle": key})
    return out


def issue_text(problem: dict, repository: str = "", site: str = "") -> tuple[str, str]:
    """Titre et corps (Markdown) du signalement d'une panne."""
    key = problem["cle"]
    title = f"⚠️ Panne ({key}) — {problem['titre']}"
    workflow = KEYS.get(key, "")
    lines = [f"## ⚠️ {problem['titre']}", "",
             "> Message automatique de la garde du tableau de bord. Un seul message par panne ; un autre suivra quand elle sera réparée.", "",
             "| | |", "|---|---|",
             f"| **Ce qui se passe** | {problem['faits']} |",
             f"| **Ce que ça change** | {problem['effet']} |",
             f"| **Ce qu'il faut faire** | {problem['geste']} |", ""]
    links = []
    if site:
        links.append(f"[État des automatisations]({site.rstrip('/')}/#fiabilite)")
    if repository and workflow:
        links.append(f"[Exécutions sur GitHub](https://github.com/{repository}/actions/workflows/{workflow})")
    if links:
        lines += ["---", " · ".join(links)]
    return title, "\n".join(lines)


def recovery_text(key: str, now: datetime) -> str:
    return f"✅ **Rétabli** le {now.strftime('%d/%m à %H h %M UTC')} : ce point fonctionne de nouveau. Ce signalement est fermé automatiquement."


def _load(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else None
    except (OSError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Décide des relances et des signalements de panne à partir de l'état relevé.")
    parser.add_argument("--dir", help="dossier des relevés (<automatisation>.json, pannes.json)")
    parser.add_argument("--reveil", action="store_true", help="décision du réveil de la boucle : écrit « action secondes », puis la raison")
    parser.add_argument("--repo", default="", help="dépôt, sous la forme propriétaire/nom")
    parser.add_argument("--site", default="", help="adresse de la page publiée")
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    if args.reveil:
        decision = wake(now)
        print(f"{decision['action']} {decision['secondes']}")
        print(decision["raison"])
        return
    if not args.dir:
        parser.error("--dir est requis")
    folder = Path(args.dir)
    runs = {name: _load(folder / f"{name}.json") for name in WATCHED}
    decision = decide(runs, _load(folder / "pannes.json"), now)

    (folder / "relancer.txt").write_text("".join(f"{name}\n" for name in decision["relancer"]), encoding="utf-8")
    opened = folder / "ouvrir"
    opened.mkdir(exist_ok=True)
    for problem in decision["ouvrir"]:
        title, body = issue_text(problem, args.repo, args.site)
        (opened / f"{problem['cle']}.md").write_text(title + "\n\n" + body + "\n", encoding="utf-8")
    (folder / "fermer.txt").write_text("".join(f"{item['number']}|{recovery_text(item['cle'], now)}\n" for item in decision["fermer"]), encoding="utf-8")

    unread = [name for name, listed in runs.items() if listed is None]
    print(f"Santé : {len(decision['relancer'])} relance(s), {len(decision['ouvrir'])} panne(s) à signaler, {len(decision['fermer'])} rétablie(s)"
          + (f" ; état illisible pour {', '.join(unread)}" if unread else "") + ".")
    for problem in decision["ouvrir"]:
        print(f"  Panne ({problem['cle']}) : {problem['titre']} — {problem['faits']}")


if __name__ == "__main__":
    main()
