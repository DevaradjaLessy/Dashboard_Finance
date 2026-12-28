"""Archive des données dans un dépôt privé : l'historique durable du projet, séparé du code.

Le code et la page restent dans le dépôt public. Les données (analyses et leurs entrées, jugements,
fourchettes émises et leurs résultats, événements du radar et hypothèses de liens, dépenses, incidents)
sont recopiées chaque soir dans un dépôt privé, pour être conservées et exploitées dans le temps.

Format : des fichiers texte, une ligne JSON par enregistrement, un fichier par type et par mois
(`analyses/2026-12.jsonl`, `jugements/2026-12.jsonl`…). On n'y fait qu'ajouter des lignes : un
enregistrement déjà archivé n'est jamais réécrit. Un résultat qui arrive plus tard (le jugement d'une
analyse, l'issue d'une fourchette) est un enregistrement à part, daté de son arrivée. Ce format grossit
de quelques kilo-octets par jour, se relit à l'œil et se compare d'une version à l'autre, à l'inverse
d'une base binaire recopiée entière à chaque passage.

Usage : `python archive.py --out DOSSIER` (un clone du dépôt de données). Lecture seule sur la base du
projet ; n'appelle ni réseau ni modèle, et n'utilise que la bibliothèque standard de Python : l'automatisation
qui l'exécute n'a rien à installer.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

# Par type d'archive : requête, colonne qui donne le mois, colonnes de la clé (un enregistrement = une clé).
SOURCES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "analyses": ("SELECT * FROM predictions ORDER BY id", "entry_date", ("ticker", "entry_date")),
    "jugements": ("""SELECT e.*, p.ticker, p.entry_date, p.verdict FROM evaluations e JOIN predictions p ON p.id = e.prediction_id
                     WHERE e.outcome IS NOT NULL ORDER BY e.id""", "evaluated_at", ("ticker", "entry_date", "horizon_days")),
    "fourchettes": ("SELECT * FROM range_forecasts ORDER BY id", "made_on", ("ticker", "made_on", "horizon", "model")),
    "fourchettes_resultats": ("""SELECT ticker, made_on, horizon, model, role, target_date, outcome_date, return_pct, result
                                 FROM range_forecasts WHERE result IS NOT NULL ORDER BY id""", "outcome_date", ("ticker", "made_on", "horizon", "model")),
    "depenses": ("SELECT * FROM llm_usage ORDER BY id", "created_at", ("created_at", "provider", "model", "role", "input_tokens", "output_tokens")),
    "incidents": ("SELECT * FROM incidents ORDER BY id", "created_at", ("created_at", "subject", "message")),
    "rondes": ("SELECT * FROM sentinel_rounds ORDER BY id", "created_at", ("created_at", "picked")),
    "lectures": ("SELECT * FROM web_reads ORDER BY id", "created_at", ("created_at", "host", "purpose")),
}
JSON_COLUMNS = ("models", "quant_json", "news_json", "risk_json", "decision_json", "candidates")  # texte JSON de la base, rangé comme objet
DROPPED = ("id", "prediction_id")  # identifiants internes de la base, sans valeur hors d'elle


def _record(row: sqlite3.Row) -> dict:
    out = {}
    for key in row.keys():
        if key in DROPPED:
            continue
        value = row[key]
        if key in JSON_COLUMNS and isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                pass
        out[key] = value
    return out


def _key(record: dict, columns: tuple[str, ...]) -> str:
    return json.dumps([record.get(c) for c in columns], ensure_ascii=False, sort_keys=True)


def _existing_keys(folder: Path, columns: tuple[str, ...]) -> set[str]:
    """Clés déjà archivées, tous mois confondus (un enregistrement ne s'écrit qu'une fois)."""
    keys = set()
    for path in sorted(folder.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                keys.add(_key(json.loads(line), columns))
            except ValueError:
                log.warning("archive : ligne illisible ignorée dans %s", path.name)
    return keys


def _append(folder: Path, records: list[dict], month_column: str, columns: tuple[str, ...]) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    known, added = _existing_keys(folder, columns), 0
    by_month: dict[str, list[str]] = {}
    for record in records:
        key = _key(record, columns)
        month = str(record.get(month_column) or "")[:7]
        if key in known or len(month) != 7:
            continue
        known.add(key)
        by_month.setdefault(month, []).append(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False, default=str))
        added += 1
    for month, lines in sorted(by_month.items()):
        with (folder / f"{month}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    return added


def _clean(value):
    """Structure sérialisable en JSON strict (une valeur non finie devient vide)."""
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def radar_events(state: dict | None, min_age_hours: float = 24.0, now=None) -> list[dict]:
    """Événements du radar à archiver : ceux repérés depuis plus d'un jour, donc stabilisés."""
    from datetime import datetime, timedelta, timezone

    limit = ((now or datetime.now(timezone.utc)) - timedelta(hours=min_age_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []
    for event in (state or {}).get("events", []):
        if not isinstance(event, dict) or str(event.get("first_seen", "9")) > limit:
            continue
        out.append({k: event.get(k) for k in ("id", "domain", "type", "scope", "summary", "classified_by", "sources", "first_seen", "last_seen", "titles", "links")})
    return out


def run(out_dir: Path | str, db_path: Path | str | None = None, radar_state: dict | None = None) -> dict[str, int]:
    """Ajoute à l'archive ce qui n'y est pas encore. Renvoie le nombre d'enregistrements ajoutés par type."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    added: dict[str, int] = {}
    path = Path(db_path or os.environ.get("DB_PATH") or "predictions_log.db")
    if path.is_file():
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)  # lecture seule : l'archive ne modifie jamais la base
        conn.row_factory = sqlite3.Row
        try:
            for name, (query, month_column, columns) in SOURCES.items():
                try:
                    records = [_clean(_record(row)) for row in conn.execute(query)]
                except sqlite3.Error as exc:  # table absente d'une base ancienne : ce type est simplement sauté
                    log.info("archive : %s indisponible (%s)", name, exc)
                    continue
                added[name] = _append(out / name, records, month_column, columns)
        finally:
            conn.close()
    if radar_state:
        added["evenements"] = _append(out / "evenements", [_clean(e) for e in radar_events(radar_state)], "first_seen", ("id",))
    readme = out / "LISEZ-MOI.md"
    if not readme.exists():
        readme.write_text(
            "# Données du tableau de bord d'investissement\n\n"
            "Historique archivé chaque soir par le dépôt du projet. Un dossier par type, un fichier par mois, une ligne JSON\n"
            "par enregistrement. On n'y fait qu'ajouter : un enregistrement archivé n'est jamais réécrit.\n\n"
            "- `analyses/` : chaque analyse avancée, avec ses données d'entrée (calculs, actualités, contradiction, décision).\n"
            "- `jugements/` : ce que le marché a fait 7 et 30 jours après chaque analyse.\n"
            "- `fourchettes/` et `fourchettes_resultats/` : fourchettes de cours émises, puis leur issue à l'échéance.\n"
            "- `evenements/` : événements du radar du monde et hypothèses de liens vers les actifs.\n"
            "- `rondes/` : rondes de la sentinelle (actifs relevés, choix du tri, verdicts, alerte, coût).\n"
            "- `depenses/` : chaque appel de modèle et son coût.\n"
            "- `incidents/` : pannes et replis.\n", encoding="utf-8")
    return added


def write_status(out_dir: Path | str, added: dict[str, int]) -> None:
    """Note le dernier passage de l'archive (heure, ajouts, totaux par type) : témoin que l'écriture fonctionne."""
    out = Path(out_dir)
    totals = {folder.name: sum(len(p.read_text(encoding="utf-8").splitlines()) for p in folder.glob("*.jsonl"))
              for folder in sorted(out.iterdir()) if folder.is_dir() and not folder.name.startswith(".")}
    (out / "etat.json").write_text(json.dumps({"dernier_passage": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                               "ajoutes": added, "total_par_type": totals}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive les données du projet dans un dossier (clone du dépôt de données).")
    parser.add_argument("--out", required=True, help="dossier de l'archive")
    parser.add_argument("--db", default="", help="base du projet (par défaut : predictions_log.db)")
    parser.add_argument("--radar-state", default="", help="état conservé du radar du monde (fichier JSON), s'il existe")
    args = parser.parse_args()
    state = None
    if args.radar_state:
        try:
            state = json.loads(Path(args.radar_state).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = None
    added = run(args.out, args.db or None, radar_state=state)
    write_status(args.out, added)
    total = sum(added.values())
    print(f"Archive : {total} enregistrement(s) ajouté(s)" + (" — " + ", ".join(f"{k} {v}" for k, v in added.items() if v) if total else "") + ".")


if __name__ == "__main__":
    main()
