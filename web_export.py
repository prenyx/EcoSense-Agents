"""Baut ein JSON-Bundle aus den Agenten-Daten — für die Lovable-Web-App.

Zwei Betriebsarten, ein Format:

    python web_export.py                       # schreibt web-data/*.json
    python web_export.py --out public/data     # direkt in den Lovable-Ordner
    python web_export.py --bundle-only         # nur die eine Sammeldatei

Dieselbe Struktur liefert die API unter GET /api/export (main.py nutzt diese
Funktion). Die UI kann also zuerst die API fragen und bei Fehler dieselbe Datei
laden — ein Datenformat, zwei Quellen.

Aufbau des Bundles
------------------
generated_at, counts, agents (beide Agent-Karten mit cards), signals, players,
player_groups, candidates, frameworks, frameworks_by_region, factchecks,
top_players, delta, hinweise
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "agents"))
from agents import common  # noqa: E402

AGENT_LABELS = {
    "ecosystem": "Ecosystem Actors Agent",
    "regulatory": "Regulatory Agent",
}
REGION_ORDER = ("EU", "USA Nord", "Türkei", "Global")
OPEN_STATES = {"", "offen", "pending", "unbestätigt"}


def _rows(path: Path) -> list[dict[str, str]]:
    return common.read_rows(path)


def _open(item: dict[str, str]) -> bool:
    return (item.get("approval_status") or item.get("status") or "").strip().lower() in OPEN_STATES


def _last_run(storage_dir: Path, agent: str) -> dict[str, Any] | None:
    log = storage_dir / "agent_runs.jsonl"
    if not log.is_file():
        return None
    last: dict[str, Any] | None = None
    for line in log.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("agent") != agent:
            continue
        if last is None or (record.get("started_at") or "") >= (last.get("started_at") or ""):
            last = record
    if last is None:
        return None
    return {
        "run_id": last.get("run_id"),
        "status": last.get("status"),
        "started_at": last.get("started_at"),
        "finished_at": last.get("finished_at"),
        "duration_s": last.get("duration_s"),
        "region": last.get("region"),
        "error": last.get("error"),
        "cards": last.get("cards") or {},
    }


def build_bundle(
    data_dir: Path | None = None,
    storage_dir: Path | None = None,
    *,
    model: str | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    """Liest die CSVs und liefert das Bundle (identisch für API und Datei)."""
    curated = (Path(data_dir) if data_dir else common.CURATED_DIR)
    storage = (Path(storage_dir) if storage_dir else common.STORAGE_DIR)
    regulatory = curated.parent / "regulatory"

    signals = _rows(curated / "signals.csv")
    players = _rows(curated / "players.csv")
    candidates = _rows(curated / "discovered_players_candidates.csv")
    frameworks = _rows(regulatory / "frameworks.csv")
    if not frameworks and common.FRAMEWORKS_CSV.is_file():
        frameworks = _rows(common.FRAMEWORKS_CSV)
    factchecks = _rows(curated.parent / "faktenchecks.csv")
    if not factchecks and common.FACTCHECKS_CSV.is_file():
        factchecks = _rows(common.FACTCHECKS_CSV)

    # --- Player-Gruppen für die Ecosystem Map ---
    groups: dict[str, dict[str, int]] = {}
    for group in common.PLAYER_GROUPS:
        confirmed = sum(
            1 for player in players
            if player.get("player_group") == group and player.get("Freigabe_Robatech (Ja/Nein)") == "Ja"
        )
        suggested = sum(1 for cand in candidates if cand.get("group") == group and _open(cand))
        groups[group] = {"bestaetigt": confirmed, "vorgeschlagen": suggested}

    confirmed_players = [p for p in players if p.get("Freigabe_Robatech (Ja/Nein)") == "Ja"]
    open_candidates = [c for c in candidates if _open(c)]

    # --- Agent-Karten ---
    eco_signals = [s for s in signals if s.get("agent") == AGENT_LABELS["ecosystem"]]
    reg_signals = [s for s in signals if s.get("agent") == AGENT_LABELS["regulatory"]]
    open_factchecks = [f for f in factchecks if _open(f)]

    eco_cards = {
        "neue_signale": len(eco_signals),
        "signale_gesamt": len(signals),
        "bestaetigte_player": len(confirmed_players),
        "vorgeschlagene_player": len(open_candidates),
        "gruppen": groups,
        "hinweise": [],
    }
    reg_cards = {
        "neue_signale": len(reg_signals),
        "signale_gesamt": len(signals),
        "rahmenwerke": len(frameworks),
        "ohne_termine": sum(1 for fw in frameworks if not fw.get("key_dates")),
        "offene_faktenchecks": len(open_factchecks),
        "hinweise": [],
    }

    agents = {
        key: {
            "id": key,
            "label": AGENT_LABELS[key],
            "model": model or common.LLM_MODEL,
            "backend": backend or common.LLM_BACKEND,
            "regions": ["EU", "USA", "TR"] if key == "regulatory" else None,
            "status": "aktiv",
            "run_count": 0,
            "last_run": _last_run(storage, key),
            "cards": eco_cards if key == "ecosystem" else reg_cards,
        }
        for key in AGENT_LABELS
    }
    for key, card in agents.items():
        card["run_count"] = len([r for r in _all_runs(storage) if r.get("agent") == key])

    by_region: dict[str, list[dict[str, str]]] = {region: [] for region in REGION_ORDER}
    for framework in frameworks:
        by_region.setdefault(framework.get("region", "Global"), []).append(framework)

    top_players = sorted(
        confirmed_players,
        key=lambda p: (-int(p.get("signal_count") or 0), p.get("player_name", "")),
    )[:5]

    hints: list[str] = []
    if not signals:
        hints.append("Keine Signale in signals.csv — die Agenten sind noch nicht gelaufen oder sources/ ist leer.")
    if not frameworks:
        hints.append("Keine Rahmenwerke in data/regulatory/frameworks.csv.")
    if open_factchecks:
        hints.append(f"{len(open_factchecks)} offene Faktenchecks: bitte Quelle ergänzen.")

    delta = {}
    delta_file = curated.parent / "delta_latest.csv"
    if delta_file.is_file():
        delta_rows = _rows(delta_file)
        counts: dict[str, int] = {}
        for row in delta_rows:
            counts[row.get("delta", "")] = counts.get(row.get("delta", ""), 0) + 1
        delta = {"counts": counts, "rows": delta_rows[:50]}

    return {
        "generated_at": common.now_iso(),
        "source": "csv-export",
        "counts": {
            "signals": len(signals),
            "players": len(players),
            "confirmed_players": len(confirmed_players),
            "candidates": len(candidates),
            "open_candidates": len(open_candidates),
            "frameworks": len(frameworks),
            "factchecks": len(factchecks),
        },
        "agents": agents,
        "signals": signals,
        "players": players,
        "player_groups": [{"group": group, **values} for group, values in groups.items()],
        "candidates": candidates,
        "frameworks": frameworks,
        "frameworks_by_region": {region: items for region, items in by_region.items() if items},
        "factchecks": factchecks,
        "top_players": top_players,
        "delta": delta,
        "hinweise": hints,
    }


def _all_runs(storage_dir: Path) -> list[dict[str, Any]]:
    log = storage_dir / "agent_runs.jsonl"
    if not log.is_file():
        return []
    runs: list[dict[str, Any]] = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            runs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return runs


def write_bundle(bundle: dict[str, Any], out_dir: Path, *, split_files: bool = True) -> list[Path]:
    """Schreibt die Sammeldatei und (optional) je Bereich eine eigene Datei."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    bundle_path = out_dir / "ecosense-data.json"
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    written.append(bundle_path)

    if split_files:
        for name in (
            "agents", "signals", "players", "player_groups", "candidates",
            "frameworks", "frameworks_by_region", "factchecks", "top_players", "delta",
        ):
            path = out_dir / f"{name}.json"
            path.write_text(json.dumps(bundle[name], ensure_ascii=False, indent=2), encoding="utf-8")
            written.append(path)

        meta = {key: bundle[key] for key in ("generated_at", "source", "counts", "hinweise")}
        path = out_dir / "meta.json"
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(path)

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agenten-Daten als JSON für die Web-App exportieren")
    parser.add_argument("--data-dir", type=Path, help=f"CSV-Ordner (Standard: {common.CURATED_DIR})")
    parser.add_argument("--storage-dir", type=Path, help=f"Laufprotokoll (Standard: {common.STORAGE_DIR})")
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "web-data", help="Zielordner (Standard: web-data/)")
    parser.add_argument("--bundle-only", action="store_true", help="nur ecoseense-data.json schreiben")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    bundle = build_bundle(args.data_dir, args.storage_dir)
    files = write_bundle(bundle, args.out, split_files=not args.bundle_only)

    if not args.quiet:
        counts = bundle["counts"]
        print(f"Export nach {args.out}")
        print(
            f"  Signale: {counts['signals']} | Player: {counts['players']} "
            f"({counts['confirmed_players']} bestätigt) | Vorschläge offen: {counts['open_candidates']}"
        )
        print(
            f"  Rahmenwerke: {counts['frameworks']} | Faktenchecks: {counts['factchecks']}"
        )
        for hint in bundle["hinweise"]:
            print(f"  Hinweis: {hint}")
        print(f"  Dateien: {', '.join(p.name for p in files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
