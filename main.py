"""EcoSense Agents — Einstiegspunkt (CLI + FastAPI) für das Robatech-Frontend.

Ein File, zwei Betriebsarten:

    python main.py serve                 # HTTP-API für das Frontend (Standard)
    python main.py run --agent all       # beide Agenten einmal per CLI laufen lassen
    python main.py status                # letzter Lauf je Agent
    python main.py rag --question "..."  # Frage an rag_pipeline.py

Installation:
    pip install fastapi "uvicorn[standard]"

Konfiguration über Umgebungsvariablen (oder .env, siehe load_dotenv unten):
    ECOSENSE_LLM_MODEL    Standard: Qwen/Qwen3-8B
    ECOSENSE_DATA_DIR     Standard: <Projekt>/data
    ECOSENSE_STORAGE_DIR  Standard: <Projekt>/storage
    ECOSENSE_CORS_ORIGINS Standard: * (nur für lokale Entwicklung gedacht)

Wie die Agenten aufgerufen werden
---------------------------------
main.py importiert agents/ecosystem_actors_agent.py und agents/regulatory_agent.py
per Dateipfad und sucht darin den ersten vorhandenen Einstiegspunkt aus:
    run, run_agent, run_once, execute, main
Unterstützt die Funktion Keyword-Argumente (model, region, data_dir, dry_run, ...),
werden sie übergeben; sonst wird ohne Argumente aufgerufen. Rückgabe darf dict,
list, str oder None sein. Wer eine feste Signatur will, definiert im Agenten:

    def run(*, model: str = "Qwen/Qwen3-8B", region: str | None = None,
            data_dir: str = "data/curated_players", dry_run: bool = False) -> dict:
        ...
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import os
import sys
import threading
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROJECT_DIR = Path(__file__).resolve().parent


def load_dotenv(path: Path | None = None) -> None:
    """Liest <Projekt>/.env, ohne zusätzliche Abhängigkeit (python-dotenv optional)."""
    env_path = path or PROJECT_DIR / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv(PROJECT_DIR / ".env")  # muss vor dem Lesen der Variablen unten laufen

DATA_DIR = Path(os.getenv("ECOSENSE_DATA_DIR", PROJECT_DIR / "data")).resolve()
CURATED_DIR = DATA_DIR / "curated_players"
SOURCES_DIR = Path(os.getenv("ECOSENSE_SOURCES_DIR", PROJECT_DIR / "sources")).resolve()
SNAPSHOT_DIR = DATA_DIR / "snapshots"
STORAGE_DIR = Path(os.getenv("ECOSENSE_STORAGE_DIR", PROJECT_DIR / "storage")).resolve()
RUN_LOG = STORAGE_DIR / "agent_runs.jsonl"
DECISION_LOG = STORAGE_DIR / "candidate_decisions.jsonl"
LLM_MODEL = os.getenv("ECOSENSE_LLM_MODEL", "Qwen/Qwen3-8B")
CORS_ORIGINS = [o.strip() for o in os.getenv("ECOSENSE_CORS_ORIGINS", "*").split(",") if o.strip()]

AGENT_SPECS: dict[str, dict[str, Any]] = {
    "ecosystem": {
        "label": "Ecosystem Actors Agent",
        "file": PROJECT_DIR / "agents" / "ecosystem_actors_agent.py",
        "regions": None,
    },
    "regulatory": {
        "label": "Regulatory Agent",
        "file": PROJECT_DIR / "agents" / "regulatory_agent.py",
        "regions": ["EU", "USA", "TR"],
    },
}

ENTRY_POINT_NAMES = ("run", "run_agent", "run_once", "execute", "main")

_lock = threading.Lock()
_runs: dict[str, dict[str, Any]] = {}
_agent_modules: dict[str, Any] = {}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Agenten laden und aufrufen
# --------------------------------------------------------------------------- #
def load_agent_module(agent: str):
    """Importiert die Agent-Datei per Pfad (funktioniert auch ausserhalb eines Packages).

    Das Modul wird gecacht; ECOSENSE_AGENT_RELOAD=1 lädt bei jedem Lauf neu (Entwicklung).
    """
    spec = AGENT_SPECS[agent]
    path: Path = spec["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Agent-Datei nicht gefunden: {path}")

    reload_agents = os.getenv("ECOSENSE_AGENT_RELOAD", "0") == "1"
    if not reload_agents and agent in _agent_modules:
        return _agent_modules[agent]

    module_name = f"ecosense_agents.{agent}"
    module_spec = importlib.util.spec_from_file_location(module_name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Modul konnte nicht geladen werden: {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))  # damit lokale Imports im Agenten greifen
    module_spec.loader.exec_module(module)
    _agent_modules[agent] = module
    return module


def find_entry_point(module) -> Callable[..., Any]:
    for name in ENTRY_POINT_NAMES:
        candidate = getattr(module, name, None)
        if callable(candidate):
            return candidate
    raise AttributeError(
        f"Kein Einstiegspunkt gefunden. Erwartet eine der Funktionen: {', '.join(ENTRY_POINT_NAMES)}"
    )


def call_entry_point(func: Callable[..., Any], context: dict[str, Any]) -> Any:
    """Übergibt nur die Argumente, die die Funktion laut Signatur akzeptiert."""
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func()

    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return func(**context)

    kwargs = {
        name: value
        for name, value in context.items()
        if name in parameters
        and parameters[name].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return func(**kwargs)


def normalize_result(result: Any) -> dict[str, Any]:
    if result is None:
        return {}
    if isinstance(result, dict):
        return result
    if isinstance(result, (list, tuple, set)):
        return {"items": list(result), "count": len(result)}
    return {"summary": str(result)}


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records[-limit:] if limit else records


def execute_agent(
    agent: str,
    *,
    region: str | None = None,
    dry_run: bool = False,
    run_id: str | None = None,
    source_url: str | None = None,
    limit_sources: int | None = None,
) -> dict[str, Any]:
    """Führt einen Agenten aus und liefert einen Run-Datensatz (ohne zu werfen)."""
    if agent not in AGENT_SPECS:
        raise ValueError(f"Unbekannter Agent '{agent}'. Erlaubt: {', '.join(AGENT_SPECS)}")

    started = now_iso()
    run_id = run_id or f"{agent}-{uuid.uuid4().hex[:8]}"
    record: dict[str, Any] = {
        "run_id": run_id,
        "agent": agent,
        "label": AGENT_SPECS[agent]["label"],
        "region": region,
        "model": LLM_MODEL,
        "dry_run": dry_run,
        "status": "running",
        "started_at": started,
        "finished_at": None,
        "duration_s": None,
        "result": None,
        "error": None,
    }

    with _lock:
        _runs[run_id] = record

    started_ts = datetime.now(timezone.utc)
    try:
        module = load_agent_module(agent)
        entry = find_entry_point(module)
        context = {
            "model": LLM_MODEL,
            "model_name": LLM_MODEL,
            "llm_model": LLM_MODEL,
            "region": region,
            "regions": [region] if region else None,
            "data_dir": str(CURATED_DIR),
            "csv_dir": str(CURATED_DIR),
            "out_dir": str(CURATED_DIR),
            "sources_dir": str(SOURCES_DIR),
            "source_url": source_url,
            "limit_sources": limit_sources,
            "storage_dir": str(STORAGE_DIR),
            "dry_run": dry_run,
        }
        result = call_entry_point(entry, context)
        record["status"] = "completed"
        record["result"] = normalize_result(result)
        record["cards"] = build_cards(agent, record["result"])
        record["entry_point"] = entry.__name__
    except SystemExit as exc:  # argparse in einem Agenten beendet sonst den Server
        record["status"] = "failed"
        record["error"] = f"SystemExit({exc.code}) — Agent nutzt vermutlich argparse; bitte run() statt main() anbieten."
    except Exception as exc:  # noqa: BLE001 — Fehler gehört in die Antwort, nicht ins Log
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=8)

    finished_ts = datetime.now(timezone.utc)
    record["finished_at"] = now_iso()
    record["duration_s"] = round((finished_ts - started_ts).total_seconds(), 2)

    with _lock:
        _runs[run_id] = record
    append_jsonl(RUN_LOG, record)
    return record


def build_cards(agent: str, result: dict[str, Any]) -> dict[str, Any]:
    """Mappt das Agent-Ergebnis auf die Zahlen, die das Frontend anzeigt."""
    signals = result.get("signale") or {}
    cards: dict[str, Any] = {
        "neue_signale": signals.get("neu", 0),
        "geaenderte_signale": signals.get("geaendert", 0),
        "signale_gesamt": signals.get("gesamt", 0),
        "delta": result.get("delta") or {},
        "hinweise": result.get("hinweise") or [],
    }
    if agent == "ecosystem":
        player = result.get("player") or {}
        cards.update(
            {
                "bestaetigte_player": player.get("bestaetigt", 0),
                "vorgeschlagene_player": player.get("vorgeschlagen_offen", 0),
                "neu_vorgeschlagen": player.get("neu_vorgeschlagen", 0),
                "gruppen": player.get("gruppen") or {},
            }
        )
    else:
        frameworks = result.get("rahmenwerke") or {}
        cards.update(
            {
                "rahmenwerke": frameworks.get("gesamt", 0),
                "rahmenwerke_aktualisiert": frameworks.get("aktualisiert", 0),
                "ohne_termine": frameworks.get("ohne_termine", 0),
                "offene_faktenchecks": result.get("offene_faktenchecks", 0),
            }
        )
    return cards


def start_agent_run(
    agent: str,
    *,
    region: str | None = None,
    dry_run: bool = False,
    source_url: str | None = None,
    limit_sources: int | None = None,
) -> dict[str, Any]:
    """Startet den Agenten im Hintergrund (Modell-Läufe dauern Minuten)."""
    run_id = f"{agent}-{uuid.uuid4().hex[:8]}"
    placeholder = {
        "run_id": run_id,
        "agent": agent,
        "label": AGENT_SPECS[agent]["label"],
        "region": region,
        "model": LLM_MODEL,
        "dry_run": dry_run,
        "status": "running",
        "started_at": now_iso(),
        "finished_at": None,
        "duration_s": None,
        "result": None,
        "error": None,
    }
    with _lock:
        _runs[run_id] = placeholder

    def worker() -> None:
        execute_agent(
            agent,
            region=region,
            dry_run=dry_run,
            run_id=run_id,
            source_url=source_url,
            limit_sources=limit_sources,
        )

    threading.Thread(target=worker, name=f"agent-{agent}", daemon=True).start()
    return placeholder


def run_status() -> dict[str, Any]:
    """Zusammenfassung je Agent: letzter Lauf, Anzahl Läufe, offene Vorschläge."""
    with _lock:
        memory_runs = list(_runs.values())
    persisted = read_jsonl(RUN_LOG)
    seen = {r["run_id"] for r in memory_runs}
    all_runs = [r for r in persisted if r.get("run_id") not in seen] + memory_runs

    agents: dict[str, Any] = {}
    for key, spec in AGENT_SPECS.items():
        own = [r for r in all_runs if r.get("agent") == key]
        own.sort(key=lambda r: r.get("started_at") or "")
        last = own[-1] if own else None
        agents[key] = {
            "id": key,
            "label": spec["label"],
            "available": spec["file"].is_file(),
            "file": spec["file"].name,
            "regions": spec["regions"],
            "model": LLM_MODEL,
            "status": "aktiv" if spec["file"].is_file() else "nicht gefunden",
            "run_count": len(own),
            "last_run": last,
            "running": any(r.get("status") == "running" for r in own),
        }
    return {"agents": agents, "runs_total": len(all_runs), "open_candidates": len(open_candidates())}


# --------------------------------------------------------------------------- #
# CSV-Zugriff für das Frontend
# --------------------------------------------------------------------------- #
def detect_delimiter(path: Path) -> str:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
    return ";" if header.count(";") > header.count(",") else ","


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    delimiter = detect_delimiter(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        return [
            {k: (v or "").strip() for k, v in row.items() if k}
            for row in reader
            if any(str(v or "").strip() for v in row.values())
        ]


def candidate_rows() -> list[dict[str, Any]]:
    rows = read_csv_rows(CURATED_DIR / "discovered_players_candidates.csv")
    decisions = {d["candidate_name"].lower(): d for d in read_jsonl(DECISION_LOG) if d.get("candidate_name")}
    merged: list[dict[str, Any]] = []
    for row in rows:
        name = (
            row.get("candidate_name")
            or row.get("player_name")
            or row.get("name")
            or row.get("id")
            or "unbenannt"
        )
        decision = decisions.get(name.lower())
        merged.append(
            {
                "candidate_name": name,
                "group": row.get("group") or row.get("player_group") or row.get("suggested_group", ""),
                "hq": row.get("hq") or row.get("headquarters") or row.get("country", ""),
                "reason": row.get("reason") or row.get("reasoning", ""),
                "source": row.get("source_url") or row.get("source_link") or row.get("url", ""),
                "date": row.get("date") or row.get("discovered_at", ""),
                "csv_status": row.get("approval_status") or row.get("status", "offen"),
                "status": decision["decision"] if decision else (row.get("approval_status") or "offen"),
                "comment": decision.get("comment") if decision else "",
                "decided_by": decision.get("actor") if decision else "",
                "decided_at": decision.get("timestamp") if decision else "",
            }
        )
    return merged


def open_candidates() -> list[dict[str, Any]]:
    return [c for c in candidate_rows() if c["status"] in {"offen", "", "pending"}]


def signal_rows() -> list[dict[str, Any]]:
    return read_csv_rows(CURATED_DIR / "signals.csv")


def record_decision(
    candidate_name: str,
    decision: str,
    *,
    group: str | None = None,
    comment: str = "",
    actor: str = "",
) -> dict[str, Any]:
    record = {
        "candidate_name": candidate_name,
        "decision": decision,
        "group": group or "",
        "comment": comment,
        "actor": actor,
        "timestamp": now_iso(),
    }
    append_jsonl(DECISION_LOG, record)
    return record


# --------------------------------------------------------------------------- #
# Request-Modelle (Modul-Ebene: FastAPI löst die Annotationen sonst nicht auf)
# --------------------------------------------------------------------------- #
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    class RunRequest(BaseModel):
        region: str | None = Field(default=None, description="z. B. EU, USA, TR (nur Regulatory)")
        dry_run: bool = False
        wait: bool = Field(default=False, description="true = synchron warten (kann Minuten dauern)")
        source_url: str | None = Field(default=None, description="zusätzliche Quelle als URL")
        limit_sources: int | None = Field(default=None, ge=1, description="max. Anzahl Quellen")

    class DeltaRequest(BaseModel):
        old: str
        new: str
        key: str = "signal_id"
        tracked: list[str] | None = None

    class DecisionRequest(BaseModel):
        candidate_name: str
        decision: str = Field(pattern="^(confirm|reject|regroup)$")
        group: str | None = None
        comment: str = ""
        actor: str = ""

    class AskRequest(BaseModel):
        question: str
        scope: str = "all"
        k_signals: int = 5
        k_players: int = 3
        k_candidates: int = 2

    FASTAPI_AVAILABLE = True
except ImportError:  # CLI-Betrieb ohne FastAPI bleibt möglich
    FastAPI = HTTPException = CORSMiddleware = BaseModel = Field = None  # type: ignore[assignment]
    FASTAPI_AVAILABLE = False


# --------------------------------------------------------------------------- #
# FastAPI-App
# --------------------------------------------------------------------------- #
def create_app():
    if not FASTAPI_AVAILABLE:
        raise SystemExit(
            "FastAPI fehlt. Installation: pip install fastapi \"uvicorn[standard]\"\n"
            "Die CLI-Befehle (run, status, rag) funktionieren auch ohne FastAPI."
        )

    app = FastAPI(title="EcoSense Agents API", version="1.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/")
    def root() -> dict[str, Any]:
        return {
            "service": "EcoSense Agents API",
            "version": "1.1.0",
            "docs": "/docs",
            "health": "/api/health",
            "endpoints": [
                "/api/health", "/api/export", "/api/agents", "/api/agents/{agent}/run", "/api/agents/runs",
                "/api/signals", "/api/players/candidates", "/api/factchecks",
                "/api/regulatory/frameworks", "/api/snapshots", "/api/delta/compute", "/api/rag/ask",
            ],
        }

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": LLM_MODEL,
            "backend": os.getenv("ECOSENSE_LLM_BACKEND", "transformers"),
            "data_dir": str(CURATED_DIR),
            "sources_dir": str(SOURCES_DIR),
            "sources_found": len(list(SOURCES_DIR.glob("*"))) if SOURCES_DIR.is_dir() else 0,
            "agents": {k: v["file"].is_file() for k, v in AGENT_SPECS.items()},
        }

    @app.get("/api/agents")
    def agents() -> dict[str, Any]:
        return run_status()

    @app.get("/api/export")
    def export() -> dict[str, Any]:
        """Alles, was die Web-App braucht, in einem Aufruf.

        Gleiche Struktur wie die Datei aus web_export.py — die UI kann zuerst
        hier fragen und bei Fehler dieselbe Datei statisch laden.
        """
        try:
            import web_export
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=f"web_export.py fehlt: {exc}") from exc
        try:
            return web_export.build_bundle(CURATED_DIR, STORAGE_DIR, model=LLM_MODEL)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Export fehlgeschlagen: {exc}") from exc

    @app.post("/api/agents/{agent}/run")
    def run(agent: str, payload: RunRequest | None = None) -> dict[str, Any]:
        if agent not in AGENT_SPECS:
            raise HTTPException(status_code=404, detail=f"Unbekannter Agent '{agent}'")
        if not AGENT_SPECS[agent]["file"].is_file():
            raise HTTPException(status_code=409, detail=f"Agent-Datei fehlt: {AGENT_SPECS[agent]['file'].name}")
        payload = payload or RunRequest()
        if payload.wait:
            return execute_agent(
                agent,
                region=payload.region,
                dry_run=payload.dry_run,
                source_url=payload.source_url,
                limit_sources=payload.limit_sources,
            )
        return start_agent_run(
            agent,
            region=payload.region,
            dry_run=payload.dry_run,
            source_url=payload.source_url,
            limit_sources=payload.limit_sources,
        )

    @app.get("/api/agents/runs")
    def runs(agent: str | None = None, limit: int = 20) -> dict[str, Any]:
        with _lock:
            memory_runs = list(_runs.values())
        records = read_jsonl(RUN_LOG) + memory_runs
        if agent:
            records = [r for r in records if r.get("agent") == agent]
        records.sort(key=lambda r: r.get("started_at") or "")
        return {"runs": records[-limit:][::-1]}

    @app.get("/api/agents/runs/{run_id}")
    def run_detail(run_id: str) -> dict[str, Any]:
        with _lock:
            record = _runs.get(run_id)
        if record:
            return record
        for record in read_jsonl(RUN_LOG):
            if record.get("run_id") == run_id:
                return record
        raise HTTPException(status_code=404, detail="Run nicht gefunden")

    @app.get("/api/signals")
    def signals() -> dict[str, Any]:
        rows = signal_rows()
        return {"count": len(rows), "signals": rows}

    @app.get("/api/players/candidates")
    def candidates(status: str | None = None) -> dict[str, Any]:
        rows = candidate_rows()
        if status:
            rows = [r for r in rows if r["status"] == status]
        return {"count": len(rows), "open": len(open_candidates()), "candidates": rows}

    @app.post("/api/players/candidates/decision")
    def decide(payload: DecisionRequest) -> dict[str, Any]:
        names = {c["candidate_name"].lower() for c in candidate_rows()}
        if payload.candidate_name.lower() not in names:
            raise HTTPException(status_code=404, detail="Kandidat nicht gefunden")
        if payload.decision == "regroup" and not payload.group:
            raise HTTPException(status_code=422, detail="Für 'regroup' wird eine Gruppe benötigt")
        record = record_decision(
            payload.candidate_name,
            payload.decision,
            group=payload.group,
            comment=payload.comment,
            actor=payload.actor,
        )
        return {"decision": record, "open": len(open_candidates())}

    @app.get("/api/agents/{agent}/last-result")
    def last_result(agent: str) -> dict[str, Any]:
        if agent not in AGENT_SPECS:
            raise HTTPException(status_code=404, detail=f"Unbekannter Agent '{agent}'")
        with _lock:
            memory_runs = [r for r in _runs.values() if r.get("agent") == agent]
        records = read_jsonl(RUN_LOG) + memory_runs
        own = [r for r in records if r.get("agent") == agent and r.get("status") == "completed"]
        if not own:
            raise HTTPException(status_code=404, detail="Noch kein erfolgreicher Lauf")
        own.sort(key=lambda r: r.get("started_at") or "")
        return own[-1]

    @app.get("/api/snapshots")
    def snapshots(kind: str = "signals") -> dict[str, Any]:
        files = sorted(SNAPSHOT_DIR.glob(f"{kind}_*.csv"), key=lambda p: p.name) if SNAPSHOT_DIR.is_dir() else []
        return {"kind": kind, "count": len(files), "files": [p.name for p in files]}

    @app.get("/api/delta/latest")
    def delta_latest() -> dict[str, Any]:
        path = DATA_DIR / "delta_latest.csv"
        rows = read_csv_rows(path)
        return {"file": path.name, "count": len(rows), "rows": rows}

    @app.post("/api/delta/compute")
    def delta_compute(payload: DeltaRequest) -> dict[str, Any]:
        try:
            import delta as delta_module
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=f"delta.py nicht verfügbar: {exc}") from exc
        old_path, new_path = Path(payload.old), Path(payload.new)
        for path in (old_path, new_path):
            if not path.is_absolute():
                candidate = PROJECT_DIR / path
                if candidate.is_file():
                    path = candidate
            if not path.is_file():
                raise HTTPException(status_code=404, detail=f"Datei nicht gefunden: {path}")
        try:
            result = delta_module.compute_delta(old_path, new_path, key=payload.key, tracked=payload.tracked)
        except delta_module.DeltaError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"summary": result["summary"], "rows": result["rows"]}

    @app.get("/api/regulatory/frameworks")
    def frameworks(region: str | None = None) -> dict[str, Any]:
        rows = read_csv_rows(DATA_DIR / "regulatory" / "frameworks.csv")
        if region:
            rows = [r for r in rows if r.get("region") == region]
        return {"count": len(rows), "frameworks": rows}

    @app.get("/api/factchecks")
    def factchecks(status: str | None = None) -> dict[str, Any]:
        rows = read_csv_rows(DATA_DIR / "faktenchecks.csv")
        if status:
            rows = [r for r in rows if r.get("status") == status]
        return {"count": len(rows), "open": sum(1 for r in rows if r.get("status", "offen") in {"", "offen"}), "factchecks": rows}

    @app.post("/api/rag/ask")
    def ask(payload: AskRequest) -> dict[str, Any]:
        try:
            import rag_pipeline
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"rag_pipeline nicht verfügbar: {exc}") from exc
        indexes = rag_pipeline.build_or_load_indexes(
            {
                "signal": CURATED_DIR / "signals.csv",
                "player": CURATED_DIR / "players.csv",
                "candidate": CURATED_DIR / "discovered_players_candidates.csv",
            },
            embedding_model=rag_pipeline.DEFAULT_EMBEDDING_MODEL,
            index_dir=DATA_DIR / ".chroma_cache",
        )
        text = rag_pipeline.answer(
            payload.question,
            indexes,
            scope=payload.scope,
            k_signals=payload.k_signals,
            k_players=payload.k_players,
            k_candidates=payload.k_candidates,
        )
        return {"answer": text}

    return app


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_run(args: argparse.Namespace) -> int:
    targets = list(AGENT_SPECS) if args.agent == "all" else [args.agent]
    exit_code = 0
    for agent in targets:
        if not AGENT_SPECS[agent]["file"].is_file():
            print(f"[main] {agent}: Datei fehlt -> {AGENT_SPECS[agent]['file']}", file=sys.stderr)
            exit_code = 1
            continue
        print(f"[main] Starte {AGENT_SPECS[agent]['label']} (Modell: {LLM_MODEL}) ...")
        record = execute_agent(
            agent,
            region=args.region,
            dry_run=args.dry_run,
            source_url=args.source_url,
            limit_sources=args.limit_sources,
        )
        print(json.dumps(record, ensure_ascii=False, indent=2))
        if record["status"] != "completed":
            exit_code = 1
    return exit_code


def cmd_status(_: argparse.Namespace) -> int:
    print(json.dumps(run_status(), ensure_ascii=False, indent=2))
    return 0


def cmd_delta(args: argparse.Namespace) -> int:
    try:
        import delta as delta_module
    except ImportError as exc:
        print(f"[main] delta.py nicht verfügbar: {exc}", file=sys.stderr)
        return 1
    try:
        result = delta_module.compute_delta(args.old, args.new, key=args.key)
    except delta_module.DeltaError as exc:
        print(f"[main] {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


def cmd_rag(args: argparse.Namespace) -> int:
    import rag_pipeline

    indexes = rag_pipeline.build_or_load_indexes(
        {
            "signal": CURATED_DIR / "signals.csv",
            "player": CURATED_DIR / "players.csv",
            "candidate": CURATED_DIR / "discovered_players_candidates.csv",
        },
        embedding_model=args.embedding_model,
        index_dir=DATA_DIR / ".chroma_cache",
        rebuild=args.rebuild_index,
    )
    print(rag_pipeline.answer(args.question, indexes, scope=args.scope))
    return 0


def resolve_bind(host: str | None, port: int | None) -> tuple[str, int]:
    """Bind-Adresse bestimmen.

    Lokal: 127.0.0.1:8000. Auf einem Host, der PORT setzt (Render, Railway, Fly …):
    0.0.0.0 und genau dieser Port — sonst findet der Proxy den Dienst nicht.
    """
    env_port = os.getenv("PORT")
    env_host = os.getenv("HOST")
    resolved_host = host or env_host or ("0.0.0.0" if env_port else "127.0.0.1")
    resolved_port = port or int(env_port or 8000)
    return resolved_host, resolved_port


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    host, port = resolve_bind(args.host, args.port)
    print(f"[main] EcoSense API auf http://{host}:{port} (Modell: {LLM_MODEL})")
    print(f"[main] Daten: {CURATED_DIR}")
    print(f"[main] Quellen: {SOURCES_DIR} | LLM-Backend: {os.getenv('ECOSENSE_LLM_BACKEND', 'transformers')}")
    print(f"[main] CORS erlaubt: {', '.join(CORS_ORIGINS)}")
    for key, spec in AGENT_SPECS.items():
        state = "gefunden" if spec["file"].is_file() else "FEHLT"
        print(f"[main] Agent {key:9s}: {spec['file'].name} ({state})")
    uvicorn.run(create_app(), host=host, port=port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EcoSense Agents: CLI + API")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="HTTP-API starten (Standard)")
    serve.add_argument("--host", default=None, help="Standard: 127.0.0.1, mit PORT gesetzt: 0.0.0.0")
    serve.add_argument("--port", type=int, default=None, help="Standard: $PORT oder 8000")
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(func=cmd_serve)

    run = sub.add_parser("run", help="Agent(en) einmal ausführen")
    run.add_argument("--agent", choices=("all", *AGENT_SPECS), default="all")
    run.add_argument("--region", choices=("EU", "USA", "TR"), default=None)
    run.add_argument("--source-url", help="zusätzliche Quelle als URL")
    run.add_argument("--limit-sources", type=int)
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(func=cmd_run)

    status = sub.add_parser("status", help="Letzten Lauf je Agent anzeigen")
    status.set_defaults(func=cmd_status)

    delta_cmd = sub.add_parser("delta", help="Zwei CSV-Snapshots vergleichen")
    delta_cmd.add_argument("old")
    delta_cmd.add_argument("new")
    delta_cmd.add_argument("--key", default="signal_id")
    delta_cmd.set_defaults(func=cmd_delta)

    rag = sub.add_parser("rag", help="Frage an rag_pipeline.py")
    rag.add_argument("--question", required=True)
    rag.add_argument("--scope", choices=("all", "signal", "player", "candidate"), default="all")
    rag.add_argument("--embedding-model", default="BAAI/bge-m3")
    rag.add_argument("--rebuild-index", action="store_true")
    rag.set_defaults(func=cmd_rag)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not getattr(args, "command", None):
        args = parser.parse_args(["serve"])
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
