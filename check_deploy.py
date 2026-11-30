"""Prüft eine laufende EcoSense-API gegen die Erwartungen des Lovable-Frontends.

Nur Standardbibliothek, läuft also auf jedem Windows-Rechner ohne Installation:

    python check_deploy.py
    python check_deploy.py https://ecosense-agents.onrender.com
    python check_deploy.py https://ecosense-agents.onrender.com --origin https://preview--ecosense.lovable.app
    python check_deploy.py --run            # startet zusätzlich einen Dry-Run des Ecosystem-Agenten

Exit-Code 0 = alles grün, 1 = mindestens ein Fehler.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

DEFAULT_BASE = "https://ecosense-agents.onrender.com"

ok_count = 0
fail_count = 0
hints: list[str] = []


def say(status: str, label: str, detail: str = "") -> None:
    global ok_count, fail_count
    if status == "OK":
        ok_count += 1
    elif status == "FEHLER":
        fail_count += 1
    line = f"[{status:6s}] {label}"
    if detail:
        line += f" — {detail}"
    print(line)


def call(base: str, path: str, *, method: str = "GET", body: dict | None = None,
         origin: str | None = None, extra_headers: dict | None = None,
         timeout: int = 90) -> tuple[int, dict | str, dict]:
    """Gibt (status, geparster Body, Header) zurück; (0, Fehlertext, {}) bei Netzproblemen."""
    url = base.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if origin:
        headers["Origin"] = origin
    if extra_headers:
        headers.update(extra_headers)
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            try:
                payload: dict | str = json.loads(raw)
            except json.JSONDecodeError:
                payload = raw[:300]
            return response.status, payload, dict(response.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = raw[:300]
        return exc.code, payload, dict(exc.headers or {})
    except urllib.error.URLError as exc:
        return 0, f"{exc.reason}", {}
    except TimeoutError:
        return 0, "Timeout", {}


def check_root(base: str) -> None:
    status, body, _ = call(base, "/")
    if status == 200 and isinstance(body, dict) and body.get("service"):
        say("OK", "GET /", f"{body.get('service')} v{body.get('version')}")
    elif status == 404:
        say("FEHLER", "GET /", "404 — alte main.py ohne Root-Endpunkt (v3 nötig)")
        hints.append("main.py auf Version 3 aktualisieren und neu deployen.")
    elif status == 0:
        say("FEHLER", "GET /", f"nicht erreichbar: {body}")
        hints.append("Dienst läuft nicht oder Render baut noch. Logs im Render-Dashboard prüfen.")
    else:
        say("FEHLER", "GET /", f"HTTP {status}: {str(body)[:120]}")


def check_health(base: str) -> None:
    status, body, _ = call(base, "/api/health")
    if status != 200 or not isinstance(body, dict):
        say("FEHLER", "GET /api/health", f"HTTP {status}: {str(body)[:120]}")
        hints.append("Health Check im Render-Dashboard auf /api/health setzen.")
        return
    say("OK", "GET /api/health", f"Modell {body.get('model')}, Backend {body.get('backend')}")
    if body.get("backend") == "transformers":
        hints.append(
            "Backend ist 'transformers' — auf Render sprengt Qwen3-8B den Speicher. "
            "ECOSENSE_LLM_BACKEND=openai + ECOSENSE_LLM_BASE_URL setzen."
        )
    agents = body.get("agents") or {}
    missing = [name for name, present in agents.items() if not present]
    if missing:
        say("FEHLER", "Agent-Dateien", f"fehlen: {', '.join(missing)}")
        hints.append("agents/ mit common.py und beiden Agenten ins Repo committen.")
    else:
        say("OK", "Agent-Dateien", ", ".join(agents))
    if not body.get("sources_found"):
        hints.append("sources/ ist leer — Agenten laufen, extrahieren aber nichts.")


def check_agents(base: str) -> None:
    status, body, _ = call(base, "/api/agents")
    if status != 200 or not isinstance(body, dict):
        say("FEHLER", "GET /api/agents", f"HTTP {status}: {str(body)[:120]}")
        return
    for key, info in (body.get("agents") or {}).items():
        last = info.get("last_run") or {}
        cards = last.get("cards") or {}
        detail = f"{info.get('status')}, {info.get('run_count', 0)} Läufe"
        if last:
            detail += f", letzter: {last.get('status')}"
        say("OK" if info.get("available") else "FEHLER", f"Agent {key}", detail)
        if cards.get("hinweise"):
            for hint in cards["hinweise"][:2]:
                print(f"           Hinweis: {hint[:140]}")
    say("OK", "Offene Player-Vorschläge", str(body.get("open_candidates")))


def check_data(base: str) -> None:
    for path, label, key in (
        ("/api/signals", "Signal Cards", "signals"),
        ("/api/players/candidates", "Player-Vorschläge", "candidates"),
        ("/api/regulatory/frameworks", "Rahmenwerke", "frameworks"),
        ("/api/factchecks", "Faktenchecks", "factchecks"),
    ):
        status, body, _ = call(base, path)
        if status == 200 and isinstance(body, dict):
            say("OK", f"GET {path}", f"{body.get('count', 0)} Einträge ({key})")
            if body.get("count", 0) == 0:
                hints.append(f"{path} liefert 0 Einträge — Render-Dateisystem ist flüchtig, "
                             "Daten gehen bei jedem Deploy verloren (Render Disk nutzen).")
        else:
            say("FEHLER", f"GET {path}", f"HTTP {status}: {str(body)[:120]}")


def check_cors(base: str, origin: str | None) -> None:
    if not origin:
        say("SKIP", "CORS-Preflight", "kein --origin übergeben")
        return
    # CORS-Preflight nur mit Access-Control-Request-Method (sonst antwortet der Router mit 405)
    status, _, headers = call(
        base, "/api/agents", method="OPTIONS", origin=origin,
        extra_headers={"Access-Control-Request-Method": "GET"},
    )
    allowed = headers.get("access-control-allow-origin") or headers.get("Access-Control-Allow-Origin")
    if status in (200, 204) and allowed in (origin, "*"):
        say("OK", "CORS-Preflight", f"{origin} -> {allowed}")
    elif status in (200, 204):
        say("FEHLER", "CORS-Preflight", f"Origin {origin} wird nicht erlaubt (Header fehlt)")
        hints.append(f"ECOSENSE_CORS_ORIGINS auf Render um {origin} ergänzen und neu deployen.")
    elif status == 400:
        say("FEHLER", "CORS-Preflight", f"Origin {origin} wird von der API abgelehnt (400)")
        hints.append(f"ECOSENSE_CORS_ORIGINS auf Render um {origin} ergänzen und neu deployen.")
    else:
        say("FEHLER", "CORS-Preflight", f"HTTP {status}: {str(headers)[:120]}")


def check_run(base: str) -> None:
    print("\nStarte Dry-Run des Ecosystem-Agenten (kann beim ersten Aufruf 60 s dauern) ...")
    status, body, _ = call(base, "/api/agents/ecosystem/run", method="POST",
                           body={"dry_run": True, "wait": True}, timeout=600)
    if status != 200 or not isinstance(body, dict):
        say("FEHLER", "POST /api/agents/ecosystem/run", f"HTTP {status}: {str(body)[:200]}")
        return
    if body.get("status") == "completed":
        cards = body.get("cards") or {}
        say("OK", "Dry-Run Ecosystem", f"neue Signale {cards.get('neue_signale', 0)}, "
                                      f"offene Vorschläge {cards.get('vorgeschlagene_player', 0)}")
        for hint in (cards.get("hinweise") or [])[:3]:
            print(f"           Hinweis: {hint[:160]}")
    else:
        say("FEHLER", "Dry-Run Ecosystem", f"Status {body.get('status')}")
        error = str(body.get("error") or "")
        print(f"           Fehler: {error[:300]}")
        if "transformers/torch" in error or "LLM nicht erreichbar" in error:
            hints.append("LLM-Backend auf Render prüfen: ECOSENSE_LLM_BACKEND=openai und "
                         "ECOSENSE_LLM_BASE_URL auf einen erreichbaren Host.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EcoSense-API gegen das Lovable-Frontend prüfen")
    parser.add_argument("base", nargs="?", default=DEFAULT_BASE, help=f"API-Basis-URL (Standard: {DEFAULT_BASE})")
    parser.add_argument("--origin", help="Lovable-Origin für den CORS-Test")
    parser.add_argument("--run", action="store_true", help="Dry-Run eines Agenten auslösen")
    args = parser.parse_args(argv)

    print(f"Prüfe {args.base}\n" + "-" * 60)
    started = time.time()

    check_root(args.base)
    check_health(args.base)
    check_agents(args.base)
    check_data(args.base)
    check_cors(args.base, args.origin)
    if args.run:
        check_run(args.base)

    print("-" * 60)
    print(f"{ok_count} OK, {fail_count} Fehler, {time.time() - started:.1f}s")
    if hints:
        print("\nWas zu tun ist:")
        for hint in dict.fromkeys(hints):
            print(f"  - {hint}")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
