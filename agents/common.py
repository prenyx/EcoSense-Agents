"""Gemeinsame Bausteine der EcoSense-Agenten.

Enthält: Pfade/Konfiguration, CSV-I/O (Trennzeichen, atomar, spaltenerhaltend),
stabile IDs, Merge-Logik mit Schutz menschlicher Entscheidungen, Quellen-Lesen,
LLM-Aufruf (Qwen3-8B lokal über transformers oder über eine OpenAI-kompatible
Schnittstelle wie Ollama/vLLM) und JSON-Validierung.

Wird von ecosystem_actors_agent.py und regulatory_agent.py importiert.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

# --------------------------------------------------------------------------- #
# Pfade und Konfiguration
# --------------------------------------------------------------------------- #
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("ECOSENSE_DATA_DIR", PROJECT_DIR / "data")).resolve()
CURATED_DIR = DATA_DIR / "curated_players"
REGULATORY_DIR = DATA_DIR / "regulatory"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
SOURCES_DIR = Path(os.getenv("ECOSENSE_SOURCES_DIR", PROJECT_DIR / "sources")).resolve()
STORAGE_DIR = Path(os.getenv("ECOSENSE_STORAGE_DIR", PROJECT_DIR / "storage")).resolve()

SIGNALS_CSV = CURATED_DIR / "signals.csv"
PLAYERS_CSV = CURATED_DIR / "players.csv"
CANDIDATES_CSV = CURATED_DIR / "discovered_players_candidates.csv"
FRAMEWORKS_CSV = REGULATORY_DIR / "frameworks.csv"
FACTCHECKS_CSV = DATA_DIR / "faktenchecks.csv"

LLM_MODEL = os.getenv("ECOSENSE_LLM_MODEL", "Qwen/Qwen3-8B")
LLM_BACKEND = os.getenv("ECOSENSE_LLM_BACKEND", "transformers").strip().lower()
LLM_BASE_URL = os.getenv("ECOSENSE_LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
LLM_API_KEY = os.getenv("ECOSENSE_LLM_API_KEY", "")
LLM_TIMEOUT = int(os.getenv("ECOSENSE_LLM_TIMEOUT", "300"))

# --------------------------------------------------------------------------- #
# Vokabulare (bewusst als Konstanten: das Frontend filtert auf genau diese Werte)
# --------------------------------------------------------------------------- #
PLAYER_GROUPS = (
    "Adhesive manufacturers",
    "Adhesive application device manufacturers",
    "Packaging producers",
    "End users & brand owners",
    "Research & academia",
    "Alternative joining technologies",
    "Packaging machinery OEMs",
    "Startups / VC",
)
REGIONS = ("EU", "USA Nord", "Türkei", "Global")
SIGNAL_CATEGORIES = ("Food", "Beverage", "Consumer Goods", "Logistics", "Automotive", "Sonstige")
PESTEL = ("Political", "Economic", "Social", "Technological", "Environmental", "Legal")
DIRECTIONS = ("steigend", "fallend", "neutral")
SIGNAL_STATUS = ("Neu-Inbox", "Mapped", "Forwarded")
APPROVAL_VALUES = ("Ja", "Nein", "offen")

# --------------------------------------------------------------------------- #
# Spaltenschemata (kanonische Reihenfolge; bestehende Zusatzspalten bleiben erhalten)
# --------------------------------------------------------------------------- #
SIGNAL_COLUMNS = [
    "signal_id", "title", "summary", "quote", "source_url", "source_name", "published_at",
    "player_id", "player_name", "player_group", "signal_region", "signal_category",
    "pestel", "trend_code", "adhesive_direction", "relevance_score", "status",
    "approval_status", "agent", "evidence_verified", "fingerprint",
    "created_at", "updated_at",
]
PLAYER_COLUMNS = [
    "player_id", "player_name", "player_group", "hq", "region", "official_website",
    "signal_count", "Freigabe_Robatech (Ja/Nein)", "source_url", "updated_at",
]
CANDIDATE_COLUMNS = [
    "candidate_name", "group", "hq", "reason", "source_url", "evidence", "date",
    "suggested_by", "approval_status",
]
FRAMEWORK_COLUMNS = [
    "framework_id", "name", "region", "status", "key_dates", "source_url",
    "last_checked", "approval_status", "agent", "updated_at",
]
FACTCHECK_COLUMNS = [
    "factcheck_id", "topic", "question", "region", "status", "source_url",
    "found_at", "agent", "note",
]

# Felder, die ein Agent nie überschreibt: menschliche Entscheidungen.
LOCKED_FIELDS = frozenset(
    {
        "approval_status",
        "freigabe_robatech (ja/nein)",
        "status",
        "decision",
        "comment",
        "mapped",
        "forwarded",
        "decided_by",
        "decided_at",
    }
)

# Felder, die delta.py standardmäßig nicht als inhaltliche Änderung zählt.
DELTA_IGNORED = frozenset(
    {"created_at", "updated_at", "fingerprint", "last_checked", "found_at", "evidence_verified"}
)


class AgentError(RuntimeError):
    """Fehler, der dem Nutzer verständlich angezeigt werden soll."""


# --------------------------------------------------------------------------- #
# Zeit
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def today_str() -> str:
    return date.today().isoformat()


# --------------------------------------------------------------------------- #
# CSV-I/O
# --------------------------------------------------------------------------- #
def detect_delimiter(path: Path) -> str:
    """Erkennt ';' vs. ',' an der Kopfzeile (players.csv nutzt ';')."""
    if not path.is_file():
        return ","
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
    return ";" if header.count(";") > header.count(",") else ","


def read_rows(path: Path) -> list[dict[str, str]]:
    """Liest eine CSV robust: BOM, Trennzeichen, leere Zeilen, fehlende Spalten."""
    if not path.is_file():
        return []
    delimiter = detect_delimiter(path)
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames:
            return []
        for raw in reader:
            row = {(k or "").strip(): (v or "").strip() for k, v in raw.items() if k}
            if any(row.values()):
                rows.append(row)
    return rows


def read_header(path: Path) -> list[str]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = stream.readline().strip()
    delimiter = detect_delimiter(path)
    return [part.strip() for part in header.split(delimiter) if part.strip()]


def write_rows(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> Path:
    """Schreibt atomar (tmp + replace), behält bestehende Spalten und das Trennzeichen."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = list(columns or [])
    for existing in read_header(path):
        if existing not in fieldnames:
            fieldnames.append(existing)
    for row in rows:
        for key in row:
            if key and key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        raise AgentError(f"Keine Spalten zum Schreiben für {path}")

    delimiter = detect_delimiter(path) if path.is_file() else ","
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter=delimiter, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _as_cell(row.get(key, "")) for key in fieldnames})
    os.replace(tmp, path)
    return path


def _as_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Ja" if value else "Nein"
    if isinstance(value, (list, tuple)):
        return " | ".join(str(v) for v in value)
    return str(value).strip()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# IDs und Textnormalisierung
# --------------------------------------------------------------------------- #
def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "")
    value = re.sub(r"\s+", " ", value).strip().lower()
    return value


def slug(value: str, fallback: str = "unbenannt") -> str:
    text = unicodedata.normalize("NFKD", value or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text or fallback


def stable_id(prefix: str, *parts: str, length: int = 8) -> str:
    """Stabile ID aus Inhalt: gleiche Quelle + gleicher Beleg ergibt gleiche ID.

    Nur so kann delta.py 'neu' von 'geändert' unterscheiden, statt bei jedem
    Lauf alles als neu zu melden.
    """
    basis = "|".join(normalize_text(str(part)) for part in parts if part)
    digest = hashlib.sha1(basis.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}-{digest}"


# --------------------------------------------------------------------------- #
# Merge mit Schutz menschlicher Entscheidungen
# --------------------------------------------------------------------------- #
def upsert_rows(
    existing: Sequence[dict[str, str]],
    incoming: Sequence[dict[str, Any]],
    key: str,
    *,
    locked: Iterable[str] = LOCKED_FIELDS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aktualisiert bestehende Zeilen, hängt neue an, löscht nichts.

    - Felder in `locked` werden nie überschrieben (Freigabe, Status, Kommentar).
    - Leere Werte aus dem Agenten überschreiben vorhandene Werte nicht.
    - Rückgabe: (Zeilen in ursprünglicher Reihenfolge, Statistik für das Frontend).
    """
    locked_lower = {field.lower() for field in locked}
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in existing:
        row_key = (row.get(key) or "").strip()
        if not row_key:
            continue
        if row_key not in merged:
            order.append(row_key)
        merged[row_key] = dict(row)

    stats: dict[str, Any] = {"neu": 0, "geaendert": 0, "unveraendert": 0, "gesamt": 0,
                             "neu_keys": [], "geaendert_keys": []}
    stamp = now_iso()

    for row in incoming:
        row_key = str(row.get(key) or "").strip()
        if not row_key:
            continue
        incoming_values = {
            field: _as_cell(value)
            for field, value in row.items()
            if field and field != key and _as_cell(value) != ""
        }
        stats["gesamt"] += 1

        if row_key not in merged:
            new_row: dict[str, Any] = {key: row_key, **incoming_values}
            new_row.setdefault("created_at", stamp)
            new_row["updated_at"] = stamp
            merged[row_key] = new_row
            order.append(row_key)
            stats["neu"] += 1
            stats["neu_keys"].append(row_key)
            continue

        current = merged[row_key]
        changed: list[str] = []
        for field, value in incoming_values.items():
            if field.lower() in locked_lower:
                continue
            if _as_cell(current.get(field, "")) != value:
                current[field] = value
                changed.append(field)
        current["updated_at"] = stamp
        if changed:
            stats["geaendert"] += 1
            stats["geaendert_keys"].append(row_key)
            current["_changed_fields"] = changed
        else:
            stats["unveraendert"] += 1

    return [merged[row_key] for row_key in order], stats


# --------------------------------------------------------------------------- #
# Quellen lesen
# --------------------------------------------------------------------------- #
SOURCE_SUFFIXES = {".txt", ".md", ".markdown", ".html", ".htm", ".csv"}


def strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    return re.sub(r"[ \t]+", " ", text)


def load_sources(
    directory: Path | None = None,
    *,
    max_files: int = 25,
    max_chars: int = 12000,
    patterns: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Liest Textquellen aus sources/ (oder einem übergebenen Ordner)."""
    base = Path(directory) if directory else SOURCES_DIR
    if not base.is_dir():
        return []
    files = sorted(
        (p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in SOURCE_SUFFIXES),
        key=lambda p: p.name,
    )
    if patterns:
        lowered = [p.lower() for p in patterns]
        files = [p for p in files if any(token in p.name.lower() for token in lowered)]
    sources: list[dict[str, str]] = []
    for path in files[:max_files]:
        try:
            raw = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            raise AgentError(f"Quelle nicht lesbar: {path} ({exc})") from exc
        if path.suffix.lower() in {".html", ".htm"}:
            raw = strip_html(raw)
        text = raw.strip()[:max_chars]
        if text:
            sources.append({"name": path.name, "path": str(path), "text": text})
    return sources


def fetch_url(url: str, *, max_chars: int = 12000, timeout: int = 30) -> dict[str, str]:
    """Holt eine URL als Textquelle (ohne Zusatzpaket, nur Standardbibliothek)."""
    request = urllib.request.Request(url, headers={"User-Agent": "EcoSenseAgents/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            raw = response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise AgentError(f"Quelle nicht abrufbar: {url} ({exc})") from exc
    text = strip_html(raw) if "<html" in raw[:2000].lower() else raw
    return {"name": url, "path": url, "text": re.sub(r"\n{3,}", "\n\n", text).strip()[:max_chars]}


# --------------------------------------------------------------------------- #
# LLM-Aufruf
# --------------------------------------------------------------------------- #
_model_cache: dict[str, Any] = {}


def generate(system: str, user: str, *, max_new_tokens: int = 1200, temperature: float = 0.0) -> str:
    """Ein LLM-Aufruf. Backend über ECOSENSE_LLM_BACKEND wählen."""
    if LLM_BACKEND in {"openai", "ollama", "vllm", "lmstudio"}:
        return _generate_openai(system, user, max_new_tokens, temperature)
    if LLM_BACKEND in {"transformers", "local", "hf"}:
        return _generate_transformers(system, user, max_new_tokens, temperature)
    raise AgentError(
        f"Unbekanntes ECOSENSE_LLM_BACKEND '{LLM_BACKEND}'. "
        "Erlaubt: transformers (lokal) oder openai (Ollama/vLLM/OpenAI-kompatibel)."
    )


def _generate_openai(system: str, user: str, max_new_tokens: int, temperature: float) -> str:
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_new_tokens,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    request = urllib.request.Request(
        f"{LLM_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=LLM_TIMEOUT) as response:  # noqa: S310
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise AgentError(f"LLM-Server antwortete {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise AgentError(
            f"LLM nicht erreichbar unter {LLM_BASE_URL} ({exc}). "
            "Läuft Ollama/vLLM? Sonst ECOSENSE_LLM_BACKEND=transformers setzen."
        ) from exc
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise AgentError(f"Unerwartete LLM-Antwort: {str(body)[:300]}") from exc


def _generate_transformers(system: str, user: str, max_new_tokens: int, temperature: float) -> str:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise AgentError(
            "transformers/torch fehlen. Installation: pip install transformers accelerate torch"
        ) from exc

    if LLM_MODEL not in _model_cache:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[agent] Lade {LLM_MODEL} auf {device} ...", file=sys.stderr)
        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
        dtype = torch.float16 if device == "cuda" else torch.float32
        kwargs = {"device_map": "auto" if device == "cuda" else "cpu"}
        try:  # transformers >= 4.56: dtype=, ältere Versionen: torch_dtype=
            model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, dtype=dtype, **kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, torch_dtype=dtype, **kwargs)
        model.eval()
        _model_cache[LLM_MODEL] = (tokenizer, model)

    tokenizer, model = _model_cache[LLM_MODEL]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature or None,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[-1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    return text


def parse_json(text: str) -> Any:
    """Holt das erste gültige JSON-Objekt/Array aus einer Modellantwort."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        while start != -1:
            depth = 0
            for index in range(start, len(cleaned)):
                char = cleaned[index]
                if char == opener:
                    depth += 1
                elif char == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(cleaned[start:index + 1])
                        except json.JSONDecodeError:
                            break
            start = cleaned.find(opener, start + 1)
    raise AgentError(f"Modellantwort ist kein gültiges JSON: {text[:400]}")


def generate_json(system: str, user: str, *, max_new_tokens: int = 1200, temperature: float = 0.0) -> Any:
    return parse_json(generate(system, user, max_new_tokens=max_new_tokens, temperature=temperature))


# --------------------------------------------------------------------------- #
# Feldvalidierung
# --------------------------------------------------------------------------- #
def clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        number = int(float(str(value).replace(",", ".")))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def pick_enum(value: Any, allowed: Sequence[str], default: str) -> str:
    text = str(value or "").strip()
    if text in allowed:
        return text
    lowered = {option.lower(): option for option in allowed}
    return lowered.get(text.lower(), default)


def clean_text(value: Any, limit: int = 2000) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def evidence_in_source(quote: str, source_text: str) -> bool:
    """Prüft, ob der Beleg wörtlich in der Quelle steht (gegen erfundene Zitate)."""
    quote_norm = normalize_text(quote)
    if len(quote_norm) < 12:
        return False
    return quote_norm in normalize_text(source_text)


# --------------------------------------------------------------------------- #
# Snapshots für delta.py
# --------------------------------------------------------------------------- #
def write_snapshot(kind: str, rows: Sequence[dict[str, Any]], columns: Sequence[str], *, stamp: str | None = None) -> Path:
    """Schreibt einen Snapshot pro Lauf (Datum + Uhrzeit), damit auch mehrere Läufe
    am selben Tag vergleichbar bleiben. Sortierbar nach Dateiname."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    base = f"{kind}_{stamp or today_str()}_{datetime.now().strftime('%H%M%S')}"
    path = SNAPSHOT_DIR / f"{base}.csv"
    counter = 2
    while path.exists():
        path = SNAPSHOT_DIR / f"{base}_{counter}.csv"
        counter += 1
    return write_rows(path, rows, columns)


def latest_snapshot(kind: str, *, before: Path | None = None) -> Path | None:
    """Neuester Snapshot eines Typs, optional der vor dem übergebenen Pfad."""
    if not SNAPSHOT_DIR.is_dir():
        return None
    candidates = sorted(SNAPSHOT_DIR.glob(f"{kind}_*.csv"), key=lambda p: p.name)
    if before is not None:
        candidates = [p for p in candidates if p.name < before.name]
    return candidates[-1] if candidates else None


def previous_snapshot(kind: str, current: Path) -> Path | None:
    return latest_snapshot(kind, before=current)
