"""Delta zwischen zwei CSV-Snapshots eines Agentenlaufs (EcoSense Agents).

Aufruf:
    python delta.py data/snapshots/signals_2026-11-23.csv data/snapshots/signals_2026-11-30.csv
    python delta.py alt.csv neu.csv --key player_id --out data/delta_players.csv
    python delta.py alt.csv neu.csv --json --rows

Als Modul (wird von den Agenten und von main.py genutzt):
    from delta import compute_delta
    result = compute_delta("alt.csv", "neu.csv", key="signal_id")
    result["summary"]   # {"neu": 4, "entfallen": 1, "geaendert": 3, "unveraendert": 22, ...}
    result["rows"]      # Liste von dicts
    result["frame"]     # pandas.DataFrame

Was gegenüber der ersten Version anders ist
-------------------------------------------
- Trennzeichen wird pro Datei erkannt (';' bei players.csv, ',' bei signals.csv).
- UTF-8-BOM und Anführungszeichen werden korrekt gelesen; "NA" bleibt der Ländercode
  Namibia und wird nicht als NaN verschluckt (keep_default_na=False).
- Verglichen werden standardmäßig ALLE gemeinsamen Spalten ausser Zeitstempeln und
  technischen Feldern; die Liste lässt sich mit --track/--ignore steuern.
- Doppelte Schlüssel werden erkannt und gemeldet (letzter Eintrag gewinnt) statt still
  falsche Vergleiche zu liefern.
- Werte werden normalisiert: "5" == "5.0", doppelte Leerzeichen und Zeilenumbrüche
  zählen nicht als Änderung.
- Fehlende Spalte, leere Datei oder fehlender Schlüssel geben eine klare Meldung
  statt eines Tracebacks; Rückgabewerte sind auch als Modul nutzbar.
- Ausgabe ist sortiert und enthält zusätzlich, WELCHE Felder sich geändert haben.

Bedeutung der Kategorien
------------------------
neu         Schlüssel ist nur im neuen Lauf
entfallen   Schlüssel ist nur im alten Lauf (heisst: in diesem Lauf nicht gefunden,
            nicht: fachlich gelöscht)
geaendert   gleicher Schlüssel, mindestens ein verglichenes Feld ist anders
unveraendert gleich
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pandas fehlt. Installation: pip install pandas") from exc

DEFAULT_KEY = "signal_id"

# Felder, die keine inhaltliche Änderung sind (Zeitstempel, Technik).
IGNORED_FIELDS = frozenset(
    {
        "created_at", "updated_at", "fingerprint", "last_checked", "found_at",
        "evidence_verified", "run_id",
    }
)

# Zusatzspalten, die im Ergebnis mitgezeigt werden, wenn vorhanden.
LABEL_FIELDS = ("title", "name", "candidate_name", "player_name", "agent", "signal_region", "region", "status")
MAX_DETAILS = 3


class DeltaError(RuntimeError):
    """Fehler mit verständlicher Meldung (kein Traceback für den Nutzer)."""


def detect_delimiter(path: Path) -> str:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
    return ";" if header.count(";") > header.count(",") else ","


def _normalize(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _same(left: str, right: str) -> bool:
    if left == right:
        return True
    try:  # "5" und "5.0" sind dieselbe Zahl
        return float(left.replace(",", ".")) == float(right.replace(",", "."))
    except (TypeError, ValueError):
        return False


def read_csv(path: str | Path, key: str = DEFAULT_KEY) -> "pd.DataFrame":
    file_path = Path(path)
    if not file_path.is_file():
        raise DeltaError(f"Datei nicht gefunden: {file_path}")
    frame = pd.read_csv(
        file_path,
        dtype=str,
        keep_default_na=False,
        sep=detect_delimiter(file_path),
        encoding="utf-8-sig",
        on_bad_lines="skip",
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    if key not in frame.columns:
        raise DeltaError(
            f"Spalte '{key}' fehlt in {file_path.name}. Vorhanden: {', '.join(frame.columns[:12])}"
        )
    normalizer = lambda value: _normalize(value)  # noqa: E731
    try:
        frame = frame.map(normalizer)  # pandas >= 2.1
    except AttributeError:  # ältere pandas-Version
        frame = frame.applymap(normalizer)
    frame = frame[frame[key] != ""]
    return frame


def _dedupe(frame: "pd.DataFrame", key: str) -> tuple["pd.DataFrame", list[str]]:
    duplicates = sorted(set(frame.loc[frame[key].duplicated(), key].tolist()))
    if duplicates:
        frame = frame.drop_duplicates(subset=key, keep="last")
    return frame, duplicates


def compute_delta(
    old_path: str | Path,
    new_path: str | Path,
    *,
    key: str = DEFAULT_KEY,
    tracked: Sequence[str] | None = None,
    ignored: Iterable[str] = IGNORED_FIELDS,
) -> dict[str, Any]:
    """Vergleicht zwei CSV-Dateien über den Schlüssel `key`."""
    old, old_duplicates = _dedupe(read_csv(old_path, key), key)
    new, new_duplicates = _dedupe(read_csv(new_path, key), key)

    ignored_lower = {field.lower() for field in ignored}
    if tracked:
        columns = [c for c in tracked if c in old.columns and c in new.columns]
        missing_tracked = [c for c in tracked if c not in columns]
    else:
        columns = [
            c for c in new.columns
            if c in old.columns and c != key and c.lower() not in ignored_lower
        ]
        missing_tracked = []

    old_index = {row[key]: row for row in old.to_dict("records")}
    new_index = {row[key]: row for row in new.to_dict("records")}

    rows: list[dict[str, Any]] = []
    field_counts: dict[str, int] = {}

    for row_key in sorted(set(new_index) - set(old_index)):
        rows.append({"key": row_key, "delta": "neu", "changed_fields": "", "change_detail": ""})

    for row_key in sorted(set(old_index) - set(new_index)):
        rows.append({"key": row_key, "delta": "entfallen", "changed_fields": "", "change_detail": ""})

    for row_key in sorted(set(old_index) & set(new_index)):
        before, after = old_index[row_key], new_index[row_key]
        changed = [column for column in columns if not _same(before.get(column, ""), after.get(column, ""))]
        details = [
            f"{column}: '{before.get(column, '')[:60]}' -> '{after.get(column, '')[:60]}'"
            for column in changed[:MAX_DETAILS]
        ]
        for column in changed:
            field_counts[column] = field_counts.get(column, 0) + 1
        rows.append(
            {
                "key": row_key,
                "delta": "geaendert" if changed else "unveraendert",
                "changed_fields": ",".join(changed),
                "change_detail": " | ".join(details),
            }
        )

    order = {"neu": 0, "geaendert": 1, "entfallen": 2, "unveraendert": 3}
    rows.sort(key=lambda row: (order.get(row["delta"], 9), row["key"]))

    frame = pd.DataFrame(rows, columns=["key", "delta", "changed_fields", "change_detail"])

    # Beschriftende Spalten aus dem neuesten Stand anhängen (Titel, Agent, Region ...)
    latest = {**old_index, **new_index}
    labels = [column for column in LABEL_FIELDS if column in new.columns or column in old.columns]
    if labels:
        frame = frame.join(
            pd.DataFrame(
                [{"key": row_key, **{column: latest[row_key].get(column, "") for column in labels}} for row_key in latest],
                columns=["key", *labels],
            ).set_index("key"),
            on="key",
        )

    counts = frame["delta"].value_counts().to_dict()
    summary = {
        "key": key,
        "vergleichende_spalten": columns,
        "neu": int(counts.get("neu", 0)),
        "geaendert": int(counts.get("geaendert", 0)),
        "entfallen": int(counts.get("entfallen", 0)),
        "unveraendert": int(counts.get("unveraendert", 0)),
        "gesamt": int(len(frame)),
        "haeufigste_aenderungen": dict(sorted(field_counts.items(), key=lambda item: -item[1])[:8]),
        "doppelte_schluessel": {"alt": old_duplicates, "neu": new_duplicates},
        "nicht_vergleichbar": missing_tracked,
        "alt_datei": str(old_path),
        "neu_datei": str(new_path),
    }
    return {"summary": summary, "rows": frame.to_dict("records"), "frame": frame}


def compute_delta_frame(old_path: str | Path, new_path: str | Path, *, key: str = DEFAULT_KEY) -> "pd.DataFrame":
    """Nur die Tabelle (Verhalten der ersten Version, falls etwas darauf aufbaut)."""
    return compute_delta(old_path, new_path, key=key)["frame"]


def write_result(result: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result["frame"].to_csv(path, index=False, encoding="utf-8-sig")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Delta zwischen zwei CSV-Snapshots")
    parser.add_argument("old", help="ältere CSV")
    parser.add_argument("new", help="neuere CSV")
    parser.add_argument("--key", default=DEFAULT_KEY, help=f"Schlüsselspalte (Standard: {DEFAULT_KEY})")
    parser.add_argument("--track", nargs="*", help="nur diese Spalten vergleichen")
    parser.add_argument("--ignore", nargs="*", default=None, help="diese Spalten ignorieren")
    parser.add_argument("--out", help="Ergebnis-CSV (Standard: data/delta_latest.csv)")
    parser.add_argument("--no-write", action="store_true", help="nichts schreiben")
    parser.add_argument("--rows", action="store_true", help="alle Zeilen ausgeben")
    parser.add_argument("--json", action="store_true", help="Maschinenlesbare Ausgabe")
    args = parser.parse_args(argv)

    ignored = set(IGNORED_FIELDS)
    if args.ignore is not None:
        ignored = set(args.ignore)

    try:
        result = compute_delta(args.old, args.new, key=args.key, tracked=args.track, ignored=ignored)
    except DeltaError as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        return 2

    summary = result["summary"]

    if args.json:
        print(json.dumps({"summary": summary, "rows": result["rows"]}, ensure_ascii=False, indent=2))
    else:
        print(f"Delta {Path(args.old).name} -> {Path(args.new).name} (Schlüssel: {args.key})")
        print(
            f"  neu: {summary['neu']}   geändert: {summary['geaendert']}   "
            f"entfallen: {summary['entfallen']}   unverändert: {summary['unveraendert']}   "
            f"gesamt: {summary['gesamt']}"
        )
        if summary["haeufigste_aenderungen"]:
            top = ", ".join(f"{field} ({count}x)" for field, count in summary["haeufigste_aenderungen"].items())
            print(f"  meistgeänderte Felder: {top}")
        if summary["doppelte_schluessel"]["alt"] or summary["doppelte_schluessel"]["neu"]:
            print(f"  Achtung doppelte Schlüssel: {summary['doppelte_schluessel']}")
        if summary["nicht_vergleichbar"]:
            print(f"  nur in einer Datei vorhanden: {', '.join(summary['nicht_vergleichbar'])}")
        if args.rows:
            print()
            columns = [c for c in ("key", "delta", "changed_fields", "title", "agent", "signal_region") if c in result["frame"].columns]
            print(result["frame"][columns].to_string(index=False))

    if not args.no_write:
        out = args.out or str(Path(__file__).resolve().parent / "data" / "delta_latest.csv")
        path = write_result(result, out)
        if not args.json:
            print(f"\nGeschrieben: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
