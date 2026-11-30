# Lovable-UI mit der Render-API verbinden

```
Browser (Lovable, React)
   │  fetch https://<dein-dienst>.onrender.com/api/...
   ▼
Render Web Service  →  main.py / FastAPI  →  Qwen3-8B (OpenAI-kompatibel)
```

Die Verbindung ist reines HTTP: kein SDK, kein Connector, kein Key im Frontend
(die API ist offen; wer sie schützen will, braucht später Auth — siehe unten).

---

## 1. Render prüfen, bevor du am UI anfängst

```bash
curl https://<dein-dienst>.onrender.com/api/health
# {"status":"ok","model":"Qwen/Qwen3-8B","backend":"openai", ... "agents":{"ecosystem":true,"regulatory":true}}
```

Kommt hier nichts oder ein 502: der Dienst schläft (Free-Plan wacht erst bei der
ersten Anfrage auf, 30–60 s) oder er bindet nicht auf `0.0.0.0:$PORT`.

Zwei Umgebungsvariablen musst du auf Render setzen, sonst läuft es nicht:

| Variable | Wert | Warum |
|---|---|---|
| `ECOSENSE_LLM_BACKEND` | `openai` | `transformers` lädt Qwen3-8B in den RAM — auf Render nicht möglich |
| `ECOSENSE_LLM_BASE_URL` | `https://<host>/v1` | OpenAI-kompatible Adresse deines Modells |
| `ECOSENSE_LLM_API_KEY` | `<key>` | falls der Host einen Key verlangt |
| `ECOSENSE_CORS_ORIGINS` | `https://preview--<projekt>.lovable.app,https://<projekt>.lovable.app` | sonst blockt der Browser jede Anfrage |

Start Command: `python main.py serve` · Health Check: `/api/health`

---

## 2. Lovable: URL als `VITE_`-Variable

In Lovable gehören `VITE_`-Variablen **in die `.env` im Code-Editor**, nicht in
den Secrets-Bereich (Secrets sind für serverseitige Werte gedacht; `VITE_`-Namen
werden dort abgelehnt). Die `.env` muss im Repo eingecheckt bleiben, sonst bricht
die Preview.

```dotenv
# .env
VITE_API_BASE_URL=https://<dein-dienst>.onrender.com
```

Der Wert landet beim Build im Browser-Bundle — für eine URL ohne Geheimnis ist
das genau richtig.

---

## 3. `src/lib/api.ts` anlegen

Datei in Lovable unter `src/lib/api.ts` einfügen (oder Lovable bitten, sie
anzulegen). Danach sprechen alle Screens nur noch über diese eine Stelle mit der
API.

```ts
// src/lib/api.ts
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000")
  .replace(/\/+$/, "");

export type AgentKey = "ecosystem" | "regulatory";
export type RunStatus = "running" | "completed" | "failed";
export type Region = "EU" | "USA" | "TR";

export interface Cards {
  neue_signale: number;
  geaenderte_signale: number;
  signale_gesamt: number;
  bestaetigte_player?: number;
  vorgeschlagene_player?: number;
  neu_vorgeschlagen?: number;
  gruppen?: Record<string, { bestaetigt: number; vorgeschlagen: number }>;
  rahmenwerke?: number;
  rahmenwerke_aktualisiert?: number;
  ohne_termine?: number;
  offene_faktenchecks?: number;
  delta?: Record<string, unknown>;
  hinweise: string[];
}

export interface RunRecord {
  run_id: string;
  agent: AgentKey;
  label: string;
  region: Region | null;
  model: string;
  dry_run: boolean;
  status: RunStatus;
  started_at: string;
  finished_at: string | null;
  duration_s: number | null;
  result: Record<string, unknown> | null;
  cards?: Cards;
  error: string | null;
}

export interface AgentInfo {
  id: AgentKey;
  label: string;
  available: boolean;
  file: string;
  regions: Region[] | null;
  model: string;
  status: string;
  run_count: number;
  last_run: RunRecord | null;
  running: boolean;
}

export interface Health {
  status: string;
  model: string;
  backend: string;
  data_dir: string;
  sources_dir: string;
  sources_found: number;
  agents: Record<AgentKey, boolean>;
}

export interface Signal {
  signal_id: string;
  title: string;
  summary: string;
  quote: string;
  source_url: string;
  source_name: string;
  player_name: string;
  player_group: string;
  signal_region: string;
  signal_category: string;
  pestel: string;
  trend_code: string;
  adhesive_direction: string;
  relevance_score: string;
  status: string;
  approval_status: string;
  agent: string;
  evidence_verified: string;
  updated_at: string;
}

export interface Candidate {
  candidate_name: string;
  group: string;
  hq: string;
  reason: string;
  source: string;
  date: string;
  status: string;
  comment: string;
  decided_by: string;
  decided_at: string;
}

export interface Framework {
  framework_id: string;
  name: string;
  region: string;
  status: string;
  key_dates: string;
  source_url: string;
  last_checked: string;
  approval_status: string;
}

export interface Factcheck {
  factcheck_id: string;
  topic: string;
  question: string;
  region: string;
  status: string;
  source_url: string;
  found_at: string;
  agent: string;
  note: string;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init.headers ?? {}) },
  });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body?.detail) {
        message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      /* Antwort war kein JSON */
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export const api = {
  baseUrl: API_BASE_URL,

  health: () => request<Health>("/api/health"),
  agents: () =>
    request<{ agents: Record<AgentKey, AgentInfo>; runs_total: number; open_candidates: number }>(
      "/api/agents",
    ),

  // Lauf starten. wait:false → sofort run_id, dann pollen (empfohlen).
  startRun: (agent: AgentKey, body: { region?: Region; dry_run?: boolean; wait?: boolean } = {}) =>
    request<RunRecord>(`/api/agents/${agent}/run`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  runStatus: (runId: string) => request<RunRecord>(`/api/agents/runs/${runId}`),
  runs: (agent?: AgentKey, limit = 20) =>
    request<{ runs: RunRecord[] }>(
      `/api/agents/runs?${new URLSearchParams({
        ...(agent ? { agent } : {}),
        limit: String(limit),
      })}`,
    ),
  lastResult: (agent: AgentKey) => request<RunRecord>(`/api/agents/${agent}/last-result`),

  signals: () => request<{ count: number; signals: Signal[] }>("/api/signals"),

  candidates: (status?: string) =>
    request<{ count: number; open: number; candidates: Candidate[] }>(
      `/api/players/candidates${status ? `?status=${encodeURIComponent(status)}` : ""}`,
    ),
  decide: (body: {
    candidate_name: string;
    decision: "confirm" | "reject" | "regroup";
    group?: string;
    comment?: string;
    actor?: string;
  }) =>
    request<{ decision: Candidate; open: number }>("/api/players/candidates/decision", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  frameworks: (region?: string) =>
    request<{ count: number; frameworks: Framework[] }>(
      `/api/regulatory/frameworks${region ? `?region=${encodeURIComponent(region)}` : ""}`,
    ),
  factchecks: (status?: string) =>
    request<{ count: number; open: number; factchecks: Factcheck[] }>(
      `/api/factchecks${status ? `?status=${status}` : ""}`,
    ),

  snapshots: (kind = "signals") =>
    request<{ kind: string; count: number; files: string[] }>(`/api/snapshots?kind=${kind}`),
  delta: (oldPath: string, newPath: string, key = "signal_id") =>
    request<{ summary: Record<string, unknown>; rows: Record<string, string>[] }>(
      "/api/delta/compute",
      { method: "POST", body: JSON.stringify({ old: oldPath, new: newPath, key }) },
    ),

  ask: (question: string, scope = "all") =>
    request<{ answer: string }>("/api/rag/ask", {
      method: "POST",
      body: JSON.stringify({ question, scope }),
    }),
};

/**
 * Startet einen Lauf und pollt, bis er fertig ist.
 * onUpdate bekommt jeden Zwischenstand (für "läuft …" im UI).
 */
export async function runAndWait(
  agent: AgentKey,
  body: { region?: Region; dry_run?: boolean } = {},
  { intervalMs = 2500, timeoutMs = 15 * 60 * 1000, onUpdate }: {
    intervalMs?: number;
    timeoutMs?: number;
    onUpdate?: (run: RunRecord) => void;
  } = {},
): Promise<RunRecord> {
  const started = await api.startRun(agent, { ...body, wait: false });
  const deadline = Date.now() + timeoutMs;
  onUpdate?.(started);

  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
    const run = await api.runStatus(started.run_id);
    onUpdate?.(run);
    if (run.status !== "running") return run;
  }
  throw new Error("Zeitüberschreitung: Der Agentenlauf ist nicht fertig geworden.");
}
```

---

## 4. Prompt für den Lovable-Chat

Kopiere das in den Lovable-Chat, nachdem `api.ts` und die `.env` da sind:

> Ich habe eine eigene Python-API auf Render. Die URL steht in `VITE_API_BASE_URL`.
> Der fertige Client liegt in `src/lib/api.ts` — nutze ausschließlich diesen.
>
> Bitte ersetze die Demo-Daten in der App durch echte Aufrufe:
>
> 1. **Dashboard**: Kacheln aus `api.agents()` — `last_run.cards` liefert
>    `neue_signale`, `bestaetigte_player`, `vorgeschlagene_player`,
>    `ohne_termine`, `offene_faktenchecks`. `open_candidates` kommt aus derselben
>    Antwort. Die Liste "Latest Signal Cards" aus `api.signals()` (Feld `signals`).
> 2. **Signal Cards**: alle Felder aus `Signal`; `evidence_verified === "Nein"`
>    als Warnhinweis anzeigen, `approval_status` als Freigabe-Status.
> 3. **Player-Vorschläge**: `api.candidates()`; die Entscheidung über
>    `api.decide({candidate_name, decision, group?, comment?, actor})` und danach
>    neu laden. Nur die Rolle "Freigeber" darf entscheiden.
> 4. **Agenten**: Karten aus `api.agents()`; "Lauf starten" ruft
>    `runAndWait(agent, { region })` und zeigt währenddessen den Status
>    (`running`), danach `cards` und die Laufhistorie aus `api.runs(agent)`.
>    Der Region-Schalter sendet `EU`, `USA` oder `TR`.
> 5. **Ecosystem Map**: Player-Gruppen-Zähler aus `cards.gruppen`
>    (`{ bestaetigt, vorgeschlagen }`), Rahmenwerke aus `api.frameworks(region)`.
> 6. **Fehlerfälle**: `api.*` wirft bei Nicht-2xx eine `Error` mit dem
>    `detail`-Text der API — zeige ihn als Toast, nicht als leere Liste.
>    Beim ersten Aufruf kann der Render-Dienst 30–60 s brauchen (Free-Plan
>    schläft): Ladezustand statt Fehlermeldung.
>
> Alle "Demo-Daten"-Hinweise können weg, sobald die echten Daten fließen.

---

## 5. Was typisch schiefgeht

| Symptom | Ursache | Lösung |
|---|---|---|
| Browser: „blocked by CORS policy" | Origin nicht in `ECOSENSE_CORS_ORIGINS` | Lovable-Domain(s) kommagetrennt eintragen, Redeploy |
| Erste Anfrage hängt 60 s | Render Free-Plan schläft | Ladezustand zeigen; für Dauerbetrieb kostenpflichtiger Plan |
| `502` nach Deploy | Bind auf `127.0.0.1` oder falscher Port | `python main.py serve` + Render-`PORT` (in v3 enthalten) |
| `409 Agent-Datei fehlt` | `agents/` nicht im Repo | `agents/common.py` + beide Agenten mitcommitten |
| `failed` + „LLM nicht erreichbar" | `ECOSENSE_LLM_BACKEND=transformers` oder falsche `BASE_URL` | Backend `openai` + erreichbare URL |
| Nach Redeploy sind Signale weg | Render-Dateisystem ist flüchtig | Render Disk mounten, `ECOSENSE_DATA_DIR` darauf setzen |
| `404` auf `/` | alte main.py | v3 liefert eine Übersicht auf `/` |

**Offen und bewusst nicht gelöst:** die API hat keine Authentifizierung. Wer die
URL kennt, kann Agentenläufe starten und Entscheidungen schreiben. Für eine
interne Demo in Ordnung; vor echten Nutzern braucht es mindestens einen
Shared-Secret-Header (eine Zeile in `main.py`, im Frontend als `VITE_`-Wert
mitgeschickt — dann aber sichtbar im Bundle, also nur als Schutz gegen Zufall,
nicht gegen Angriffe).
