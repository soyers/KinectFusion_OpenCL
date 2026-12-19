# Codex Multi-Modell-Setup: Astra berät, Terra baut, Luna macht Fleißarbeit

| Rolle | Modell (Standard) | Darf ändern? | Wofür |
|---|---|---|---|
| Executor (Hauptagent) | `gpt-6.1-terra`, effort `medium` | ja | versteht, implementiert, prüft |
| `advisor` (Subagent) | `gpt-6.3-astra`, effort `high` | nein, nur lesen | Plan, Korrektur, Review |
| `boilerplate` (Subagent) | `gpt-6-luna`, effort `medium` | ja, nur genannte Dateien | Boilerplate, Wiederholungsarbeit |

Der Executor entscheidet selbst, wann er den Advisor fragt und wann er an Luna abgibt.

## Inhalt

```
.codex/
├── config.toml               Executor-Modell + Protokoll (developer_instructions)
├── agents/advisor.toml       Astra, Berater
├── agents/boilerplate.toml   Luna, einfache Aufgaben
└── ADVISOR-ANLEITUNG.md      diese Datei
```

Es wird bewusst **keine** `AGENTS.md` mitgeliefert, damit eine vorhandene nicht überschrieben wird.
Das Protokoll steckt in `developer_instructions` der Projekt-Config.

## Installation

**Kam das Setup per Rollout ins Repo** (Commit „chore: add Codex multi-model setup“), ist nichts zu tun:
Im Repo `codex` starten. Auf einem anderen Rechner oder nach frischem Clone fragt Codex beim ersten
Start, ob du dem Ordner vertraust – bestätigen (siehe Schritt 3).

**Manuell in ein einzelnes Projekt:**

1. Codex CLI installieren und anmelden, z. B.

   ```bash
   npm install -g @openai/codex
   codex            # beim ersten Start mit ChatGPT-Konto anmelden
   ```

2. Zip ins **Projekt-Root** entpacken (dort, wo `.git` liegt):

   ```bash
   unzip -o codex-advisor.zip -d /pfad/zum/projekt
   ```

   Windows (PowerShell):

   ```powershell
   Expand-Archive codex-advisor.zip -DestinationPath C:\pfad\zum\projekt -Force
   ```

   `-o` / `-Force` überschreibt eine ältere Version dieses Setups. Hast du eine **eigene**
   `.codex/config.toml`, vorher sichern und Inhalte zusammenführen. Wichtig: `model`,
   `model_reasoning_effort` und `developer_instructions` müssen **vor** der ersten `[tabelle]` stehen.

3. Im Projekt starten und **dem Ordner vertrauen**:

   ```bash
   cd /pfad/zum/projekt
   codex
   ```

   Ohne Trust ignoriert Codex den kompletten Projektordner `.codex/` – dann gibt es keine Subagents.
   Für `codex exec` (nicht-interaktiv) einmalig `codex exec --trust "..."` ausführen oder in
   `~/.codex/config.toml` eintragen:

   ```toml
   [projects."/pfad/zum/projekt"]
   trust_level = "trusted"
   ```

## Funktionstest

Advisor:

```
Hol dir vom advisor einen Plan, wie man in diesem Repo einen Healthcheck-Endpoint ergänzt. Noch nichts implementieren.
```

Erwartung: Subagent-Thread `advisor`, Antwort beginnt mit `PLAN:`, mechanische Schritte sind mit `[simple]` markiert.

Luna:

```
Lass boilerplate für alle Funktionen in <datei> Docstrings im Stil von <referenzdatei> ergänzen.
```

Erwartung: Subagent-Thread `boilerplate`, Antwort `DONE: …`, danach prüft der Executor den Diff.

Prüfe beim ersten Mal in der Subagent-Anzeige (oder in deiner Nutzungsübersicht), dass die Subagents
wirklich auf Astra bzw. Luna laufen.

## Benutzung im Alltag

Einfach normal Aufgaben geben.

**Advisor** – der Executor fragt von selbst:

1. **PLAN** – vor der ersten Änderung bei nicht-trivialen Aufgaben
2. **STUCK** – nach 2 Fehlversuchen am selben Problem
3. **RISKY DECISION** – vor APIs, Migrationen, neuen Dependencies, Security, großen Löschungen
4. **REVIEW** – bevor er eine größere Aufgabe als fertig meldet (inkl. Luna-Code)

Höchstens 4 Konsultationen pro Anfrage.

**Luna (`boilerplate`)** – der Executor gibt ab, wenn **alles** zutrifft:

- rein mechanisch und vollständig spezifizierbar (Boilerplate, gleiche Änderung in vielen Dateien,
  Datenklassen, einfache Tests nach Muster, Docstrings, Config-Einträge)
- keine Designentscheidung, kein Debugging, nichts mit Security, Nebenläufigkeit oder Migrationen
- groß genug: etwa 40+ Zeilen neuer Code oder dieselbe Änderung in 3+ Dateien

Kleinere Sachen macht Terra selbst – das Briefing für Luna wäre teurer als die Änderung.
Luna-Ergebnisse gelten als ungeprüft: Terra liest den Diff, lässt Tests laufen und korrigiert.

Am Ende jeder Antwort listet der Executor Advisor-Fragen und Luna-Aufträge auf.

**Steuern per Prompt:**

| Du willst … | Schreib … |
|---|---|
| Advisor gezielt fragen | „Frag den advisor, ob …“ |
| Review erzwingen | „Lass den advisor den Diff reviewen, bevor du fertig meldest.“ |
| Luna gezielt einsetzen | „Lass luna/boilerplate … erledigen.“ |
| Advisor aus | „… ohne advisor“ |
| Luna aus | „… ohne luna“ |
| Mehr Konsultationen | „Du darfst den advisor bis zu 8-mal fragen.“ |

Antwortformate: Advisor `PLAN:` · `CORRECTION:` · `APPROVE:` · `STOP:` — Luna `DONE:` · `BLOCKED:`

## Modelle anpassen

- **Executor für eine Sitzung:** `codex -m gpt-6.2-sol` (stärker, teurer) oder im Prompt `/model`
- **Executor dauerhaft:** `model` in `.codex/config.toml`
- **Advisor:** `.codex/agents/advisor.toml`. Falls `gpt-6.3-astra` fehlt: `gpt-6.2-astra`.
  Mehr Denkzeit: `model_reasoning_effort = "xhigh"`.
- **Luna:** `.codex/agents/boilerplate.toml`. Noch billiger: effort `low` (mehr Fehler).
- **Schwelle für Luna:** im Abschnitt „2. Simple work“ der `config.toml` (40+ Zeilen / 3+ Dateien).

Faustregel: Wenn Terra oft hängen bleibt oder das Fragen vergisst, auf Sol wechseln.
Wenn Terra Luna zu oft nachbessern muss, Schwelle anheben oder „ohne luna“ arbeiten.

## Grenzen (ehrlich)

- **Kein geteilter Kontext.** Beide Subagents sehen die Unterhaltung nicht und hängen am Briefing des
  Executors. Das Protokoll schreibt das Briefing vor, die Qualität hängt trotzdem an Terra.
- **„Nur lesen“ (Advisor) und „nur genannte Dateien“ (Luna) sind Anweisungen, keine Sandbox.**
  Subagents erben die Sandbox des Hauptagenten. Mit Git kannst du alles nachvollziehen.
- **Delegation ist modellabhängig.** Terra kann das Fragen oder Abgeben vergessen oder zu oft abgeben.
  Nach ein paar Aufgaben die Zusammenfassung am Ende der Antworten anschauen und Regeln nachschärfen.
- **Luna spart nur bei Masse.** Bei kleinen Aufgaben kostet der Umweg über Briefing und Prüfung mehr,
  als er spart.
- **Andere Modelle im Subagent** sind laut Doku pro Agent einstellbar; ob ein Subagent stärker als der
  Parent sein darf, steht nicht ausdrücklich drin – deshalb einmal per Funktionstest prüfen.

## Im Team teilen

`.codex/` einfach committen. Jeder, der dem Repo in Codex vertraut, bekommt dasselbe Setup.
