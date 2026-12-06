# odessa_mcp

An MCP server for agent-driven genealogical research on
[odessa3.org](https://odessa3.org), the German-Russian / Bessarabian ancestry
search database. It wraps the `odessa_tool` extraction package and exposes it
to AI agents as four MCP tools over stdio.

## Status

> **Experimental.** This tool is under active development and is provided
> as-is, without warranty. Use it at your own risk. The server makes live,
> polite requests to odessa3.org only after a confirmed disclosure, but the
> tool contract, the safety posture, and the extraction format are still
> evolving — expect breaking changes between releases.

## What it does

An agent connects over MCP (stdio), confirms a polite-use disclosure, and asks
for one named person. The server runs a complete, bounded crawl across **all
16 collections** of odessa3.org at a fixed 1 s minimum spacing, extracts the
person's complete sourced fact set, and returns it as structured JSON — every
fact carrying its **quoted source passage** and its **document URL**.

The polite-use posture is enforced server-side: a required contact (loaded
from the gitignored `.env`, never auto-filled), a request budget configured to
never truncate a person's extraction, honest request-count reporting, and a
one-shot confirmation token per run. No network request is made before the
disclosure is confirmed.

## Tools

| Tool | Purpose |
|---|---|
| `disclose` | Returns the robots.txt disclosure, a fresh `run_id`, and a one-shot `confirm_token` |
| `extract_start(given_name, surname, run_id, confirm_token)` | Validates the token and contact, takes the cross-process crawl slot, starts the background extraction |
| `extract_status(run_id)` | Reports `running` / `complete` plus the live request count |
| `extract_result(run_id)` | Returns the complete sourced fact set |

The four short tools are bound to one persisted `run_id`: a client that
disconnects mid-run loses nothing (state is on disk), and a cancel stops live
site requests at the next request boundary. Crawls serialize across processes
via a file lock, so two server instances can never double-load the site.

## What it retrieves

For the searched person — and the relatives the crawl discovers:

- **Vital data**: birth year and place, death year and place, sex
- **Family**: parents, siblings, children, spouses
- **Marriages**: year and place
- **Emigration facts** where recorded
- **Per fact**: a byte-exact quotation from the source document, the document
  URL, and a stable fact id
- **Run status**: `match_status` (`matched` / `no_match` — an explicit
  no-matches result, never an error), per-collection status
  (`searched` / `unfetchable` / omitted), and the true request count

Example (live run): one person yielded 61 people and 331 facts, 331/331 with
quotation + URL.

**Known limitations** (upstream):
- odessa_tool parses only one register format; village-chronicle documents can
  produce a `matched` result with no citable facts.
- odessa3.org's search index matches literal name text only: children listed
  without a surname in family sheets are found by searching a **parent's**
  name (the crawl then extracts the children).

## Architecture

```
agent (OpenCode / Claude Code)
  │  MCP over stdio (JSON-RPC on stdin/stdout)
  ▼
odessa_mcp/server.py        mcp 2.x MCPServer, stderr-only URL/count logging
odessa_mcp/tools.py         disclose → extract_start → extract_status → extract_result
                            run_id binding, contact/token refusal, busy gate,
                            cross-process flock, one background run
odessa_mcp/gate.py          disclosure text, one-shot run-bound tokens (disk)
odessa_mcp/config.py        loads .env: contact (required), delay, budget
odessa_mcp/crawl.py         asyncio.to_thread offload of odessa_tool.crawl.run_crawl,
                            cooperative cancel, per-run JSONL sidecar,
                            per-category served-evidence records
odessa_mcp/serializer.py    PersonGraph → flat FactRecords (byte-exact values +
                            quotations), match_status and collection tri-state
                            from persisted search evidence
  │  polite HTTP (1 s delay, budget, User-Agent contact)
  ▼
odessa3.org ── odessa_tool (pinned, read-only upstream)
  │
  ▼
.gitignored state: .odessa_state/ (runs, tokens), .odessa_cache/ (response cache)

scripts/scan_personal_data.py + .githooks/pre-commit
        INV-05 guard: no real personal data in tracked files or tests;
        fail-closed on unscannable files
```

Data flows one way: site → cache → crawl → `PersonGraph` → serializer →
tool JSON. Nothing is fabricated: a field with no evidence is absent.

## Setup

```bash
uv sync --frozen                      # provisions the pinned environment
# .env (gitignored) must contain:
#   ODESSA_CONTACT=your-email@example.org   # required, never auto-filled
uv run python -m odessa_mcp.server    # run over stdio
```

Register with an agent as a local stdio MCP server (OpenCode:
`type: "local"` command array; Claude Code: `claude mcp add --transport stdio`).

Operator actions on first use: enable the personal-data pre-commit hook
(`git config core.hooksPath .githooks`) and populate a watchlist; the gated
live E2E runs only with `ODESSA_LIVE_TESTS=1` + `ODESSA_LIVE_TEST_CONTACT`.

## Privacy

- Tests and tracked files contain no real personal data (synthetic fixtures;
  live-test subjects are long-dead public figures).
- Quotations and run state are gitignored; server logs carry URLs and counts
  only.

## Development pipeline

odessa_mcp is developed with [GSD Path](https://github.com/open-gsd/gsd-path),
a disk-backed pipeline for AI coding agents. Each milestone runs through gated
phases — inspect → define → research → decide → plan → build → ship — and
every handoff (intent, research evidence, plan, task landings, wave reviews)
is archived as the milestone ships. Plans and build waves pass a cross-AI
review panel before landing, and each shipped milestone keeps its full
verification record.

Milestones shipped so far:

| Milestone | Delivered |
|---|---|
| M001 — fact-extraction skeleton | MCP v2 stdio server, the four-tool contract, and the polite-use posture |
| M002 — gramps-transmission | upstream source adoption, the children-discovery reachability fix, the upstream feature-request list, and confirmation-gated Gramps transmission |
| M003 — upstream re-pin and hardening | `odessa_search_tool` pinned at v0.4.0, full seam audit, hardening of the consumed code paths, and live spike verification |

## Models used

Development pairs one coding agent with a two-family cross-AI review panel.
The durable program default recorded in the project charter is
`deepseek,kimi`:

| Role | Models | Milestones |
|---|---|---|
| Plan and wave review panels | `deepseek-v4-pro:0813` + `kimi-k3.1-pro` | M001, M002 |
| Plan and wave review panels | `kimi-k3.1-pro` | M003 |
| Authoring and orchestration | OpenCode coding agent | all |

Each panel receipt records the model that produced the review. Commits
composed by the agent carry `Coding-agent` and `Model` trailers.
