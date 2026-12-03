# Gramps Web provisioning and single-writer discipline

M002 needs one local Gramps Web instance serving one SQLite family tree for
both transmission routes (direct gramps-webapi and Scormave). This document is
the operator walkthrough for bringing that instance up, configuring the
connection, and keeping the tree single-writer. The Docker bring-up is
operator-run; the offline test suite only pins the contracts
(`tests/test_gramps_conn.py`, `tests/test_transmit_lock.py`).

## What `docker-compose.yml` provisions

- `grampsweb` — the Gramps Web application, pinned to image tag `26.11.3`, the
  release line that contains Gramps Web API 3.26 (Gramps 6.0.x). The API
  version matters: it supplies the write surface and the SQLite single-writer
  behaviour the project depends on.
- `grampsweb_celery` — the background worker (imports, reports, search
  indexing), running with concurrency 1.
- `grampsweb_redis` — the Celery broker, with no host port.
- One tree, `odessa-target`, in single-tree mode. `GRAMPSWEB_NEW_DB_BACKEND`
  is `sqlite`, the default backend for a newly created tree.
- The API is published on `127.0.0.1:5055` only. It is never served to
  non-local clients (charter local-first constraint), and no TLS/reverse proxy
  is configured because the instance is loopback-only.
- `GUNICORN_NUM_WORKERS=1`. With the SQLite backend, concurrent server workers
  are documented to fail tree creation and import with
  `sqlite3.OperationalError: database is locked`.
- Telemetry is disabled for the local-only posture.

The stack does **not** enable automatic writes. There is no `--yes`, no
`--force-unlock`, and no scheduled transmission: every write goes through the
confirmation gate built by the transmit tasks.

## First run

1. Generate a Flask secret and write it to the gitignored checkout-root
   `.env` (Compose loads that file automatically):

   ```sh
   python3 -c "import secrets;print(secrets.token_urlsafe(32))"
   ```

   ```dotenv
   GRAMPSWEB_SECRET_KEY=<the generated value>
   ```

   `.env` is gitignored; never commit it. The required-variable form in the
   Compose file aborts the stack when the secret is missing rather than
   starting with a blank key.

2. Start the stack and confirm all three services are up:

   ```sh
   docker compose up -d
   docker compose ps
   ```

3. Open <http://localhost:5055> and complete the first-run wizard:
   - create the owner (admin) account;
   - import a family tree in Gramps XML (`.gramps`) if you are reusing one.

   The single tree `odessa-target` is created on first start when absent, so
   the wizard's import step may be skipped for an empty transmission target.
   The Gramps XML import on first run is the documented path; `.gpkg` packages
   are not supported by Gramps Web.

4. Confirm the tree backend is SQLite. With an access token (below):

   ```sh
   curl -s http://127.0.0.1:5055/api/metadata/ \
     -H "Authorization: Bearer <token>"
   ```

   `database.type` must be `sqlite`. `odessa_mcp.gramps_conn.assert_sqlite_tree`
   performs the same check before a transmission and refuses any other backend.
   A legacy BSDDB tree is refused with a message naming the backend; convert
   or exchange it separately — never convert it silently in place.

## Connection config (gitignored)

The connection is runtime-only operator state in the same gitignored
checkout-root `.env`:

```dotenv
GRAMPS_URL=http://127.0.0.1:5055
GRAMPS_USERNAME=<owner or editor account>
GRAMPS_PASSWORD=<account password>
GRAMPS_TREE_UUID=<tree id>
```

`odessa_mcp.gramps_conn.load_gramps_connection()` reads exactly these keys.
A missing file or an empty `GRAMPS_URL` means **unconfigured**, and no route
may transmit. The password never appears in a tracked file, a log line, or a
test fixture.

The tree id is the `id` field of the authenticated tree listing:

```sh
TOKEN=$(curl -s -X POST http://127.0.0.1:5055/api/token/ \
  -H "Content-Type: application/json" \
  -d '{"username":"<account>","password":"<password>"}' \
  | python3 -c 'import json,sys;print(json.load(sys.stdin)["access_token"])')

curl -s http://127.0.0.1:5055/api/trees/- \
  -H "Authorization: Bearer $TOKEN"
```

## Single-writer discipline

Two independent mechanisms keep a transmission from racing the tree.

1. **The transmit lock** (`odessa_mcp/transmit_lock.py`). Every transmission
   process takes one advisory `fcntl` lock on the checkout-wide gitignored
   slot `.odessa_state/transmit-slot.lock` — the same slot pattern the crawl
   uses. Acquisition **blocks** on a held slot (E6): a second writer waits,
   is reported with status `waiting`, and enters the write section only after
   the holder calls `release_transmit_lock`. A finite timeout returns status
   `timed_out` without touching the holder. Use `lock.held` to decide whether
   the write section may run; `status` records how the lock was obtained.

2. **The Gramps server itself**. `GUNICORN_NUM_WORKERS=1` keeps the HTTP
   server single-process (concurrent workers are documented to fail SQLite
   tree creation/import), and Celery runs one worker. Transmissions still
   serialize on the transmit slot above; the application never opens the tree
   through desktop Gramps or `gramps.gen`.

A held lock is **never auto-broken**: the code never unlinks the slot file,
never calls `LOCK_UN` on a descriptor it does not own, and there is no
`--force-unlock`/`-u` path. The lock file staying on disk is normal — `flock`
ownership lives in the kernel and is released when the owning process exits
or closes the descriptor. Deleting the file is itself a break (a waiter can
end on a different inode) and is not a recovery step.

Gramps's own tree `lock` file is separate from the transmit slot. If Gramps
Web reports the tree locked, identify the live process and stop; do not
force-unlock it. A SQLite `database is locked` error means another writer is
active — wait for it, do not bypass it.

## Verify offline

```sh
uv sync --frozen && uv run pytest tests/test_gramps_conn.py tests/test_transmit_lock.py
```

The offline suite pins the connection loader (URL, credentials, tree UUID),
the SQLite-only guard (BSDDB and unknown backends refused), lock detection
with explicit `acquired`/`waiting`/`timed_out` status, timeout reporting, and
the never-auto-break contract. The two-process test proves a second writer
waits on the slot and cannot enter the write section concurrently. The Docker
walkthrough above is operator-run at ship.

## Teardown and data

`docker compose down` keeps the named volumes; `docker compose down -v`
destroys the tree. The tree carries real family data: back it up (Gramps Web
backup/export) before any destructive operation, and keep exported identity
data out of tracked files (C2/C3).
