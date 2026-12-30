## Local account setup

Stop any previous DripScript server with Ctrl+C in its terminal. Closing just
the browser tab leaves the old server running. Double-click Start-Wardrobe.cmd.
On the first launch, use the Private setup page opened by the launcher to
create the owner username and password. Keep the password in a password manager.
If that page was closed, restart the launcher.
The owner reuses data/reviews.sqlite3. Registration from the ordinary sign-in
page always creates a separate empty account, even if no owner exists.
Other wardrobes are data/users/<random-id>.sqlite3. Do not share the setup URL.

Open Account and confirm your current password to generate a one-time recovery
code. Save it privately before closing the dialog. A replacement invalidates the
previous code. Select Use a recovery code on the sign-in page to reset a
forgotten password. There is no email or administrator reset. Without a saved
code or your current password you cannot recover access through the app.

Changing or resetting a password revokes all existing sessions and invalidates
any recovery code. Generate a fresh code after either operation. Account also
shows the number of active sessions and can sign out every other session.
Revocation blocks future API requests. Another device may still display
previously loaded content until it checks in or the page closes.

Sign out before sharing a browser. Test separate users in separate browser
profiles. The account boundary is the web app. Desktop Photo Lab, local OS
users with access to data/, database administrators and backups are outside
that boundary. Use protected
storage. Do not give other users filesystem access or publish this server.
Only the Windows owner can send an image to Lens, with confirmation.
No key, credentials or photo files belong in source control.

## Private participant deployment

Use this procedure on a dedicated Windows account with Docker Desktop running
Linux containers. Run one local installation per participant device. The
public sample site stays separate. A participant needs a configured model
directory as described in [setup](../README.md#rebuild-the-ml-demo-on-windows)
and [the parser and pairing build](ML.md#reproduce). The source archive
alone has no weights. Use the same approved model versions throughout a study.

From the project root, in a private PowerShell terminal, run these commands.
Build once before the study. Start again after stopping without rebuilding.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m backend.pilot build
if ($LASTEXITCODE) { throw 'Pilot build failed' }
& $py -m backend.pilot start
if ($LASTEXITCODE) { throw 'Pilot startup failed' }
& $py -m backend.pilot status
& $py -m backend.pilot invite
```

Open [the private pilot](http://127.0.0.1:18765/) on that machine. Verify that
the sign-in page says **Private study**. Choose **Create account** and enter
the single-use invitation, a pseudonym and a private password. Invitations
expire after 24 hours. Do not record the terminal, send codes in URLs or
collect credentials. The participant keeps their own recovery code. For
later sessions, sign in normally. Use a separate browser profile for the
study and sign out before another person uses the device.

The launcher uses the dedicated Compose project `dripscript-pilot`, binds
only to IPv4 loopback and checks the pilot sign-in marker. Postgres, Redis
and the scanner only join the internal network. The web service also
joins a bridge to publish its loopback port. Lens, public registration,
owner setup, API docs and synchronous scans are disabled in pilot mode.
The browser uses the job queue. Model downloads are disabled during inference.
This is a local trust boundary. Anyone with Docker administration or local
file privileges is outside it. Never tunnel or port-forward this service.

The launcher creates random database credentials protected by Windows DPAPI
under `data/pilot.dpapi`. Keep that file with the Windows profile. Runtime
credentials are visible to Docker administrators. Photos, account data and
encryption keys use project-specific volumes. Stop with `python -m backend.pilot stop`.
Stopping preserves all data. Do not use a different copy of this project with
the same Docker engine to start a second pilot under that name.

At withdrawal or study end, confirm the participant wants their dedicated
installation erased. Stop it, verify the project and its ownership in Docker
Desktop, remove its containers and only its three volumes
(`dripscript-pilot_accounts`, `dripscript-pilot_keys`, `dripscript-pilot_pg`).
Remove the associated pilot credential file, any study backups and the
participant's coded row as agreed. Whole-project removal affects every account
on that installation. Never use that procedure on a shared host. No participant
information is automatically submitted to the researcher.

### Check before enrollment

Use `python -m tests.test_pilot_access` for temporary local account tests.
After building, `python -m tests.test_pilot_launcher` exercises the Windows
launcher and headless Edge with throwaway volumes on the same port. Stop any
existing pilot first. Run `python -m tests.test_docker --pilot --benchmark --outfit`
for the [full sample workflow](BENCHMARKS.md#private-pilot-check).
Both integration tests generate random project names and clean up their own
volumes. They use no participant pictures. Run them sequentially.

## Local services

Authentication uses Argon2id and revocable HttpOnly SameSite=Strict cookies,
with an eight hour lifetime. Use HTTPS with DS_SECURE=1 for secure cookies
before moving beyond loopback. Use one web process for rate limits and
synchronous drafts. Queued uploads use data/scans.sqlite3 and survive
restarts. Windows starts the worker with the server. Compose runs a separate
scanner against the same volume. An interrupted lease is eligible for retry
after six minutes, with up to three attempts. The worker removes the raw
upload after completion. Job results last 15 minutes, previews 30 minutes
and unfinished jobs at most one hour. Cleanup runs while the worker is up.
Keep the browser tab open to reconnect. Reloading loses its job ID.
Account IDs come from the session. Background jobs and previews are scoped
to that ID. Private responses use no-store. Logs record method, status and
duration. POST /api/jobs/scan returns a job ID for GET /api/jobs/{id}.
The original authenticated synchronous scan endpoint remains compatible.
The web client attaches a session-specific marker to API calls so pending
edits from a previous tab cannot run under a replacement login. GET /health
checks process liveness. Authenticated GET /api/ready checks wardrobe access
and reports cache availability separately. The optional cache can be offline.

## Local Docker stack

Compose creates a fresh local deployment, separate from Windows data.
Set PG_PASSWORD and APP_PASSWORD to distinct random secrets outside Git.
Use Docker Desktop with Linux x86-64 containers. Build the shared image
once with `docker compose build web` then run
`docker compose up --no-build --wait`. The default web port is 8765.
Set DS_PORT to a different localhost port to run alongside the Windows app.
Use `docker compose down` to stop while retaining the named volumes.
The PostgreSQL and Redis ports are internal only. The web service binds to
127.0.0.1:8765. It uses PostgreSQL 17 with pgvector to store wardrobe data
and 512-dimensional vectors per account schema. Search still ranks on the
application side. Redis caches vectors for 15 minutes. Accounts and sessions
remain SQLite on the persistent accounts volume. Keep the pg, accounts
and keys volumes backed up separately at the same point in time.
Only the Windows launcher supports local owner
bootstrap. Linux containers support registration and run the pinned
llama.cpp CPU binaries using the read-only data/qwen mount. The optional
Windows DPAPI Lens integration stays disabled. Model weights stay outside
the image.
Rebuild the local model files before starting Compose. This configuration
is an integration scaffold, not a public service. Add TLS, host allowlisting,
a reviewed reverse proxy, backups, recovery and service monitoring before
exposing it. Keep a single scanner on this host.

### Memory and model profiles

The garment parser and pairing model are independent of the text and
caption profile. Follow [the ML rebuild steps](ML.md#reproduce)
to install both. With existing weights, rebuild the Docker web image
after source changes. The scanner shares that image. A running Windows
server should also be restarted. To verify the updated stack on a
disposable project, run `python -m tests.test_docker --outfit` from the configured
environment. This uses a public ATR validation example and a sample top.

Compose caps web and scanner at 2,560 MiB each. Both use an exclusive lock
on the shared accounts volume for heavy inference. The worker starts a fresh
child per scan. The web process releases large cached models between requests.
This reduces overlap at the cost of extra loading time. The native launcher
serializes heavy calls within its process. Close the separate Photo Lab when
using the web app to avoid running a second independent scanner.

For an existing setup with llama.cpp installed, run `.\scripts\download-compact.ps1`
once in PowerShell and restart the app. The script verifies three pinned files
and leaves larger weights in place. For a new installation, use the
[complete build instructions](../README.md#rebuild-the-ml-demo-on-windows).

| DS_MODEL_PROFILE | Photo descriptions | Stylist |
|---|---|---|
| auto (native default) | Compact if all three files exist, otherwise full | Same selection |
| compact (Compose default, fixed for pilot) | SmolVLM 500M | Qwen2.5 0.5B for routing and simple answers, computed comparisons |
| full | Qwen2.5-VL 3B | Qwen2.5-VL 3B |

Set `$env:DS_MODEL_PROFILE = 'compact'` to insist on the small models.
The large profile needs its own files and more memory. Compose accepts
`DS_WEB_MEMORY` to override the web limit. The full profile previously
exhausted host commit on a 24 GB Windows laptop even with a 4 GiB web
limit. Stay on compact on that machine. No Windows changes are required.
Container limits exclude host applications and some VM overhead.

### Full disposable test

After building the image, run `.\.venv\Scripts\python.exe -m tests.test_docker`
from the project root. It uses the installed model files and runs/sample.jpg.
It generates a unique Compose project, throwaway credentials and a random
loopback port. It checks the scanner queue, account isolation, search cache,
FashionCLIP, captioning, outfit generation and restart persistence. Cleanup
removes the test project's containers and volumes. This test does not
migrate a Windows wardrobe or start a permanent service.
Add `--storage-only` to stop after verifying scanning, saving, restarting
and account isolation. Use `--taste-only` to check demo personalization,
blind choices, two accounts and conversational search without scanning.
On Windows the test checks available commit before Compose startup
(4,800 MiB minimum) and before inference (2,600 MiB minimum). Memory use
by other apps can still change. Running all models in succession can exhaust
the host's commit limit even when each container stays under its own limit.
Use [the benchmark procedure](BENCHMARKS.md) for timings and Windows
commit headroom measurements.

## Storage keys

New saved photos, predictions, labels, style references, reference vectors,
stylist memory, Redis vector values and queued uploads/results/previews use
AES-256-GCM. Account, record ID and field are authenticated. Existing local
plaintext rows remain readable and were not bulk converted. Migration to
PostgreSQL encrypts these fields on copy, using the configured source key.
New rating features and blind comparison records also use field encryption.
Existing plaintext rating features remain readable. New writes bind rating
features to the account, collection and outfit. Pending rounds expire after
15 minutes. See [retention and reset](PERSONALIZATION.md#storage-and-reset).
Usernames, IDs, timestamps, outfit vote values, usage data, Lens cache
and PostgreSQL search vectors remain outside field encryption. Protect the
database, temporary storage and backups at the OS level too.

Windows automatically wraps the key in data/wardrobe.dpapi for the current
Windows user. Keep that file and the Windows profile. Compose stores the key
in a separate keys volume. Never remove the key or run compose down -v on
real data. A key loss cannot be fixed by a password reset. DS_KEY_FILE can
point to a private file with 64 random hex characters on a new installation.
All processes need the same key. Never switch key files on a populated store.
DS_STRICT_STORAGE=1 rejects legacy unencrypted fields. Enable only on a
fresh or fully converted installation. The Redis cache is disposable.

## Optional migration of an existing Windows installation

First create the local owner account. Stop the server, back up data/ privately,
and provision an empty dedicated PostgreSQL database with the vector extension
and a role that can create schemas. Set DS_POSTGRES to the connection string
and optionally DS_REDIS to a private Redis URL. Run
.\.venv\Scripts\python.exe -m backend.migrate_wardrobes and restart the launcher
with the same variables. Each account is copied transactionally and checked
by row count. A nonempty target stops migration. Earlier accounts remain
copied if a later account fails. The source databases stay in place. Caches,
Lens usage counters and in-flight jobs do not migrate. Photo Lab always writes
SQLite, so use web uploads after switching. Reverting the variables selects
the previous local data without syncing later changes.

## Verification

Use .\Verify-Local.ps1 from PowerShell for a single local test run.
Add -Browser to include headless Edge integration with the local ML models.
Tests use temporary databases and the project sample files. Online Lens calls
are mocked. The timings from tests/test_isolation.py are a 30-request smoke test,
not an estimate of performance with a large wardrobe.

The GitHub workflow needs the project at repository
root. Its PostgreSQL test must use a fresh disposable database. Do not set
DS_CI_DISPOSABLE on a personal or production database.
python -m tests.test_storage checks migration, vector persistence, Redis expiry settings,
and account-specific eviction against disposable PostgreSQL and Redis services.
The container CI job builds the web image with disposable services and
tests registration, database access and Redis connectivity without model
weights. Run python -m tests.test_probes separately after training to verify that saved
classifier outputs match the report on held-out feature vectors.
