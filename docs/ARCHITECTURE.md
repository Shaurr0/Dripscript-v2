# How DripScript handles a photo

![Local service topology](system.svg)

The browser can reach only the web service. A session identifies one account.
`accounts.resolve` checks a digest in the sessions database on every private
request. The middleware binds the account to the request and resets it on
exit. The browser sends a second marker on API calls so a tab left open
under an older login cannot submit edits under a replacement login.

## Scan, review and save

```mermaid
sequenceDiagram
    actor U as Owner
    participant W as FastAPI
    participant Q as SQLite queue
    participant S as Scanner
    participant D as Wardrobe DB
    U->>W: POST /api/jobs/scan
    W->>Q: Encrypt upload and bind owner
    W-->>U: 202 and random job ID
    S->>Q: Claim a job with a six-minute lease
    S->>S: Remove background, classify and check logos
    S->>D: Check this account for a prior brand
    S->>Q: Commit previews and remove queued upload
    U->>W: Poll job ID with current session
    W->>Q: Match account, ID and expiry
    alt Missing or another account
        W-->>U: 404
    else Ready
        W-->>U: Drafts and model evidence
        U->>W: Submit corrected labels
        W->>D: Upsert encrypted crop and labels
        W->>Q: Remove accepted draft
        W-->>U: Wardrobe count
    end
```

The queue uses a short SQLite write transaction to claim work. Inference
runs after that transaction. A process crash can cause another attempt.
An attempt number prevents a stale worker from replacing a newer result.
An ordinary scan failure returns an error. There are at most three claims
per job. Completed results expire after 15 minutes and previews after 30.
The worker also removes unfinished jobs after one hour.

Saving crosses two databases. A crash after the wardrobe write can leave
the preview available. A retry uses the crop hash in that account to
update the existing row. A rescan keeps the first prediction for evaluation
and refreshes the current crop details when the user saves. This avoids
duplicate garments for identical crops.
Different crops of a garment may still produce different IDs.

## What runs where

Auto uses the local [YOLO instance detector](INSTANCE-TRAINING.md) to
separate clothing, then [checks the categories](PRODUCT-SCANS.md) before
estimating details. A single mask can change category without losing its
original detection. Qualifying product photos can use a second classifier
for the shoe type. The scanner stores a separate display mask and preserves
the crop's RGB pixels for review, logo detection and item features.

If neither detector nor product classifier finds a garment, the legacy
splitter can use the [garment parser](../backend/garment_masks.py), foreground
removal and crop classification. Explicit Outfit requests with a supplied
waistline bypass automatic splitting.

| Responsibility | Windows launcher | Local Docker Compose |
|---|---|---|
| Web UI and API | One Python process | `web` container |
| Scanner | Background thread | `scanner` starts a child for each job |
| Accounts and queue | Two SQLite files under data | Same files on the shared accounts volume |
| Wardrobe | One SQLite file per account | One PostgreSQL schema per account |
| Image vectors | Per-process cache | Per-process cache, encrypted Redis values and pgvector |
| Key storage | Windows user protection | Separate keys volume |
| Optional Lens | Owner confirmation per lookup | Disabled |

The durable queue is SQLite in both modes. Redis is a cache. Reads check
the process cache and Redis before PostgreSQL, then compute missing features.
Redis has a 15-minute TTL and can be unavailable without losing photos.
Application code ranks the vectors. The current implementation does not
use approximate nearest-neighbor search.

## From a question to a ranked outfit

```mermaid
flowchart TD
    Q[Question and collection] --> F[Apply exclusions and preferences]
    F --> R[Resolve prior references within active items]
    R --> T{Rules, phrase classifier or local Qwen}
    T -->|Count or usage| I[Aggregate matching records]
    T -->|Find| V[Label filters, BM25 and CLIP fusion]
    T -->|Similar| B[Same-slot image neighbors]
    T -->|Explain| E[Previous factor breakdown]
    T -->|Rank or compare| P[Pin required pieces and apply swaps]
    P --> M[Pair scorer, rules, personal model and optional style board]
    M --> S[Scores and factor breakdowns]
    I --> A[Answer from tool results or local Qwen]
    V --> A
    B --> A
    E --> A
    S --> A
    A --> C{All cited IDs in supplied set?}
    C -->|Yes| Y[Show answer, evidence and tool trace]
    C -->|No| N[Show ranked results or retrieval fallback]
```

The original pair classifier uses products and absolute differences between
two 512-dimensional image embeddings. The [conditional model](../backend/pairing.py)
also learns relationships between different coordinates in those vectors.
It estimates how a curated bottom differs from same-category alternatives
given the top. Both the planner and recommender call the same scoring code.
The composite score combines this signal
with rules and feedback. It is relative to the eligible wardrobe and can
change when new clothes are added. A score of 80 does not mean that 80%
of people would like the outfit. Citation checks validate item IDs only.
A valid citation can still accompany a wrong description.

Explicit operators and a local phrase classifier handle familiar requests.
When both abstain, the compact profile can ask Qwen2.5 0.5B to choose
among four read-only actions. Qwen gets the question and bounded context.
The application resolves references and computes counts and rankings.
Counts and ranked looks are formatted from tool output in compact mode. The small model
repeated item IDs during testing when asked to write comparisons freely.
Free-form answers still require valid references and pass a repetition check.
Captioning uses a separate vision model and never updates saved labels.

### Feedback and controlled comparisons

Each request reads active votes from the authenticated collection. The
[preference model](../backend/taste.py) fits in memory. Top and bottom embedding
clusters are local to the current shortlist. Reusing a photo's visual
features never shares another account's labels, votes or fitted model.

The [comparison endpoint](../backend/blind.py) runs both scoring variants on the
same unrated combinations and randomizes the display order for a pair
they rank differently. A revision check guards against concurrent picks.
Only the server holds the mapping until the pick. The comparison stores
totals separately from training. [Protocol, metrics and limits](PERSONALIZATION.md)
describe what a win means.

## Why limit inference concurrency?

Web requests and scan jobs can overlap even when each service processes
one model at a time. In Compose, both processes take an exclusive file
lock on their shared volume. A nested call from the stylist into ranking
reuses that thread's slot. The scanner process exits after its job.
The web process evicts large model caches before switching to Qwen and
after a heavy request. Frequent model loads cost latency. Ordinary list
and image reads stay outside that lock.

This design targets a single laptop. Moving the scanner to another host
would require shared job, lease and blob storage and a different concurrency
policy. A second web process would also need shared rate limits and
synchronous drafts.

## Privacy boundaries

The service chooses the schema or file from the authenticated account.
PostgreSQL uses one application role, so this boundary depends on correct
application routing. Field encryption binds account, record and purpose.
It does not hide all metadata, protect a compromised server, or encrypt
older plaintext rows automatically. See [storage and recovery](OPERATIONS.md).
The [isolation test](../tests/test_isolation.py) tries direct IDs, identical
photos in separate accounts, stale sessions and recovery code reuse.
The [durability test](../tests/test_durable.py) covers a reclaimed lease, encrypted
previews and a cross-account decryption attempt.
