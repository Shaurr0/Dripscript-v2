# Local API and memory benchmark

The [recorded run](../reports/api-results.json) completed on a Ryzen 7 7435HS laptop with 24 GB RAM. Docker Desktop ran Linux x86-64 containers on Windows. Inference used CPU wheels and llama.cpp. No GPU was assigned to the containers. The Windows paging configuration was unchanged.

## HTTP latency

One authenticated client made requests over loopback, with three warm-up calls per endpoint followed by 30 measured calls. Time includes the request, response and JSON decoding. p95 is the 29th sorted observation in a sample of 30.

| Operation | Data | Median | p95 |
|---|---|---:|---:|
| GET /api/items | One saved item | 21.03 ms | 21.84 ms |
| POST /api/outfits | Demo, AI disabled, 32 combinations | 65.56 ms | 69.70 ms |

The small list and rule-based demo provide a baseline for ordinary API requests. A larger wardrobe, concurrent users or a remote deployment would require a different test.

## Model operations

Each row below is **one observation** in a sequential workflow. These times include loading models as needed. OS and Docker file caches may already be warm.

| Step | Elapsed |
|---|---:|
| Submit a sample top and poll for a draft every two seconds | 24.13 s |
| Search for “black shirt” and populate Redis | 9.16 s |
| Check category with FashionCLIP | 7.54 s |
| Caption the saved crop with SmolVLM | 7.13 s |
| Compare two demo looks with shorts excluded | 14.31 s |

The sample caption identified a black graphic T-shirt. The comparison returned blue and black jeans with the same black tee and white sneakers. Their scores were 77.6 and 75.1. The ranker attributed 1.9 points of the 2.5-point gap to learned pairing. One successful example gives no estimate of caption or stylist accuracy.

The earlier compact run took 14.08 seconds for the sample top and 11.31 seconds for the stylist. This run was slower across endpoints, including the single-item scan that bypasses garment segmentation. Host load and cache state were uncontrolled. A separate, untimed Outfit request verified learned segmentation on a public ATR fixture, protection of both previews and the absence of an automatic save.

## Memory and correctness

The previous large-model configuration exhausted Windows commit during the combined workflow. A smaller profile, serial execution and model eviction let that sequence complete. In the extended run, the host started with **5,326 MiB** of uncommitted capacity. The lowest of 269 samples was **1,840 MiB**. The monitor reads the Windows commit limit minus committed bytes roughly every half second, including service startup and teardown.

This is system-wide headroom. It includes other applications and can miss brief spikes. Neither the change in headroom nor a container limit measures process peak RAM. The failed run supplied no comparable completed baseline. The 3B profile remains optional and can still exhaust this machine.

The test checks account access to job IDs, previews and saved photos. It stops and starts the services after saving, then restarts them after the heavy calls. Each time it verifies the original image bytes and rejects a second account. Timing results are written only after the temporary project has been removed.

## Repeat on a configured copy

Use [the setup guide](../README.md#rebuild-the-ml-demo-on-windows) to prepare the sample, demo catalog and weights. Start Docker Desktop. In a fresh PowerShell session from the project root, run the following. The temporary variables satisfy Compose while building the image. The test generates its own credentials, project name and loopback port.

```powershell
$env:PG_PASSWORD = [guid]::NewGuid().ToString('N')
$env:APP_PASSWORD = [guid]::NewGuid().ToString('N')
$env:DS_MODEL_PROFILE = 'compact'
docker compose build web
if ($LASTEXITCODE) { throw 'Image build failed' }
.\.venv\Scripts\python.exe -m tests.test_docker --benchmark --outfit
```

This replaces `reports/api-results.json` after success. The outfit check needs the [ATR cache and parser](ML.md#reproduce). Omit `--outfit` when testing only the earlier stack. On non-Windows hosts the Windows memory section is omitted. Use `--storage-only` by itself for a shorter scan, storage and restart check. Never remove volumes belonging to a real wardrobe.

## Private pilot check

[Pilot results](../reports/pilot-backend-results.json) are from one sequential run on
the Windows laptop with compact CPU inference, two throwaway accounts and
public fixtures. Run `python -m tests.test_docker --pilot --benchmark --outfit`
after [building the local pilot](OPERATIONS.md#private-participant-deployment).
This writes a separate file after cleanup. Use a quiet host and repeat before
drawing conclusions about latency.

| Operation | Observed time |
| --- | ---: |
| First queued single-garment scan including polling | 20.10 s |
| Search over two saved items | 9.21 s |
| FashionCLIP | 8.08 s |
| SmolVLM caption | 11.15 s |
| Compact stylist comparison | 6.20 s |
| List one garment, median / p95 over 30 calls | 24.72 / 28.75 ms |
| Score 32 demo looks with rules, median / p95 over 30 calls | 70.94 / 74.17 ms |

Unlike the historical run, the current hybrid search skips neural ranking
with just one eligible item. The test saves a second garment before timing
search and checks that Redis has at least two entries. The pilot also checks
invitation enforcement, encrypted photo access after two restarts, a separate
two-garment scan, blind choice isolation and follow-up constraints.

The Windows commit margin began at 4,927 MiB. Its sampled minimum was 1,616
MiB over 327 observations. The launcher and pilot test wait up to five minutes
for 4,800 MiB before starting and require 2,600 MiB after startup. The scanner
parent loads the queue while a child imports the ML application only for a job.
These checks reduce risk on a busy laptop. They do not guarantee that memory
will remain available or establish throughput with simultaneous users.
