# DripScript

**A local wardrobe assistant that shows how it chose an outfit.** Scan clothes, correct the labels and ask for a look using items you own. Compare the top two suggestions by garment, score and reason. The optional packing planner finds combinations that fit a luggage weight limit.

[Try the illustrated demo](https://dripscript-wardrobe-demo.ovalvenus512.chatgpt.site) · [Watch the 32-second walkthrough](docs/dripscript-demo.webm) · [Explore the desktop app](docs/SCREENSHOTS.md)

![Today recommends a grey sweater, navy jeans and black loafers from scanned sample clothes](docs/screenshots/today.png)

| Scan a garment | Ask what goes with it | Pack for a trip |
| --- | --- | --- |
| [![Review a sneaker cutout and edit the predicted labels](docs/screenshots/scan.png)](docs/SCREENSHOTS.md#scan-and-review) | [![Ask the stylist for an outfit around black loafers](docs/screenshots/chat.png)](docs/SCREENSHOTS.md#ask-the-stylist) | [![Four days of outfits under a two-kilogram limit](docs/screenshots/trip.png)](docs/SCREENSHOTS.md#plan-a-trip) |

The desktop screenshots use a temporary account with sample clothes. [See the full gallery](docs/SCREENSHOTS.md) for multi-item scans, search, outfit scores, personalization, shopping and wardrobe analytics.

## Try the demo

Pick an occasion, keep the top and browse other combinations. The browser demo uses illustrations and **precomputed** scores from the local ranker for all 32 looks per occasion. It accepts no uploads and runs without a login. Scanning, chat, personal learning and the participant study use the full local app.

To review the [static demo source](docs/sample/index.html) offline, open `docs/sample/index.html` in a browser. After the local ML setup, `python -m backend.export_demo docs/sample/scores.js` rebuilds the score tables from the sample catalog. The illustrations assume the original ten products in their original order.

See [personalization and conversational search](docs/PERSONALIZATION.md) for the rating experiment, tool routing and a reproducible evaluation with simulated feedback.

## Repository guide

| Directory | Contents |
| --- | --- |
| [backend/](backend/) | FastAPI, accounts, scanner inference, recommendations and background worker |
| [web/](web/) | Browser screens, styles and assets |
| [ml/](ml/) | Dataset preparation, training, evaluation and benchmarks |
| [reports/](reports/) | Saved experiment results and dataset manifest |
| [tests/](tests/) | Unit, integration, browser and isolation tests |
| [scripts/](scripts/) | Windows dataset and model downloads |
| [docs/](docs/) | Architecture, experiments, operating instructions and demo |

Run Python commands from the repository root with the project environment active. For example, use `python -m tests.test_desktop` or `python -m ml.evaluate_challenge`. Private data stays in `data/` and trained weights stay in `runs/`. Both directories are excluded from Git.

[Architecture](docs/ARCHITECTURE.md) · [Garment masks and outfit ranking](docs/ML.md) · [Automatic footwear scans](docs/FOOTWEAR.md) · [Local YOLO training](docs/INSTANCE-TRAINING.md) · [Product scan checks](docs/PRODUCT-SCANS.md) · [Classifier evaluation](docs/EVALUATION.md) · [API benchmarks](docs/BENCHMARKS.md) · [Operations](docs/OPERATIONS.md) · [Training](docs/EXPERIMENTS.md) · [Project walkthrough](docs/INTERVIEW.md)

## Desktop app

Open the local [private pilot](http://127.0.0.1:18765/) when Docker is running. Use the pilot account or an invitation from its operator. The standalone launcher below has a different account store. See [operations](docs/OPERATIONS.md) for setup.

- **Today** starts with your own wardrobe. Add a top and a bottom or explicitly choose the illustrated demo. Swap requests pin the other garment IDs and rank the remaining pieces. Ratings are separate for each collection.
- **Wardrobe** supports keyword and semantic search. For a clean cutout, lay one garment flat. Review the scan and switch to Original photo if the mask misses fabric. Saving a cutout retains the original crop for the models. Both are private. Archive first to delete them permanently. Previously saved crops remain unchanged unless rescanned.
- **Stylist** answers questions about your collection and shows the source items. Use Outfit ideas for scored alternatives and the blind comparison for a separate evaluation.
- **Planner** checks purchases, assembles a packing list, and displays matching items and cost per wear. Set a minimum pairing score to filter matches.

The local demo ranks ten catalog photos live. The large outfit views use illustrations because those catalog thumbnails are only 60 × 80 pixels. Your own looks always use your saved images. The sign-in still life is static artwork.

Desktop checks use temporary accounts. Run `python -m tests.test_desktop` for the API, `python -m tests.test_desktop_ui` for local Playwright and `python -m tests.test_desktop_docker` after building the pilot image to exercise an isolated Compose stack. The browser checks require Edge, Playwright and installed model files.

On a configured Windows machine, run **Start-Wardrobe.cmd**, keep its terminal open and create a local account. Save a recovery code in Account. Open **Stylist → Demo wardrobe** to try the following without uploading a personal photo.

1. Ask **“Compare two outfits, no shorts.”** Check that both looks respect the exclusion. Match the bracketed IDs to the garment cards.
2. Turn on **Style preferences & memory** and ask “What can I wear with my black jeans?” Follow with “Keep the top and swap the jeans.” Ask “Why that outfit?” to see the recorded contributions.
3. Vote on a few looks and select **Only unrated looks**. Under **What has the stylist learned?**, try a blind comparison. It needs two unrated outfits that the two rankers order differently.
4. Expand the score breakdown. A score of 80 is a ranking signal, not an 80% approval probability. In **Planner**, reduce the packing allowance and see which combinations still fit.

The Windows launcher prepares the scanner in the background. An immediate upload can still wait for model loading. See [scanner timing and memory settings](docs/PRODUCT-SCANS.md#desktop-performance).

For your own wardrobe, scan a photo and review the crop, brand and fit before saving. Use a close-up of a care label for OCR. A detected logo cannot establish authenticity or country of manufacture.

## What the models learned

| Evaluation | Result | Interpretation |
| --- | ---: | --- |
| [Polyvore Recall@3](reports/conditional-results.json), 1,984 queries | **58.87%** | One recorded bottom and nine same-category alternatives. Random ordering gives 30% in expectation. [Cosine](reports/ranking-dedup.json) reached 51.11% and the original scorer reached 54.18%. |
| [ATR clothing mIoU](reports/parsing-robust-results.json), 1,819 images | **56.17%** | Mean of upper 61.40%, lower 62.44% and dress 44.65%. Other pixels count in the unions but the other class is excluded from the mean. |
| [Product categories](docs/PRODUCT-SCANS.md), 1,050 catalog photos | **0.956 macro F1** | Seven categories including Other. Text prompts scored 0.867. This measures the classifier alone. |
| [Garment types](docs/PRODUCT-SCANS.md#garment-type-classifier), 1,260 catalog photos | **0.850 macro F1** | 13 garment types plus Other. CLIP prompts scored 0.784. A separate 130-photo scanner check improved from 85 to 90 exact matches. |
| [Shoe types](reports/shoe-type-results.json), 720 catalog photos | **0.841 macro F1** | Eight types with labels inferred from listing text. Text prompts scored 0.699. |
| [English routing challenge](reports/challenge-results.json), 32 new prompts | **25/32** | Five abstentions and two wrong routes. Project-authored, with the router frozen. Independent user evaluation is pending. |
| [Blind preference study](docs/PILOT.md) | Pending | The earlier personalization benchmarks used simulated feedback. |

### Explore classifier results

Open [the evaluation dashboard](docs/evaluation/index.html) locally to compare CLIP prompts with the trained classifiers, inspect confusion matrices and sort per-class results. The dashboard reads bundled metrics and works offline.

<details>
<summary>Preview the dashboard on GitHub</summary>

![Garment type confusion matrix with sweatshirt predictions and error breakdown](docs/evaluation/preview.png)

</details>

Check the saved evidence with Python 3.11+ from the project root. The first command recomputes mIoU and classifier macro F1 from the confusion matrices, checks the ranking reports and replays the router. It requires no weights. The second reruns the authored challenge and rewrites its report, so use the frozen source version.

```powershell
python verify_evidence.py
python -m ml.evaluate_challenge
```

To rerun inference and fitting, follow [asset setup](#rebuild-the-ml-demo-on-windows) and [the ML reproduction steps](docs/ML.md#reproduce). Use `python -m ml.evaluate_ranking --strict` for the deduplicated cosine baseline. The [interview guide](docs/INTERVIEW.md) covers decisions and failure cases.

![Accuracy of trained classifiers and zero-shot OpenCLIP on held-out examples](docs/metrics.svg)

A linear classifier on frozen OpenCLIP features reached **96.5% garment category accuracy** across 1,094 held-out catalog images. The same evaluation with text prompts reached 88.6%. Phone photos remain unmeasured. Trouser cuts are harder. Accepting only strong predictions raised cut accuracy from 61.6% to 80.6% while covering just 44.4% of the test set.

Retrieving a recorded pairing cannot establish that a person would prefer it. Across the 1,953 distinct query tops the paired bootstrap interval for the improvement over the original scorer was +2.62 to +6.76 percentage points.

A MobileNetV3 garment parser learns pixel masks from 14,115 public photos. Across 400 held-out two-piece outfits, average split error fell from **18.65% to 10.80%**. Colour agreement with the extractor applied to annotated regions rose from **58.88% to 77.88%**. A manual split overrides the model. [See the segmentation study](docs/ML.md) for stress tests, fallback behaviour and failure cases.

## How it works

![Local Compose architecture with a private queue, scanner and wardrobe storage](docs/system.svg)

- **Scan** uses segmentation, OpenCLIP, trained classifiers, YOLO logo detectors and OCR. The user reviews suggestions before saving.
- **Search and style** combines confirmed labels with visual similarity. A local Qwen model can choose read-only tools. The ranker computes outfit scores. Compact mode formats comparisons directly from the selected items and score contributions.
- **Storage** uses SQLite on Windows. Docker adds PostgreSQL with pgvector, a Redis feature cache and a separate scan worker. The [sequence diagram](docs/ARCHITECTURE.md) follows an upload through a restartable queue.
- **Privacy** uses account-scoped access and encryption for selected fields. The default workflow runs locally. Optional Google Lens lookup sends a crop externally only after Windows owner confirmation. Review [key recovery and limits](docs/OPERATIONS.md#storage-keys) before storing private photos.

## Start from a fresh checkout

For the study, follow the [invite-only local deployment guide](docs/OPERATIONS.md#private-participant-deployment).
The ordinary desktop launcher and default Compose stack allow registration.

Use Python 3.13. These PowerShell commands run checks with synthetic data without downloading datasets or models. Start in the project directory with no external storage variables set.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-api.txt
& $py -m tests.test_isolation
& $py -m tests.test_pilot_access
& $py -m tests.test_durable
& $py -m tests.test_memory
& $py -m tests.test_planner
& $py -m tests.test_inference
& $py -m tests.test_garments
& $py -m tests.test_personal
```

### Rebuild the ML demo on Windows

This path needs an NVIDIA GPU for training, compatible drivers and space for several datasets. Use a fresh working copy. Training replaces local outputs. Review the [data sources and experiment notes](docs/EXPERIMENTS.md) before running it. The project excludes private uploads, credentials, training data and weights.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
& $py -m pip install --no-deps --target .venv\cpu torch==2.8.0+cpu torchvision==0.23.0+cpu --index-url https://download.pytorch.org/whl/cpu
New-Item -ItemType Directory -Force data,runs | Out-Null
.\scripts\download-photos.ps1
.\scripts\download-local-models.ps1 -Compact
.\scripts\download-pairs.ps1
.\scripts\download-parsing.ps1
& $py -m ml.audit_datasets
```

Check the audit result before training. Run these sequentially with the scanner closed.

```powershell
foreach ($step in 'ml.train_photos','ml.train_logos','ml.train_extra','ml.train_fashion','backend.make_demo','ml.train_pairs','ml.train_probes') {
    & $py -m $step
    if ($LASTEXITCODE) { throw "$step failed" }
}
.\Verify-Local.ps1
.\Start-Wardrobe.cmd
```

The commands above build the baseline. Close the launcher and follow [the additional ML steps](docs/ML.md#reproduce) to train and install the conditional scorer and garment parser.

Use `.\Verify-Local.ps1 -Browser` with Edge for the full local UI checks. For Docker, follow [the Compose setup](docs/OPERATIONS.md#local-docker-stack) and [disposable benchmark instructions](docs/BENCHMARKS.md). Docker and Windows use separate wardrobes. This is a local prototype. Keep it on loopback.
