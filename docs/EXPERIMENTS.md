# Training and feature reference

For garment segmentation, camera augmentation and the conditional pairing
model, see [the newer ML study](ML.md). Earlier model descriptions
below document the baselines and their training procedures.

See [the project overview](../README.md) for quick checks and [measured results](EVALUATION.md) for current models. The original Fashion-MNIST and MobileNet experiments below are optional.

Use PowerShell in this directory. Select .venv\Scripts\python.exe in your editor.
The local environment is separate from system Python.

## Repeat the run

    .\.venv\Scripts\python.exe -m ml.train --epochs 1

For a fresh Windows installation with Python 3.13 and a compatible NVIDIA driver:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
    .\.venv\Scripts\python.exe -m ml.train --download

The first download uses torchvision's Fashion-MNIST mirrors. If unavailable, copy
the four gzip files from https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion
to data/FashionMNIST/raw and repeat with --download to verify and extract.

## Experiment

Two convolution blocks classify 28×28 grayscale images into ten garment classes.
Adam, learning rate 0.001, batch size 256, seed 42. The seeded split uses 54,000
training and 6,000 validation examples. The official test split stays reserved.
GPU runs can vary slightly. Each run replaces runs/baseline.pt and runs/validation.json.
The confusion matrix uses true labels as rows and predictions as columns.

This benchmark tests the training pipeline. Phone photos with backgrounds,
multiple garments and different lighting require a separate real-photo dataset.

## Photo classifier

Double-click Start-Scanner.cmd on the configured laptop. Choose a JPG, PNG or WebP
showing one item. Inference uses CPU and stays local. Scores are uncalibrated.
For a command-line check run .\.venv\Scripts\python.exe -m backend.scanner runs/sample.jpg

To rebuild after installing requirements, run .\scripts\download-photos.ps1 from the repository root,
then .\.venv\Scripts\python.exe -m ml.train_photos on CUDA. This replaces runs/photo.pt,
runs/sample.jpg and reports/photo-results.json. Data and model files are ignored by Git.
Source: https://huggingface.co/datasets/ashraq/fashion-product-images-small
Frozen ImageNet MobileNetV3 Small features, 160x160 RGB, new linear classifier,
15 epochs of AdamW. Seed 42. Exact file duplicates removed, up to 800 items per
class, approximately 20% reserved per class. Near duplicates and catalog-specific
backgrounds may inflate validation scores. No independent phone-photo test yet.
Matrix order follows class_f1. This model always picks among the listed classes.

## Phone scanner update
Photo Lab now uses backend/phone.py with local OpenCLIP ViT-B/32 weights from
https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K
Run scripts/download-photos.ps1 for the weights on a fresh setup.
It averages text prompts and four orientations. A gap under 0.02 in cosine
similarity is flagged as a close call (heuristic). The MobileNet results apply only to backend/scanner.py. Phone accuracy has not been established.

## Local colour analysis
Run the final two download commands in scripts/download-photos.ps1 for CLIP and U2NetP
on fresh installations. Preview cutout toggles the display only. Classification
uses original pixels while weighted K-means uses foreground pixels. In Outfit
mode click the waist and rescan. The foreground model can retain skin and
other nearby objects. Lighting affects the estimated RGB values.

## Windows scanner memory
After installing the training requirements, install the separate CPU runtime once:

    .\.venv\Scripts\python.exe -m pip install --no-deps --target .venv\cpu torch==2.8.0+cpu torchvision==0.23.0+cpu --index-url https://download.pytorch.org/whl/cpu --progress-bar off

Photo Lab automatically prefers this directory. Training still uses CUDA.
## Attribute review and local feedback

Open Start-Scanner.cmd, choose a mode, then choose a photo. In Outfit mode
check the waist split before editing. Scan again after adjusting it.
The review tabs show zero-shot OpenCLIP suggestions. A second option means
the cosine scores differ by less than 0.02. Scores are uncalibrated.
Style and season are manual. Choose Unknown for hidden or ambiguous attributes.
For a wrong single-item category, switch to Top or Bottom and rescan.

Save each tab individually. The RGB crop (including any visible face and
background, without source metadata), initial prediction JSON, reviewed
label JSON and UTC review time are kept in data/reviews.sqlite3, table reviews.
Single garments use the entire resized image. The crop SHA-256 is its ID.
Saving identical pixels again replaces the reviewed labels, preserving the first
prediction. Different crops may produce separate records. Keep related photos
in one split for future training. The database is ignored by Git. No automatic
retraining, uploading or review history. Back up the database privately.
## Phase 6 · Local wardrobe

Double-click Start-Wardrobe.cmd. Keep the terminal open while using
http://127.0.0.1:8765/ and press Ctrl+C there to stop. Close Photo Lab first
to avoid loading two copies of the scanner. Accounts are local and the web
server listens on loopback only. Only the owner's default SQLite reviews
table is shared with Photo Lab. Archive hides records only in the web app.
Permanent deletion of an owner crop removes its review from both apps.

### Replacing the frontend

Replace web/index.html, web/style.css and web/app.js. Serve a compiled frontend
from the same origin with assets under /web. No model changes are needed.
FastAPI publishes the contract at /openapi.json and interactive docs at /docs.
Use a single server process. POST /api/scan accepts multipart photo, mode,
optional waist (fraction) and full (boolean). It returns temporary garment
IDs, images, suggested labels, alternatives and menu choices. Save a draft
via POST /api/drafts/{id} with its complete labels dictionary as JSON.
The web client uses the durable queue. Encrypted previews expire after
30 minutes or eviction after ten crops. The synchronous API still keeps
temporary drafts in RAM only. Exact repeats update
labels. GET /api/items supports q (all words), part and archived. PUT
/api/items/{id} replaces labels while preserving predictions. PUT
/api/items/{id}/archive?archived=true or false toggles visibility. DELETE
/api/items/{id} requires the item to be archived. Photos may include faces.

### Verification

Run .\.venv\Scripts\python.exe -m tests.test_wardrobe with Edge installed,
runs/sample.jpg and local scanner weights. Uses a disposable SQLite file.
## Semantic search
Select Semantic to filter exclusions before ranking. The image score uses
local OpenCLIP cosine similarity plus 0.08 times the fraction of query terms
matching labels. The final order combines this with a field-weighted BM25
ranking using reciprocal rank fusion. See [language tools](PERSONALIZATION.md).
GET /api/search?q=... supports part and archived. Scores are relative, not
probabilities. It returns eligible pieces even for weak matches. The app
supports explicit exclusions such as “no shorts”. Image vectors are cached in memory.
Open a saved card to enter Brand, Purchased from and Made in from a tag or
receipt. They are manual fields, searchable in Keywords mode. No photo API.

## Offline care labels
Open a saved garment, choose a close-up in Scan a clothing tag, check the
recognized lines, select suggestions and Save changes. POST /api/tag accepts
multipart photo and returns lines plus suggestions. Local RapidOCR handles
printed text. English rules suggest explicitly labeled brands, size, country,
product code and recognized fiber blends totaling 100%. Stylized logos and
unlabeled brands may need manual entry. Purchased from is always manual.
Tag photos and raw lines are not written to the wardrobe database.

## Optional local analysis on a saved item

Restart Start-Wardrobe.cmd and open a card. Find logos and Check type suggest
values. Select a suggestion and save to change the record. Describe generates
a temporary caption. It can hallucinate. Check a visible tag before recording
a brand. The checks use separate sequential CPU processes and can take a
minute. The vision worker temporarily writes a resized crop to a temporary folder in data.
These local checks use no API keys. The optional online lookup is separate.

### Rebuild on Windows
Run the normal setup including CPU wheels and the two catalog shards.
Run .\scripts\download-local-models.ps1 -Compact from PowerShell on a fresh install. Allow
several GB. With the scanner closed, run these commands one at a time.

    .\.venv\Scripts\python.exe -m ml.train_logos
    .\.venv\Scripts\python.exe -m ml.train_fashion
    .\.venv\Scripts\python.exe -m backend.local_vlm

The training commands replace the corresponding model outputs.
Only load trusted checkpoints. Keep data and runs local. Check model and
dataset license terms separately before distributing weights or images.

### Experiment notes

* ml/train_logos.py fine-tunes YOLO11n with 10 layers frozen, 384 px, 12 epochs,
  seed 42. First shard of https://huggingface.co/datasets/VieVie31/LogoDet-3k
  only. Groups capped at 100 images after byte deduplication. 380 train and
  97 validation, including 20 validation backgrounds. Class IDs 21, 53, 328,
  332, 387 and 388 (both New Balance). See reports/logo-results.csv. The original threshold was 0.55. A match alone cannot verify authenticity.
* ml/train_fashion.py freezes https://huggingface.co/patrickjohncyh/fashion-clip
  and trains a linear head for 30 epochs on 12 balanced catalog classes.
  160 train and 40 validation per class. See reports/fashion-results.json. This split
  differs from the MobileNet experiment. Neither validates phone-photo accuracy.
* In full mode backend/local_vlm.py runs the pretrained Q4_K_M build from
  https://huggingface.co/Mungert/Qwen2.5-VL-3B-Instruct-GGUF with llama.cpp
  b13578. No VLM training. Results depend on photo quality and cropping.
* POST /api/items/{key}/inspect/{method} accepts logo, fashion or describe.
  No request changes stored labels. Workers use a timeout and release memory
  after each request. OCR and the original scanner remain independent.

## Optional online visual matches
Run Setup-SerpApi.cmd in Windows and click Paste, then Save key in the masked form.
The local data/serpapi.dpapi file is encrypted for your Windows user. Delete it
to disconnect or rerun setup to replace it. Never commit credentials.
Restart Start-Wardrobe.cmd. Open a saved card and select Find online.
Only on confirmation can the app send the saved crop (including faces) to
SerpApi's Image API and search Google Lens visual matches in India. Results
are cached in SQLite for 24 hours. Local limit of 50 uncached attempts per
calendar month, including failures. Other account usage is separate.
Run .\.venv\Scripts\python.exe -m tests.test_lens for offline mocked tests.

## Additional brand detector
Run the first logo training procedure before ml/train_extra.py. The extra run
uses both shards fetched by scripts/download-local-models.ps1.

    .\.venv\Scripts\python.exe -m ml.train_extra
    .\.venv\Scripts\python.exe -m ml.evaluate_logos

The original detector remains active. The second model adds 12 labels,
including grouped variants (see ml/train_extra.py). Rebuilding the dataset
requires a fresh data/detection_extra directory. See reports/extra-training.csv,
reports/extra-metrics.json and reports/logo-comparison.json. Thresholds were chosen with
validation data. Evaluation uses two batched square-padded views per image
before OCR, so counts may differ from single-photo inference. Old and new
annotations do not cover every other brand. Cross-detector conflicts measure
potential interference, not proven errors. The default thresholds are 0.55 for the first detector and 0.80 for the extra detector. Calibration overrides seven brands in backend/logo_models.py, with New Balance at 0.75 and six others at 0.55. Unaccepted detections scoring at least 0.60 may appear for review.
No held-out wardrobe photo accuracy is claimed.

## Outfits · Phase 8

Open Outfits and choose your wardrobe or the separate local demo. A top and
bottom are required. Shoes are included when available. Use Require shoes
to refuse incomplete looks. Choose weather manually or name hot, cold or
a temperature such as 35 degrees in the prompt. Exclusions are simple label filters like "no jeans, avoid red".
Check the parsed exclusions. Missing or incorrect labels can affect filtering.
Select Why this score to see weighted contributions. Scores compare candidates
for this request. They are neither probabilities nor a universal style scale.
Up to 30 tops, 30 bottoms and 12 shoes are considered, shortlisted by relevance
when available. The first six different top-bottom pairs are shown.

AI + rules uses frozen OpenCLIP embeddings, a learned top-bottom compatibility
score relative to eligible pairs, and visual prompt relevance relative to each
category. Rules only skips both neural signals and the personal model.
Available weights are renormalized to 100. Heuristic weights, color families,
fit preferences and formality estimates in backend/outfits.py are experimental.
Shoes participate in outfit scoring but not the learned pairing model.
Like or dislike and regenerate. Click the same vote to undo. Votes affect the
exact combination immediately on regeneration. After 12 distinct ratings
with at least four of each kind, a regularized logistic model fits item and
attribute features on demand. Demo votes are separate. See the
[simulation and blind comparison protocol](PERSONALIZATION.md)
for the trade-off between stable and shifting preferences. There is no
measured user benefit yet.
POST /api/outfits and /api/outfits/vote are documented at /docs.

### Rebuild and evaluate
With existing local CLIP weights and catalog data, run python -m backend.make_demo, then
scripts/download-pairs.ps1 and python -m ml.train_pairs. The latter uses CUDA. Remove the
features cache before changing data, split parameters or the visual encoder.
Data source https://huggingface.co/datasets/Stylique/Polyvore/tree/main/disjoint
The archive stays in data. Do not publish its images with the repository.
Single-top single-bottom outfits only. One negative is formed by swapping
bottoms within category, skipping known pairs in that split. Sample splits
are filtered to prevent repeated item IDs across splits. Similar images under
different IDs can remain. Fit a regularized pairwise logistic scorer on elementwise
products and absolute differences of frozen visual features. Select penalty by
validation pairwise accuracy. See reports/pair-results.json. This comparison measures
the learned pair scorer alone against image cosine similarity. It does not
measure full outfit quality, shoe compatibility or personal preference.
Run python -m tests.test_outfits --ai and python -m tests.test_outfit_ui for isolated workflow checks.
## Style board
Open Outfits > Style board. Import local photos or a ZIP (12 MB per submitted
file, 100 references total). No direct Pinterest integration. Duplicates are
checked by hashing the normalized JPEG. The inspiration table stores resized
images and local OpenCLIP vectors. Remove deletes a reference. The toggle
allows comparison with and without the board. Mean cosine similarity to up to
three nearest references is normalized within each garment category and
weighted by 30 before score normalization. This is retrieval, not retraining.
Demo garments can use the same board, with separate outfit votes.
## Ask your stylist
Outfits > choose a wardrobe > Ask your stylist. POST /api/stylist accepts
question, demo and inspiration. The assistant uses local CLIP retrieval
and Qwen with bounded, read-only tool selection. Score comparisons use
actual ranker outputs. Numeric citations are checked against supplied item
IDs. Generated descriptions may still be wrong. Questions are independent
unless you enable memory in Outfits. Run python -m tests.test_stylist to check fallbacks.

## Planner · Phase 9
Close the old server and relaunch Start-Wardrobe.cmd. Select Planner and
choose My wardrobe or Demo wardrobe. Requires the pairing weights and SciPy.
POST /api/intelligence builds a top-bottom graph with the same scoring
components as Outfits, including relative visual compatibility, but without
shoes, a prompt or a style board. Default threshold 65 is adjustable.
Scores can shift with inventory. The purchase preview scores existing and
proposed pairs on a shared scale, without saving the scan. A first match is
a previously disconnected garment. CLIP cosine >= 0.88 flags possible
redundancy. Alternative colors are what-if changes to the color term only.
These are heuristic suggestions. The graph supports up to 30,000 pairs.

Pack a trip uses SciPy MILP to maximize distinct qualifying pairs up to the
requested days, minimize packed grams and break ties by summed score.
Rewears are allowed and a garment's weight counts once. The time limit is
five seconds. The clothing allowance excludes luggage, shoes and accessories.
Weights default to type estimates. Enter measured grams, price in INR and
wear count through analytics or PUT /api/items/{key}/usage. A blank weight
restores the estimate. Cost per wear requires a price and positive wear count.
Analytics excludes unknown wear counts from least worn. No wear is inferred
from a rating. Run python -m tests.test_planner and python -m tests.test_planner_ui for checks.
