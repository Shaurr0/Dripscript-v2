# How the scanner chooses a category

A detector can outline a sneaker well and still call it a bottom. The old scanner then offered only bottoms, so the next model could choose Joggers without ever considering Sneakers. The Kaggle [segmentation model](INSTANCE-TRAINING.md) learned six groups. It never learned separate Sneaker and Loafer classes.

## What happens on Auto

1. YOLO locates clothing. The instance scanner combines shoe masks and suppresses overlapping duplicates. It drops a weak, sparse fragment only beside a much larger, high-confidence garment of the same kind.
2. On a product-like photo, the optional product classifier checks the entire image. It uses two views from the local OpenCLIP encoder. The shorter side must be at least 160 pixels. Normally at least 75% of the perimeter of a 48 by 48 preview must have every RGB channel at 225 or higher. A single mask can also qualify with 60% if all four 2 by 2 corners have every channel at 245 or higher. With two masks, only a footwear match on the whole photo and on both crops can merge the cards. Three or more masks bypass this check.
3. For the original 75% background check, a single detector score below 0.80 permits an alternative product group with a score gap of at least 0.20. The new corner check always uses the original stricter margin. A confident single product keeps the original mask when there is one. A missed product or a verified shoe pair uses the whole image and the foreground remover. The classifier abstains on Other and on small differences between its top two scores.
4. If the product check abstains and there is one mask, the scanner compares broad categories using the same crop embeddings as the type classifier. The required cosine gap is 0.035 with an agreeing category probe and 0.055 without an accepted probe. A conflicting accepted probe blocks that switch. A separate bag prompt check needs a 0.035 lead and a weak or generic family match. Changing a one-piece prediction to a top requires agreement from the CLIP crop, the category probe and the product head on that crop. Multiple garments keep their individual detections. If neither model finds an item, the earlier splitter runs.
5. The chosen category controls which types are considered. Open **Original predictions** to compare it with the original detection. The score differences are model-specific and do not represent probabilities.

## Results and limits

| Check | Comparison | Result |
| --- | --- | --- |
| Single-mask category on Polyvore validation products | Detector vs crop check | 63 to 98 correct out of 110 |
| Correct category and exactly one card on a separate Polyvore test sample | Crop check and fallback vs adding the whole-product classifier | 95 to 108 correct out of 120 |
| Exact category counts on 256 Fashionpedia outfit images | Filtered detector proposals vs both checks | 175 correct before and after |

The first check uses the second deterministic block of 20 products per group. Four images had no mask and six had several. Only this check excludes them. The second check includes all 120 products, with 20 per group. It measures the selected category before subtype prediction. Three of the 108 correct groups still had an unknown subtype. A correct Footwear result can still be the wrong shoe style.

| Product group | Without whole-product check | With it |
| --- | ---: | ---: |
| Top | 15 | 15 |
| Bottom | 19 | 20 |
| Outerwear | 11 | 18 |
| One piece | 15 | 16 |
| Footwear | 17 | 20 |
| Bag | 18 | 19 |

The whole-product check accepted 98 of 120 photos and corrected 13 mistakes with no new category errors in this sample. An earlier, less conservative version lost four correct results in a separate development block. That motivated a higher precision target. Both blocks come from the classifier evaluation pool, so this is a regression check. The outfit audit includes 27 single-mask photos and three bright backgrounds. Neither new check changed any outfit category. This audit uses the actual CPU mask filtering on resized images, which differs from the original raw detector box audit of 161/256.

A lower-body stress test selected 53 of the same 256 outfits with one bottom and visible footwear. Ground-truth boxes defined the crop before scanning. The scanner returned exactly one bottom and one footwear group on 44/53. Five cropped skirts were classified as one-piece garments. They remain errors in this count. The review now flags one-piece masks that meet the upper photo boundary and offers skirt, dress and jumpsuit choices. The five affected photos triggered this warning. The other four errors included two extra garments and two missed garments.

Phone photos, challenging lighting, cropped bodies, mixed piles and lookalike subtypes still need independent testing. The checks cannot restore missing pixels or repair older wardrobe entries.

## Larger category audit

The development sample had 30 Polyvore products per group. Eight of 15 errors involved one-piece garments. The two new checks corrected two dresses and a bag, moving the strict result from 165/180 to 168/180. The separate test below used 60 items per group from the existing test feature pool, excluding validation IDs and the previous two 20-item blocks. Both samples were drawn from existing classifier evaluation data.

| Exactly one card with the listed group | Before | After |
| --- | ---: | ---: |
| Top | 47 | 47 |
| Bottom | 51 | 51 |
| Outerwear | 47 | 48 |
| One piece | 45 | 47 |
| Footwear | 59 | 59 |
| Bag | 59 | 60 |
| Total | 308/360 | 312/360 |

Four corrections and zero observed regressions are a small gain. Seven outerwear and seven one-piece products still went to Tops. Another 26 photos returned multiple cards. In 22 of those the listed group was among them. A listing can show a model wearing several items, so this strict metric penalizes some useful detections. Counting the target anywhere gives 330/360 before and 334/360 after. This tests category routing and count, without scoring individual styles, colour, brand or pixel boundaries.

The audit runs the desktop detector, product gate and any necessary fallback. It skips downstream attribute work when the family is already known and replays images eligible for a change, verifying that detection groups and scores match. The separate Fashionpedia check screened 902 validation photos after the first 256. Eight passed the background filter and neither new branch changed a decision. This is a narrow safeguard against changing outfit scans.

```powershell
& .\.venv\Scripts\python.exe -m ml.audit_product_routing
& .\.venv\Scripts\python.exe -c "from backend import wardrobe; from ml import evaluate_product_guard as guard; guard.main(True)"
```

## Garment type classifier

Open [the offline dashboard](evaluation/index.html) in a browser from a local checkout. Choose a dataset, switch between CLIP prompts and the trained classifier, then select a matrix row to see where its mistakes went. [Preview the dashboard](evaluation/preview.png) on GitHub.

The model reuses the two whole-photo image embeddings already computed by the product check. A regularized linear classifier predicts six tops (T-shirt, tank, sweater, sweatshirt, hoodie and shirt), four bottoms (jeans, shorts, skirt and leggings), three outerwear types (jacket, coat and blazer) and Other. The frozen image encoder and YOLO weights stay unchanged.

### Benchmark

Polyvore category IDs and listing terms supply weak labels. For example, the shirt group includes blouses and the jeans group combines several cuts. Other includes examples such as tunics, cardigans and trousers. These labels can be noisy. Listing text never enters the image encoder. The official splits are filtered for overlapping item IDs, and duplicate 32 by 32 RGB thumbnail hashes are excluded. Each of 14 classes supplies 160 training, 30 validation and 90 test photos.

The training script selects the ridge penalty by validation macro F1. It chooses the smallest tested score gap meeting 90% accuracy among accepted validation decisions, including Other. This target does not guarantee 90% on new data. Of 1,260 test photos, 1,123 cleared the margin and predicted a named type. Of those, 997 matched the listing.

| Same 1,260 test images, all decisions | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Fixed CLIP descriptions | 78.7% | 0.784 |
| Trained classifier | 85.6% | 0.850 |

Sweatshirt F1 rose from 0.58 to 0.84. Tank and blazer F1 fell slightly. The model confused 12 of 90 jackets with coats and nine with blazers. See the [full report](../reports/garment-type.json).

### Scanner behavior

An early 104-photo check found two gains and two regressions when the classifier could freely replace supported labels. The scanner now requires the product group to agree. It fills an unknown type or breaks a close call only when the crop already offered that alternative and the classifier margin is at least 0.30. The original crop vote remains in the review evidence. Other, missing weights, multiple separate products and specialized labels such as Henley keep the original path. Jeans cuts still use the existing fit logic.

On a separate 130-photo subset, exact single-card matches rose from 85 to 90. The new head contributed to 84 results, correcting three blazers, one tank and one coat with no observed regressions. Eleven photos had the wrong number of cards. The [scanner report](../reports/garment-scanner.json) uses a small subset of the same catalog benchmark. It cannot establish accuracy on user photos.

### Reproduce

Start from the project root with the local [scanner assets](#training-and-reproduction) and installed product-family and instance weights. The evaluation reads the candidate first. Its sample uses ten held-out photos per named class and excludes the earlier eight per class. It compares the final type against the original prediction recorded before the new rule. Extra or missing cards count as errors.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m ml.train_types
& $py -m ml.evaluate_types
& $py -m ml.build_dashboard
& $py -m unittest tests.test_garment_types
Start-Process .\docs\evaluation\index.html
```

To enable the reviewed candidate, copy `runs/garment-type-candidate.pt` to `runs/garment-type.pt` and restart the app. Set `DS_GARMENT_TYPES=0` before launching to disable this classifier. Rebuild `data/polyvore/garment-type-v1.pt` when changing labels, splits, prompts or encoders. The dashboard uses aggregate reports and requires no accounts, model files or internet.

## Shoe types

The shoe classifier reuses the whole image vector when a product is accepted as footwear. It weighs eight shoe types and abstains below a validation-selected margin of 0.2577. The existing crop suggestion is still available under **Original predictions** if they disagree. The preview can restore small dark holes enclosed by a product mask on a bright background. The RGB pixels stay unchanged.

Polyvore listings mentioning exactly one supported shoe type in the title and URL supplied weak labels. The training set contains 85 photos per class, validation 17 and test 90. Listing text never enters the image classifier. It can still supply noisy labels. [Eight-class results](../reports/shoe-type-results.json) show test macro F1 of 0.841 against 0.699 for eight CLIP prompts. The classifier got 454 of 481 above-margin choices right out of 720 test images.

On an 80-image subset with the rest of the scanner running, 45 exact types became 60. The new model participated in 53 scans, and two photos still had the wrong item count. Flats and slippers were missing from the old type menu and accounted for eight of the 15 extra hits. On the six previously available types, the result changed from 45/60 to 52/60. This small check uses the same listing-derived labels.

## Saving a correction

On an exact RGB crop match, the review carries over non-unknown fields the account changed from its saved prediction, plus a saved brand. Recheck the fields before saving. Saving replaces the current prediction, evidence and labels together while retaining the first prediction inside the encrypted record for evaluation. A changed crop gets a different ID. No previous wardrobe entries are rewritten during installation.

## Colour and preview checks

The app rechecks a grey colour only for a verified footwear product with a foreground mask. Brightness percentiles help distinguish white shoes in shadow and black shoes in strong light. The review still offers the original grey suggestion if the decision changes. The displayed colour name can differ from the exact sampled shade.

A separate test used the local fashion catalog shards, excluding duplicate thumbnail hashes. The rule was developed on 450 photos, then evaluated on another 450. This test uses the foreground remover directly, so it isolates colour naming from category and mask quality elsewhere in the app.

| Catalog colour | Baseline | With the rule |
| --- | ---: | ---: |
| White | 80/150 | 105/150 |
| Grey | 138/150 | 127/150 |
| Black | 14/50 | 29/50 |
| Beige | 36/50 | 36/50 |
| Silver | 0/50 | 0/50 |
| Total | 268/450 | 297/450 |

This improved 40 decisions and lost 11 correct greys. The existing palette has no separate silver label. Metallic finishes and lighting remain limitations.

## Desktop performance

The optional text cache stores 20 fixed public label menus in `runs/scan-text.safetensors`. Runtime checks the CLIP file digest and looks up the exact ordered prompt list and templates. An unavailable or stale entry falls back to local text encoding. No uploads, account IDs or chat messages enter the cache. Regenerate it after updating the model, tokenizer or templates.

The Windows desktop launcher prepares the existing CPU models in the background. The scanner can start an upload between loading stages. The local queue wakes on commit, retaining its timed checks for restarts and other processes. The models use memory earlier, while the app is idle. Preparation skips machines reporting under 3 GiB of available physical memory or commit headroom, external scanner mode and shared memory locks. Set `$env:DS_PRELOAD_SCANNER = "0"` in PowerShell before launching to keep lazy loading.

### Immediate uploads

On Windows CPU, the scanner loads only the visual weights when the local ViT-B-32 checkpoint matches the pinned SHA-256 and the base label bank is available. It keeps the 224 px preprocessing, all 12 transformer blocks, FP32 math, every image view and the existing YOLO, logo and classification steps. Missing menu entries and free-text retrieval can still incur the full OpenCLIP startup cost. Once loaded, the full model replaces the image-only cache. Other checkpoints and CUDA use OpenCLIP directly.

Three paired runs on the same Windows laptop used a fresh Python process for each run, preload enabled and no delay between registration and uploading the sneaker photo. Each pair ran full OpenCLIP first. The OS file cache was not cleared. Times cover upload through queue completion, excluding server startup, registration and browser rendering.

| First upload | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| Full OpenCLIP | 11.36 s | 12.22 s | 35.91 s | 12.22 s |
| Visual tower with cached menus | 6.22 s | 8.35 s | 6.92 s | 6.92 s |

The median fell 43%. Five sample images (sneakers, jeans, loafers, sweater and one outfit) produced seven identical item fingerprints across all six runs. This measures agreement on these inputs. It does not establish classification accuracy on unseen photos.

Run the exact tensor check in a fresh desktop process with the local weights. Recheck it whenever upgrading OpenCLIP, PyTorch or torchvision.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:DS_CHECK_CLIP = "1"
& $py -m unittest tests.test_fast_clip
Remove-Item Env:DS_CHECK_CLIP
```

### Earlier background loading measurements

| First upload in a new process | Before preload | With preload only |
| --- | ---: | ---: |
| Browser, after preparation in the updated app | 17.2 s | 2.5 s |
| Queue, immediately after registration | 22.24 s | 21.58 s |
| Queue, 22 seconds after registration | Unmeasured | 2.04 s |

These are individual local measurements with the same sneaker sample. The browser includes the review UI and its polling interval. The queue test polls every 100 ms. In the updated browser test, preparation completed 8.34 seconds after the welcome screen appeared. In a separate queue run it took 18.23 seconds from scanner startup. Preparation overlaps sign-in and choosing a file. An immediate upload still waits for the remaining imports and weights. A low-memory machine or larger photo may take longer.

To compare identical local samples, start each command as a new process. The benchmark uses disposable local accounts and prints elapsed upload-to-result time plus a fingerprint per item covering labels, evidence, the original crop and the display image. Compare the fingerprints in order, excluding timings. Use the same photos and installed weights in each run.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:DS_FAST_SCAN = "0"
& $py -m ml.benchmark_scan_startup --preload runs/sample.jpg
Remove-Item Env:DS_FAST_SCAN
& $py -m ml.benchmark_scan_startup --preload runs/sample.jpg
& $py -m ml.benchmark_scan_startup --preload --delay 25 runs/sample.jpg
& $py -m unittest tests.test_scan_startup tests.test_inference
```

## Training and reproduction

[Classifier results](../reports/product-results.json) include class counts, confusion matrices and per-class scores. The training script reserves Polyvore test item IDs first, then validation, then training. It skips duplicate hashes of 32 by 32 RGB previews across sampled splits. Similar views of the same style may remain. A frozen ViT-B-32 encoder feeds a centered linear ridge classifier. The penalty maximizes validation macro F1. No private uploads or user corrections enter this training set.

The product classifier used 4,900 training, 1,050 validation and 1,050 test photos across six clothing groups plus Other. Macro F1 on the seven-way test was 0.956 against 0.867 with seven text prompts. With a 99% validation accuracy target on accepted examples, the selected margin was 0.4227. On test, 910 of 924 above-margin choices were correct, including Other. The app separately rejects Other and checks the background. These numbers describe a classifier on catalog images.

Use PowerShell from the project directory with the local dependencies, CLIP checkpoint, category probes, Kaggle detector and foreground model installed. Training expects `data/polyvore/` with `images.zip`, `polyvore_item_metadata.json`, `train.json`, `valid.json` and `test.json`. The outfit audit uses the [Fashionpedia](INSTANCE-TRAINING.md) validation annotations and archive.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m ml.train_products
& $py -m ml.train_shoe_types
& $py -m ml.prepare_scan_text
```

The first run caches embeddings under `data/polyvore/`. Regenerate the corresponding feature cache if you change the encoder, data, labels, prompts or preprocessing. Review the candidates in `runs/`. The product comparison reads the candidate directly and the crop verifier uses the installed head. Use matching versions when comparing results. To install for the first time and check the active weights, run the commands below.

```powershell
Copy-Item runs/product-candidate.pt runs/product-family.pt
Copy-Item runs/shoe-type-candidate.pt runs/shoe-type.pt
& $py -m ml.evaluate_scan_routing --follow-up
& $py -m ml.evaluate_product_scan
& $py -m ml.evaluate_product_guard
& $py -m ml.evaluate_closeups
& $py -m ml.evaluate_shoe_types
& $py -m ml.evaluate_neutrals
& $py -m unittest tests.test_auto_scan tests.test_instances tests.test_instance_scan tests.test_scan_experience
```

The colour check uses the two local fashion catalog Parquet files under `data/`. Once the script saves foreground statistics, `--cached` replays the colour decisions without repeating segmentation.

Restart the local backend and any separate scanner worker after installation. Set `DS_PRODUCT_SCAN=0` before startup to disable the whole-product check, or `DS_INSTANCE_SCAN=0` to use the earlier splitter. Model files and datasets stay local.

## Worn outfits

When Auto finds multiple pieces, a small linear classifier checks uncertain type predictions against masked clothing from Fashionpedia. It reuses the two OpenCLIP views already computed for the crop. It compares only the types that fit the detected region, so a bottom can become Pants, Shorts or Skirt but never Dress. It fills an uncertain type, and replaces a different one only on a clear vote. For a broad answer such as Pants, the crop's alternative or OpenCLIP's highest-ranked matching type supplies the specific label. Kurta predictions never change because Fashionpedia has no kurta label. The scan review shows the original prediction when a label changes.

The classifier learned from 75,838 annotated crops across the full training split. An earlier version used 3,424 crops from 2,048 photos. The training method and vote margin were chosen on 899 official validation photos outside the test set. A 60-photo development check exposed 23 item-count mismatches. Four photos labeled with a skirt and no dress returned a dress. Changing labels alone cannot correct those missing or combined regions.

| Holdout measure | Original | Earlier classifier | Current classifier |
| --- | ---: | ---: | ---: |
| Matched categories out of 325 annotated items | 224 (68.9%) | 231 (71.1%) | 253 (77.8%) |
| All categories and counts correct out of 120 photos | 52 (43.3%) | 55 (45.8%) | 64 (53.3%) |

Compared with the original predictions, 26 photos gained a match and two lost one. On the other 120 reserved photos, which had not been used for this classifier, matches rose from 243 to 268 of 327 and fully correct photos from 54 to 64. The kurta rule was added after these photos were first scored. It lowered the result slightly. The largest gaps in the table's photos were 14 missing tights and 14 extra pants predictions. The evaluation counts errors by photo and cannot link a particular missed item to a specific extra prediction.

The [paired report](../reports/worn-outfits.json) uses 120 separate photos from the 256-image Fashionpedia detector audit split. The evaluator runs Auto once and uses the saved pre-correction type for the baseline on the same masks. It groups labels at dataset granularity, counts a pair of shoes once and requires matching counts for every category for an exact photo. It counts unsupported categories such as tights as misses. These scores do not measure mask overlap, specific types such as Tank or Chinos, individual shoe styles, fit or accuracy on personal phone uploads.

To reproduce with the local Fashionpedia archives and scanner weights, run the following from the project root. The first command exports every training photo if needed.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m ml.prepare_instances --train 0 --val 0
& $py -m ml.train_worn
& $py -m ml.evaluate_outfits
& $py -m ml.evaluate_outfits --holdout
```

Training writes `runs/worn-type.pt`. Restart the app and worker to load it. Set `DS_WORN_TYPES=0` before startup to disable this check. Missing weights also leave the original predictions unchanged.
