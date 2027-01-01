# Local garment instance segmentation

The web scanner uses the completed Kaggle model for automatic scans when installed. Only public [Fashionpedia images and instance annotations](https://github.com/cvdfoundation/fashionpedia) are used to fine-tune YOLO. The separate [product classifier](PRODUCT-SCANS.md) uses Polyvore. The starting point is the [YOLO11s segmentation checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt). Check dataset and model terms before distributing either.

## Active scanner

Install the verified epoch 50 checkpoint at `runs/kaggle-02/best.pt`. Its SHA-256 is pinned in `backend/instance_scan.py`. Weights are excluded from Git and the source archive. Restart the backend after installing. Set `DS_INSTANCE_SCAN=0` before startup to use the previous scanner. With no usable detections, the scanner tries the optional whole-product check before falling back to the earlier splitter. Thumbnails under 100 pixels on the longest side always bypass both models.

Automatic scans run YOLO locally on CPU at 640 pixels with confidence 0.30. Use one outfit per photo. Shoe masks merge into a single card. Overlapping detections are filtered but duplicates remain possible. The backend keeps up to ten crops. The scanner verifies eligible product and single-mask categories before CLIP estimates subtypes. Review the suggestions before saving. Original predictions lists the segmentation source.

The Kaggle checkpoint matched all categories and counts on 161 of 256 Fashionpedia audit images and the count on 171. On the separate 128-image ATR routing slice the integrated proposal stage detected footwear in 99 of 102 positives with 11 false positives. These are dataset checks. Accuracy on phone uploads may differ.

### Cutout boundary audit

The detector and its confidence setting stay at 640 and 0.30. On the development set, 800 at 0.20 looked promising. On the 120 repeat photos it reduced exact detector category matches from 80 to 76. On the additional 120 it reduced mean mask IoU from 78.10% to 75.05%. The app keeps the original detector.

For Auto detections outside the verified product path, DripScript trims a one-pixel fringe after type and color inference. It restores narrow details such as straps and skips changes that would remove over 15% of a region. It skips photos below 640 pixels on the long side and crops below 16 pixels on either side. This changes the transparency of new cutouts. It cannot recover missed pieces or split merged clothes.

| Fashionpedia set | Original mIoU | Cleaned mIoU | Mask F1 at 0.50, same category | Median cleanup |
| --- | ---: | ---: | ---: | ---: |
| Repeat, 120 photos | 76.09% | 76.61% | 87.95% to 87.95% | 1.47 ms |
| Additional, 120 photos | 78.11% | 78.86% | 90.66% to 90.35% | 1.32 ms |
| Pooled pixels, 240 photos | 76.80% | 77.43% | 89.32% to 89.16% | |

Five of six groups improved in pooled IoU. Shoes gained 1.64 percentage points. Outerwear lost 0.03 percentage points. One fewer instance passed the same-category 0.50 overlap threshold across the two sets.

The [pixel counts and results](../reports/mask-boundaries.json) use the six detector groups. For each group, combine its instances per photo and sum pixel intersections and unions across the split. The mean of the six ratios is mIoU. The mask audit measures the detector and cleanup before any product-specific substitutions. The two 120-photo groups exclude all 60 development photos. Both groups were used to compare settings, so the results are exploratory. Fashionpedia photos include people wearing clothes in varied settings. Personal phone uploads have not been evaluated.

The report also includes one-to-one mask matches within each photo. `typed` requires the same detector category and `any` ignores category. Each score is twice the optimal sum of IoUs divided by the total number of predicted and annotated items. The corresponding `_hits` fields report F1 at IoU of at least 0.50. `exact` checks category counts and `count` checks only total item count.

Run `python -m ml.evaluate_outfit_masks` with the local Kaggle checkpoint and original Fashionpedia validation files. To repeat the development sweep, run `python -m ml.evaluate_masks`. The sweep caches masks in `runs/mask-audit` and evaluates pre-filter candidates. The paired audit uses the CPU scanner, including its layer filter, and writes aggregate results only.

## Reproduce the pilot

Use PowerShell in the project root with the project's CUDA environment and the dependencies in requirements.txt. The download is about 4.14 GB. Large archives, generated training files and checkpoints stay outside Git.

```powershell
$py = ".\.venv\Scripts\python.exe"
.\scripts\download-instances.ps1
& $py -m ml.prepare_instances
& $py -m unittest tests.test_instances tests.test_auto_scan tests.test_garments
& $py -m ml.train_instances
& $py -m ml.evaluate_instances
& $py -m ml.preview_instances "C:\path\to\outfit.jpg"
```

The pilot uses the first 2,048 annotated training photos in archive order. This is a speed-oriented subset, with no guarantee it represents the full collection. The first 256 official validation examples after a seeded shuffle (195) are used for checkpoint and confidence selection. The next 256 are held out for the count check. The official unlabelled test images are excluded.

The six categories are tops, outerwear, bottoms, one-piece garments, shoes and bags. Skirts, pants and shorts are all bottoms. A jacket and the shirt underneath can have separate masks. Each shoe remains an instance during training. The offline preview assumes a single wearer and combines shoe masks into one item. This rule can merge unrelated shoes in group photos. Socks and small accessories are excluded. The model cannot identify brands or trouser cuts.

The conversion reads annotations incrementally and supports polygons and compressed masks. Disconnected contours are joined by a retraced bridge for YOLO polygon labels. Small holes can be lost. The training run uses 512-pixel inputs, five epochs, a batch of six, automatic mixed precision, AdamW, a frozen backbone through layer nine and no data loader subprocesses. Training writes to runs/instances-pilot. An interrupted run with a valid last.pt can be resumed with `ml/train_instances.py --resume`. A completed run is protected against accidental replacement.

## Evaluation

Mask mAP50 averages detection precision across recall levels and classes at a mask intersection-over-union threshold of 0.50. Mask mAP50–95 averages across stricter thresholds as well. Neither is an item-count accuracy.

The [audit](../reports/instance-results.json) selects a confidence threshold on validation by maximizing exact category multiset matches, then count matches, then the threshold. It compares detections to grouped annotation counts. A correct count alone may still include a wrong label. A pair counts as found if at least one shoe was detected. This does not require both shoes to be fully outlined.

The optional ATR comparison uses the same 128 photos as the previous [routing check](../reports/auto-routing-results.json). It merges tops and outerwear and counts distinct supported classes because the reduced ATR cache cannot distinguish layers or bags. This previously inspected slice serves as a regression check. The Fashionpedia holdout provides a fresh comparison. Neither dataset measures performance on personal uploads.

## Pilot results

The [epoch log](../reports/instance-training.csv) records 462 seconds for five epochs on an RTX 4060 Laptop GPU. At epoch five validation mask mAP50 was 70.35% and mask mAP50–95 was 48.19%. Validation selected confidence 0.40.

| Fashionpedia holdout | Result |
| --- | ---: |
| Correct item count | 131/256 (51.2%) |
| Correct category counts | 111/256 (43.4%) |
| Shoe presence precision | 169/171 (98.8%) |
| Shoe presence recall | 169/187 (90.4%) |
| Two annotated shoes with one resulting footwear card | 164/176 |

On the reused ATR slice the candidate got 74/128 broad counts and 59/128 category sets right, compared with 32/128 and 29/128 for the earlier scanner. This comparison uses collapsed clothing families. The earlier scanner can assign a generic route before final classification, so exact family matching is approximate. On a separate close-up check the candidate missed sneakers, both alone and alongside joggers. Keep the live scanner in place pending broader testing on close-ups.

## Full run

Run these commands from the project root with the same CUDA virtual environment. Use a single training process at a time.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m ml.prepare_instances --train 0 --val 0
& $py -m ml.run_full_training
```

The full run uses 45,623 training images, 902 validation images and 256 reserved audit images. It starts from the original pretrained YOLO11s segmentation checkpoint, unfreezes the backbone, and trains at 640 pixels in batches of two, with mosaic augmentation and pinned data-loader memory disabled. The maximum is 50 epochs with early stopping patience of 12. The wrapper runs the separate count audit after successful training. The pilot and production scanner are unchanged.

Check `runs/full-status.txt` for the stage and process ID. For batch progress see `runs/full-training.log`. Per-epoch metrics appear in `runs/instances-full/results.csv`. The weights folder contains `best.pt` and `last.pt` after validation and a separate atomically replaced `resume.pt` for recovery. During the first epoch, first-epoch.pt stores model weights at batch 100 and every 1,000 batches. If interrupted before completing epoch one, run the wrapper without --resume to reuse these weights with a fresh optimizer. The first epoch restarts. Keep the laptop awake and on AC power for uninterrupted training.

If training was interrupted after a completed epoch, first check that the earlier process has ended. Then run `& $py -m ml.run_full_training --resume`. For an evaluation-only retry use `& $py -m ml.evaluate_instances --full`. The evaluation uses the same 256 threshold selection photos and 256 audit photos as the pilot. Treat this reused audit as a regression check. Results go to `instance-full-results.json`. The offline preview command still targets the pilot.

## Targeted fine-tuning

The starting point is the verified epoch-50 Kaggle checkpoint. A mining pass runs it on 1,280 randomly selected **training** photos. Each prediction is compared with the count of annotated garments by group, combining the two shoes. A matching count does not guarantee a clean mask. An image with several errors is counted once, in priority order.

| Mining group | Photos |
| --- | ---: |
| One-piece count differs | 69 |
| Wrong top or outerwear count in a layered outfit | 48 |
| Bag count differs | 46 |
| Other count or category error | 157 |
| Counts match | 960 |

The fine-tune uses the 320 mismatches and 448 randomly sampled matches. It keeps the first 10 layers frozen and trains at 640 pixels with batch size 2 and AdamW for three epochs. The 128 validation photos used to select the checkpoint come from the original validation split. Neither training nor checkpoint selection uses the 240 audit photos.

### Reproduce locally

Use the GPU Python environment, the full Fashionpedia export in `data/fashionpedia/yolo-0-0` and the original checkpoint in `runs/kaggle-02/best.pt`.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m ml.train_targeted --prepare
& $py -m ml.train_targeted
& $py -m ml.evaluate_targeted
```

The selection lives under `data/fashionpedia/targeted-v1`. The training command writes to `runs/targeted-v1` and refuses to overwrite an existing checkpoint. To resume an interrupted training run after a completed epoch, run `& $py -m ml.train_targeted --resume`. The audit compares both detectors with the same confidence threshold, grouping and boundary cleanup. It writes [aggregate results](../reports/targeted-segmentation.json). The audit reuses previously examined Fashionpedia photos, so treat it as a regression check. A fresh phone-photo set would be needed to measure performance for new users.

| Detector result on 240 photos | Original | Fine-tuned |
| --- | ---: | ---: |
| Mean mask IoU | 77.43% | 76.47% |
| Same-category mask F1 at IoU 0.50 | 89.16% | 88.56% |
| Correct item count | 180 | 187 |
| All six-group category counts correct | 166 | 171 |

The candidate fixed eight category sets and broke three. Bags were the only group with higher pixel IoU. Top IoU fell from 81.32% to 79.31%. This experiment measures the detector before the garment-type classifier. The original checkpoint stays active because both mask metrics declined.
