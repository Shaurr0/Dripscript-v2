# Garment segmentation and outfit retrieval

## What changes for someone using the scanner?

Use **Add clothes** and select a photo. The web scanner checks whether separate regions contain different garment families and returns one review per detected item. The [footwear experiment](FOOTWEAR.md) adds a separate parser for visible shoes. The legacy Outfit API still accepts a waistline. Saved crops remain rectangular and may include faces or surroundings.

### Data and model

The [ATR mirror](https://huggingface.co/datasets/mattmdjaga/human_parsing_dataset) provides 17,706 public photos paired with pixel annotations. The [download script](../scripts/download-parsing.ps1) pins a revision and validates both shards. Only the generated metrics and source code belong in version control. Review dataset and model terms before redistribution.

[Preparation](../ml/prepare_parsing.py) resizes each example to 128 × 192, uses nearest-neighbour sampling for labels and drops 18 repeated RGB thumbnails. A SHA-256 thumbnail bucket assigns 14,115 images to training, 1,754 to validation and 1,819 to testing. This is a local split of two public shards. Identical thumbnails cannot cross splits. Related outfits, people and scenes may still overlap.

| Training target | ATR codes |
|---|---|
| Upper garment | 4 |
| Lower garment | 5 and 6, including skirts and pants |
| Dress | 7 |
| Other | Remaining labels including skin, hair and accessories |

The [network](../backend/garment_net.py) combines four MobileNetV3 Small feature scales with a pixel decoder. The backbone starts from ImageNet weights. All layers update using AdamW, weighted cross-entropy and a soft Dice loss. Training uses mixed precision on the RTX 4060, batches of 64, flips, translated crops, changes in exposure and tint. The [first training run](../reports/parsing-training.json) selected epoch 9 of 10 by validation mean intersection over union (mIoU). IoU divides the overlap of predicted and annotated pixels by their union. The reported mean weights upper, lower and dress equally and excludes background.

![Comparison of two segmentation checkpoints](stress.svg)

The [first stress test](../reports/parsing-stress.json) exposed a sensitivity to dim photos. A [second run](../reports/parsing-robust-training.json) fine-tuned the selected model for five epochs with more varied exposure, channel balance, blur and synthetic noise. A candidate had to stay within 0.005 clean mIoU of the first checkpoint and gain at least 0.05 on the dim validation variant. The best qualified checkpoint maximized their average. Dim validation used 40% brightness and noise with standard deviation 0.03 on a 0–1 scale.

In the [repeat stress test](../reports/parsing-robust-stress.json), dim photos used 35% brightness and noise with standard deviation 0.035. Mean IoU rose from 35.1% to 51.1%, and blur improved from 47.6% to 51.3%. Clean mIoU slipped from 56.5% to 56.2%. The same images motivated this follow-up study. Treat the improvement as exploratory until verified with independent camera photos.

### What counts as a useful mask?

On all 1,819 test images, the installed parser reached **56.17% clothing mIoU**. Pool pixel counts across images, divide true positives by the union of predicted and labeled pixels for each category, then average upper (61.40%), lower (62.44%) and dress (44.65%) equally. Background and other pixels still contribute mistakes. The 400-image split evaluation below answers a separate question.

The [decision code](../backend/garment_masks.py) checks area, vertical ordering, dress coverage, confidence and overlap. Each piece must cover at least 1.2% of the image. The threshold on mean winning pixel scores is 0.70 for each piece. This score is uncalibrated. The split minimizes the average of two error rates, the fraction of top pixels below the line and the fraction of bottom pixels above it. A dress or a single piece can still be misread as a two-piece outfit.

The installation check requires at least 90% precision and 50% recall on validation for recognizing two visible pieces. A two-piece reference requires each garment to cover at least 1.2% and dress pixels below 5%. It also requires positive lower bounds for both split and colour gains on 160 randomly ordered eligible validation images. Effect intervals are paired percentile bootstrap estimates from 2,000 image resamples.

On [1,819 held-out photos](../reports/parsing-robust-results.json) the final model identified 951 of 1,244 eligible outfits and accepted 108 additional images outside that definition. Precision was **89.8%**, slightly below the 90% validation target, and recall was **76.4%**. The validation gate passed at 93.0% precision and 78.9% recall. A human should still check the proposed waist. Dresses were the hardest class at 44.7% IoU.

| Same 400 eligible test photos | Existing heuristic | [First parser with fallback](../reports/parsing-results.json) | [Camera-trained parser with fallback](../reports/parsing-robust-results.json) |
|---|---:|---:|---:|
| Mean split error, lower is better | 18.65% | 10.52% | 10.80% |
| Colour agreement, higher is better | 58.88% | 78.75% | 77.88% |
| Fraction using learned masks | 0% | 79.25% | 77.25% |

Against the heuristic, the installed camera-trained model reduced split error by 7.85 percentage points (paired 95% interval 6.33–9.33) and improved colour agreement by 19.00 points (15.50–22.25). The first parser did slightly better on these clean images. The installed version traded that small loss for the larger gains in the dim and blurred stress tests.

The scanner comparison uses the same resized RGB images in both branches. Colour agreement counts exact matches with the existing colour extractor applied to ground-truth masks. This isolates region selection. The labels are algorithmic and cannot establish human colour perception. Scores include the fallback cases. No training or evaluation step uses a personal wardrobe database.

## How the outfit scorer changed

The [first scorer](../ml/train_pairs.py) compares products and absolute differences of matching embedding coordinates. A [conditional scorer](../ml/train_conditional.py) also learns which features in the top correspond to different features in the bottom. Training uses 5,964 ten-choice queries. For each top, subtract the mean of the ten bottom vectors from the curated bottom. Estimate the cross-covariance between centered tops and centered bottom residuals, applying regularized inverse square roots of the two feature covariance matrices. This discounts high-variance directions. The resulting 512 × 512 matrix fits in about 1 MiB.

The scale is matched to the original scorer using only training queries. The validation search evaluates four regularization strengths and four blending weights over 450 queries. The winner by mean reciprocal rank (MRR), breaking ties on Recall@3, used 75% cross-feature score and 25% original score. Both validation gains exceeded the installation requirements of 0.005 MRR and 0.01 Recall@3. The [planner and recommender](../backend/pairing.py) use the same weights. Rules and user preferences are applied separately.

| Ten-way retrieval, seed 116 | Recall@1 | Recall@3 | MRR | NDCG@5 |
|---|---:|---:|---:|---:|
| Uniform random expectation, one relevant item out of ten | 10% | 30% | 0.293 | 0.295 |
| Image cosine | 24.14% | 51.11% | 0.440 | 0.476 |
| Original pair scorer | 25.35% | 54.18% | 0.455 | 0.493 |
| Conditional blend | 28.02% | 58.87% | 0.486 | 0.531 |

The [strict baseline](../reports/ranking-dedup.json) and [new report](../reports/conditional-results.json) use 1,984 queries after excluding reused item IDs and exact image bytes across splits. Nine distractors share the bottom category. The sampler removes known test pairings for the same top and duplicate image bytes within the choices. Cropped or re-encoded copies may remain.

The Recall@3 gain was **4.69 percentage points** with a paired 95% bootstrap interval of **2.62 to 6.76 points**. The 4,000 resamples group repeated queries by 1,953 unique tops. Other dependencies such as shared bottoms remain. Two alternative distractor seeds gave 59.43% vs 53.18% and 59.07% vs 54.99%. These use the same underlying positives. A recorded outfit is just one plausible choice, so the study cannot establish that users prefer the rankings.

## Reproduce

Complete the [baseline setup](../README.md#rebuild-the-ml-demo-on-windows). Use PowerShell from the project root with the app closed. The ATR download is about 797 MB. The decoded cache uses about 1.74 GB. The scripts read the local model and dataset files under `data` and `runs`. Keep both directories out of Git.

```powershell
$py = '.\.venv\Scripts\python.exe'
.\scripts\download-parsing.ps1
& $py -m ml.prepare_parsing
& $py -m ml.train_parsing
& $py -m ml.evaluate_parsing
& $py -m ml.stress_parsing
& $py -m ml.train_parsing --robust
if ($LASTEXITCODE) { throw 'No camera checkpoint qualified' }
& $py -m ml.evaluate_parsing --robust --install
if ($LASTEXITCODE) { throw 'Parser validation failed' }
& $py -m ml.stress_parsing --robust
& $py docs/render_stress.py
& $py -m ml.evaluate_ranking --strict
& $py -m ml.train_conditional --install
& $py -m tests.test_garments
& $py -m tests.test_fashion_ml
```

The install switches replace only model files that pass validation. The earlier pair weights remain available. To roll back, stop the app and move `runs/pair-conditional.pt` and `runs/garment-parser.pt` aside. Restart after model changes. Test a rebuilt Docker image with `python -m tests.test_docker --outfit` following the [disposable setup](BENCHMARKS.md). Small numerical differences can arise from CUDA, CPU and batch sizes.

## Independent phone-photo pilot

The [optional evaluator](../ml/evaluate_phone.py) reads only the photos listed in `data/phone-eval/labels.csv`. It never queries saved wardrobes or an online API. Use photos you own. Choose a variety of physical garments and keep one stable ID per garment. For each item record three independent photos. Keep framing similar and vary the condition.

```csv
garment,condition,mode,type,file
g01,plain,Top,T-shirt,plain01.jpg
g01,busy,Top,T-shirt,busy01.jpg
g01,dim,Top,T-shirt,dim01.jpg
```

Use the exact Top or Bottom type names in [backend/phone.py](../backend/phone.py). Run `python -m ml.evaluate_phone` in the project environment. It measures the final type suggestion with the mode supplied, including unknown predictions in overall accuracy. Coverage counts non-unknown predictions. It saves only aggregate counts and rates under the ignored phone-eval directory. It tests single garments separately from the two-piece segmentation study. Keep any future tuning garments separate from the final evaluation garments.
