# Automatic outfit scans with footwear

The old ATR training cache folded both shoes into the background. The new cache maps [ATR labels 9 and 10](https://huggingface.co/datasets/mattmdjaga/human_parsing_dataset) to one footwear class. This keeps a pair together. The total number of unique photos stays at 17,688. No private wardrobe photos enter training.

## Held-out results

| Measure | Original parser | Five-class parser |
| --- | ---: | ---: |
| Mean IoU on upper, lower and dress | 56.16% | 56.36% |
| Footwear IoU | No footwear output | 46.82% |
| Footwear presence precision | No footwear output | 88.18% |
| Footwear presence recall | No footwear output | 97.58% |

The extra output found shoes in 1,373 of 1,407 positive images and produced 184 false positives. The 0.19 percentage point difference on the original three classes is small. No significance claim is made.

## Reproduce on Windows

Start from the existing [ML setup](ML.md) with the original ATR shards, split, robust parser, foreground model, OpenCLIP and category probes. Stop other GPU workloads and run these commands sequentially from the repository root.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m ml.prepare_parsing --shoes
& $py -m ml.train_footwear
& $py -m unittest tests.test_auto_scan tests.test_garments
& $py -m ml.evaluate_auto_scan --install
```

The cache builder checks the original split assignment. The training run starts from the deployed four-class MobileNet pyramid, adds a fifth output and fine-tunes all layers for five epochs with mixed precision, batches of 32 and simulated camera degradation. Selection maximizes the sum of validation footwear IoU, mean IoU of the three original clothing classes and exact visible-class set accuracy.

## Interpretation

[Pixel evaluation](../reports/footwear-results.json) uses all 1,819 test images. The IoU array is ordered background, upper, lower, dress, footwear. The original parser had no shoe output. Its zero shoe recall cannot serve as a baseline for the full scanner, which already had CLIP. The footwear presence metric requires at least 0.3% of pixels. Other clothing classes require 1.2% each.

[Routing evaluation](../reports/auto-routing-results.json) samples 128 images per split with seed 195 (first 128 shuffled validation images and second 128 shuffled test images), excluding frames with no qualifying clothing. Both versions see the same resized ATR images. Each visible class counts once, including a single pair of shoes. Dresses map to the generic single-item route. This evaluates review card count and broad category routing before fine-grained descriptions and brand inference. It does not measure arbitrary object counts, overlapping garments, phone photos or brand recognition.

The first validation run at a minimum shoe area of 0.3% scored 40 correct footwear routes in 46 predictions. A subsequent sweep varies the predicted mask threshold from 0.3% to 2% on validation only, keeping the reference labels fixed. Among passing candidates it prefers exact category match, then precision. The second routing test sample excludes the first routing trial. Both samples come from the same test partition used in pixel evaluation.

Installation requires improved count accuracy, exact category match and footwear recall on the validation sample, with footwear precision of at least 90%. The optional file `runs/garment-shoes.pt` is separate from the original parser. Without it, scans follow the original route. Unclear masks, conflicting geometry and unverified shoes fall back to that same route. Restart the local app after upgrading its Python files.

### Scanner comparison

The selected mask minimum was 0.8% of the image. Both tests below use the complete crop selection logic, including CLIP. The test photos are distinct from the validation photos.

| Metric | Validation before | Validation after | Test before | Test after |
| --- | ---: | ---: | ---: | ---: |
| Correct count | 22/128 | 54/128 | 11/128 | 32/128 |
| Exact set of routes | 21/128 | 53/128 | 10/128 | 29/128 |
| Footwear precision | 4/4 | 38/42 | 7/8 | 28/30 |
| Footwear recall | 4/99 | 38/99 | 7/102 | 28/102 |

The route still missed footwear in 74 of 102 positive test photos. The high precision applies only to the 30 times footwear was returned. Results on these low-resolution full-body photos should not be generalized to individual product uploads. The conservative checks were designed for upright outfits and can reject small shoes, dresses and obstructed pieces.

## Separate catalogue experiment

Run `& $py -m ml.train_catalog` with the two product catalogue shards and MobileNet weights already present. This trains a 21-way linear head on frozen MobileNet features, including track pants, leggings, sweaters and seven footwear categories. It uses a deterministic thumbnail-based 80/10/10 split and selects the epoch on validation macro F1. [Catalogue results](../reports/catalog-results.json) are specific to the product photos. A catalogue label such as casual shoes does not distinguish sneakers from loafers. This head stays offline pending an evaluation on real phone images.

The catalogue contains 24,931 distinct thumbnails across these classes. Training used 19,931 images and selection used 2,490. On 2,510 test images, accuracy reached 87.81% and macro F1 reached 79.48%. F1 ranged from 19.61% on flats to 96.55% on backpacks. The split does not guarantee separation of closely related products.
