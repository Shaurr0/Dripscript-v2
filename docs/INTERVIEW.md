# DripScript project walkthrough

## A three-minute demo

1. **Scan and correct.** Use a public sample or a garment you own. Show the original prediction and change an incorrect field. Explain why someone still checks the crop, fit and brand.
2. **Retrieve and compare.** In the demo wardrobe ask “Compare two outfits, no shorts.” Point to the matching IDs and explain the largest factor driving the score gap. Switch to rules alone to show which part depends on ML.
3. **Show the failure case.** Try a photo with the trouser hems cropped out. Explain why a cut may remain unknown. Show the [coverage numbers](EVALUATION.md).
4. **Prove isolation.** Use two disposable browser profiles or show [the isolation test](../tests/test_isolation.py). Explain why an empty list alone cannot prove that a direct photo URL is protected.

## Questions worth practicing

Close the notes and draw the path from a camera photo to a ranked suggestion.
Mark which weights were downloaded, which were fitted here and which decisions
are rules. Then rehearse these three questions with the evidence files closed.

**Why does a random model get 30% Recall@3?**  
There are ten candidate positions and one recorded answer. Three positions
count as hits. On the same 1,984 queries the original scorer reached 54.18%
and the new one reached 58.87%. That gain is 4.69 percentage points. A
different plausible match can still count as a miss.

**Which masks failed most often?**  
Dress had the lowest intersection over union at 44.65%. Draw two overlapping
sets of pixels and show how missed pixels and extra pixels affect their
union. Explain why averaging three class scores avoids letting a large
background class dominate. Review the dim-light trade-off in [ML](ML.md).

**Why are there two NLP scores?**  
The 48 known examples helped refine the rules. On a fresh set of 32 authored
messages, five were ambiguous and two selected the wrong tool. For example,
“Are there cotton tees in my closet?” went to counting. Explain how you
would test a fix with a third independent sample and why routing alone
cannot establish answer quality. See [the misses](../reports/challenge-results.json).

Finally, run `python verify_evidence.py` and explain what it checks from
saved data and which claims would need new participants. Keep a record of
one prediction, one result that surprised you and one change you made yourself.

**Why did a T-shirt on a bed look like a backpack to the early classifier?**  
The early classifier always picked one of its catalog categories. Phone photos introduce clutter, lighting changes and framing differences. These are plausible causes. Without controlled examples there is no proof that a particular background caused the mistake. Photograph the same garment against different backgrounds to test that hypothesis.

**What was trained here?**  
[Three linear classifiers](../ml/train_probes.py) learn from fixed OpenCLIP vectors. The project also fine-tunes logo detectors, a garment parser and visual compatibility models. OpenCLIP, the caption model and Qwen are pretrained. Naming the trainable layer, objective, baseline and test split is more useful than listing every model.

**What changed after a failed stress test?**  
Under simulated dim lighting and noise, mask overlap fell from 56.5% to 35.1%. Five extra epochs with camera effects recovered it to 51.1%. Clean overlap slipped to 56.2%. The earlier test motivated the intervention, so the [follow-up](ML.md) is exploratory. Real phone photos would provide independent evidence.

**Why report both coverage and accuracy?**  
The cut classifier accepted 186 of 419 examples at its chosen threshold. It got 80.6% of those right. The remaining 233 need other evidence or human review. Reporting just 80.6% hides most of the task. Threshold selection uses validation data, keeping test data for the final estimate.

**Why learn a pairing model when CLIP already measures similarity?**  
Two visually similar items can serve the same role. A compatible top and bottom may look quite different. The original model used elementwise products and absolute differences. The [new scorer](../ml/train_conditional.py) learns interactions across embedding dimensions and compares each bottom to a group of alternatives in its category. Recall@3 rose from 54.18% to 58.87%. Nine distractors accompany each recorded bottom. Other plausible bottoms can count as misses.

**Where is retrieval-augmented generation?**  
The [stylist](../backend/stylist.py) searches allowed items and passes retrieved labels and IDs to a local model. A constrained tool choice can count, retrieve, rank or compare. Free-form answers must cite valid items. References alone cannot guarantee factual text. The compact model repeated references during testing, so comparisons now use the ranker's exact output. The model has no wardrobe write tool.

**How does one upload stay private?**  
The session supplies the account used for the job, preview, storage and cache lookup. A second account gets a 404 for a private ID. Anonymous access gets a 401. The app encrypts selected data. A shared PostgreSQL application role still depends on correct routing, and OS-level access remains a separate concern. See [the data flow](ARCHITECTURE.md).

**Why did a machine with 24 GB of RAM run out of memory?**  
Windows was near its system commit limit during successive large operations. Limiting a container alone cannot reserve headroom for the rest of the host. The [inference lock](../backend/inference.py) serializes model work across containers. The scan child exits after one job, the web process drops cached weights and compact models reduce the load. Reloading models costs latency. Explain the difference between the [sampled system headroom](BENCHMARKS.md) and peak application memory.

## Build evidence of your own contribution

Start with a question and record a prediction before asking an assistant to implement anything. One useful experiment is a small phone-photo evaluation.

- Choose ten garments across several categories. Photograph each on a plain surface, a patterned surface and in low light. Use consistent framing. Keep the photos private.
- Record a garment ID, true category, condition, first prediction, reviewed label and whether the model abstained. Keep every photo of one garment in the same split.
- Count correct predictions and abstentions for each condition. Record two mistakes and propose one change. If you tune on those examples, reserve different garments for the final check.
- Publish only aggregate results and a short write-up of your own decisions. A small repeated-measures pilot cannot establish population accuracy.

Describe AI assistance honestly. Separate the original generated prototype, assisted implementation, and the experiments or code you personally designed, reviewed and verified. A Git commit records a change. Your strongest interview evidence is being able to reproduce a result, diagnose a failure and explain what you would change next.
