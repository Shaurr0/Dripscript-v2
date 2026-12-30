# Personal rankings and conversational search

## Try it without uploading photos

Open **Outfits**, choose **Demo wardrobe** and keep **AI + rules** selected.
Open **Style preferences & memory** and save to enable follow-ups for this collection.
In **Ask your stylist**, try these in order.

1. “How many blue jeans do I own?” checks the saved labels.
2. “What should I wear with my black jeans?” anchors the outfit to matching jeans.
3. “Keep the top and swap the jeans” holds the other pieces fixed and excludes the old jeans.
4. “Why that outfit?” shows the saved score and the three largest contributions.
5. “Show more like [1]” finds other items in the same slot by image similarity.

The numbers refer to the immediately preceding answer. Open **How this was answered**
to see which tools ran. A follow-up needs a previous result in the same collection.
Start a fresh question to change the subject. A request such as “Compare two
outfits with my blue jeans, no shorts” can also supply a new constraint.

## How ratings work

**Like** or **Dislike** saves one vote for a specific combination, including any
shoes. Press the same button to undo. Regenerate to refresh scores. **Only unrated
looks** helps collect distinct votes. The demo and private collections learn separately.

* With no votes, the existing compatibility model, prompt, rules and any requested
  board or saved preferences rank the eligible clothes.
* Exact votes affect that combination immediately. Early recommendations can use
  related attributes. With at least **12 distinct active ratings**, including **4
  likes and 4 dislikes**, AI ranking fits [regularized logistic regression](../backend/taste.py)
  from at most the latest 512 active votes. Features include garment IDs, attributes
  and top–bottom combinations of color, type and style. The model is fit on demand.
* Recent votes get more weight by default. Every 60 days the training weight halves.
  Uncheck **Give recent ratings more weight** for stable tastes. The direct vote
  on an exact outfit keeps its full effect. **Use my ratings and recent looks**
  can disable these signals without deleting history. Explicit preferences and
  exclusions continue to apply.
* AI ranking also clusters the shortlisted CLIP image vectors separately for tops
  and bottoms using centered spherical k-means. A slot needs at least four candidates
  and two rated pieces. Each item can borrow evidence only from other rated members
  of its group. Groups can change with the request. No cluster or fitted coefficient
  is shared across users.

The [ranker](../backend/outfits.py) considers up to 30 tops, 30 bottoms and 12 shoes.
**Why this score?** gives the weighted breakdown. A score ranks options within
the current wardrobe and request. It cannot predict the percentage of people who
will like the look. **What has the stylist learned?** shows the vote balance and
any available groups.

## Blind comparisons

**Start blind comparison** runs AI ranking twice with the same eligible wardrobe,
brief, preferences and optional board. Both passes exclude rated combinations
and disable recent-look rotation. One uses the rating signals. Among the first
100 baseline candidates, [the selector](../backend/blind.py) looks for two outfits whose
order reverses strictly. If no unused disagreement exists, it says so.

The server randomly assigns A and B and withholds the scores and assignment
until a pick or tie. Choices update comparison totals only. They never train the
model. A collection has one pending round, valid for 15 minutes and a single
submission. The last 256 completed pairs are skipped. Totals pool different briefs
and settings. These are deliberately selected disagreements, so win counts cannot
estimate how often personalization improves a random suggestion.

## Simulated feedback experiment

[The benchmark](../ml/evaluate_taste.py) samples 240 public products, 30 each from
eight categories. Each of 32 seeds draws 12 tops and 12 bottoms. Training uses
48 combinations drawn from eight tops and eight bottoms. Every evaluation pair
contains at least one garment absent from training. The same seed and candidate
set are used for every ranking variant.

The simulator assigns preferences to types and colors, adds similarity to a
reference image and injects noise. In the switch condition it flips the older
24 votes, dated at least 180 days before evaluation. The random control uses
independent noise. These assumptions favor a model with access to similar
features. The simulator uses **no human ratings**.

Each cell shows mean ROC AUC and the percentage of the top five that the simulator
liked. ROC AUC estimates how often a positive ranks above a negative, with half
credit for ties. Chance is 0.5.

| Ranker | Stable | Switched | Random |
| --- | ---: | ---: | ---: |
| No feedback | 0.515 / 47.5% | 0.515 / 47.5% | 0.507 / 43.1% |
| Equal weights | 0.586 / 65.6% | 0.517 / 50.0% | 0.507 / 46.3% |
| Equal weights + visual groups | 0.592 / 67.5% | 0.517 / 50.0% | 0.507 / 43.8% |
| Recent votes weighted more | 0.559 / 63.1% | 0.550 / 61.3% | 0.508 / 47.5% |
| Recent votes weighted more + visual groups | 0.565 / 61.3% | 0.554 / 63.1% | 0.507 / 48.1% |

For the last row versus the first, paired 95% bootstrap intervals for the AUC
gain were +0.041 to +0.059, +0.032 to +0.047 and −0.002 to +0.003 respectively
(4,000 resamples of seeds). Equal weights were strongest for stable preferences.
Recency helped after a switch. The random control showed no clear AUC gain.
The intervals describe variation across simulations using a shared product pool.
Actual user benefit remains unknown. [Full results including NDCG@5](../reports/taste-results.json)

## Language and retrieval

[The router](../backend/language.py) recognizes explicit English requests first, then
compares word and character TF-IDF features with a small set of seed phrases.
Ambiguous requests can use local Qwen to select a permitted read-only tool.
The stylist can count, retrieve, show similar pieces, check recorded wear or
cost per wear, suggest or compare outfits, and explain a prior score. It cannot
edit clothes, place orders or fetch products online.

[Search](../backend/retrieval.py) combines field-weighted BM25 on labels and CLIP
ranking with reciprocal rank fusion. Label search can continue when the image
model is unavailable. Counts and usage totals depend on recorded facts.
[Follow-ups](../backend/conversation.py) resolve citations against current eligible IDs
before ranking. The assistant can misread compound requests and unfamiliar terms.
A valid citation alone cannot guarantee every generated claim is true.

The [routing regression](../ml/evaluate_language.py) matched 47 of 48 author-written
questions before adding “similar match to” and 48 of 48 afterward. Of those,
45 used explicit patterns and three used phrase similarity. The same prompts were
used during development. This checks intent selection only. Generalization to
unseen questions and answer quality need independent evaluation.
[Routing results](../reports/language-results.json)

## Storage and reset

Votes and blind comparisons can be saved with chat memory off. Enabling memory
keeps the latest 12 turns and eight recent top–bottom pairs for the selected
collection. New vote features, comparison state and chat memory use field
encryption. Older plaintext vote features remain readable. IDs, vote values and
timestamps remain visible to database administrators. See [storage details](OPERATIONS.md).

Expired pending rounds are rejected and can remain stored until replaced, cancelled
or cleared. Updating a vote or profile cancels its pending round. Archived garments
leave the active training set. Deleting a private garment clears private comparison
history and saved turns. **Forget preferences and chats** clears the profile,
recent looks, turns and comparisons for the selected collection. **Clear memory
and ratings** also removes its votes. Neither action deletes clothes.

## Reproduce locally

From the project directory, use the environment and public assets in the
[setup guide](../README.md). The simulation needs the pairing weights and, on
its first run, CLIP and the product catalog shards. It caches public image
vectors in `data/taste-benchmark-v1.npz`. Rebuild that cache if you change
the encoder or catalog.

```powershell
.\.venv\Scripts\python.exe -m tests.test_personal
.\.venv\Scripts\python.exe -m ml.evaluate_language
.\.venv\Scripts\python.exe -m ml.evaluate_taste
.\.venv\Scripts\python.exe -m tests.test_stylist --live
```

The first test uses synthetic wardrobes and two temporary accounts. The live
test uses the local demo assets. For the disposable Compose test, build the
current image first and run `python -m tests.test_docker --taste-only` as described in
[operations](OPERATIONS.md).
