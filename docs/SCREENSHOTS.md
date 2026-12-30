# DripScript desktop walkthrough

[Back to the README](../README.md) · [Watch the short video](dripscript-demo.webm) · [Try the illustrated demo](https://dripscript-wardrobe-demo.ovalvenus512.chatgpt.site)

These screenshots come from the running desktop app in temporary accounts. Photographs show sample catalog items. Illustrations identify the built-in demo wardrobe. The public demo covers a smaller set of features.

[Scanning](#scan-and-review) · [Wardrobe](#browse-the-wardrobe) · [Outfits](#choose-an-outfit) · [Stylist](#ask-the-stylist) · [Personalization](#set-preferences) · [Shopping](#find-similar-products-online) · [Planner](#plan-a-trip)

## Scan and review

A sneaker photo becomes an editable wardrobe entry. Switch between the original and the cutout, correct the color or type, and save the result. The scanner leaves the brand unknown when it lacks evidence.

![Scan and review in DripScript](screenshots/scan.png)

## Separate an outfit

One photo produced two suggestions, a T-shirt and jeans. Each piece has its own review and can be saved or skipped. Check the suggested attributes before saving.

![Separate an outfit in DripScript](screenshots/outfit-scan.png)

## Browse the wardrobe

Filter by garment group or search the saved collection. These four entries came from separate sample scans.

![Browse the wardrobe in DripScript](screenshots/wardrobe.png)

## Search by meaning

The query "comfortable shoes for walking" ranks sneakers and loafers ahead of the sweater and jeans. Semantic search ranks similarity and cannot verify comfort.

![Search by meaning in DripScript](screenshots/search.png)

## Edit a saved item

Open the loafers to update their labels, compare the original photo with the cutout, or archive the item.

![Edit a saved item in DripScript](screenshots/item.png)

## Check logos and tags

Run local logo, clothing type or description checks. A separate tag photo can help fill in missing details such as material and size.

![Check logos and tags in DripScript](screenshots/tools.png)

## Choose an outfit

Today pairs the saved sweater and jeans with loafers. Like or dislike the combination to give the ranker feedback.

![Choose an outfit in DripScript](screenshots/today.png)

## Swap one piece

Keep the jeans and sneakers in place while choosing a different top from the illustrated demo collection.

![Swap one piece in DripScript](screenshots/swap.png)

## Understand a score

Open **Why these pieces?** to see the contributions from color, pattern, style and the pairing model. The score ranks combinations within a wardrobe.

![Understand a score in DripScript](screenshots/score.png)

## Ask the stylist

Start from a saved item and ask "What goes with this?" The reply keeps the black loafers and shows the matching sweater and jeans.

![Ask the stylist in DripScript](screenshots/chat.png)

## Ask about your collection

Ask for a look around blue jeans. The stylist shows the pieces it used from the selected wardrobe.

![Ask about your collection in DripScript](screenshots/stylist.png)

## Set preferences

With memory enabled, the sample account uses College as the usual occasion and excludes shorts. Preferences and ratings can be cleared.

![Set preferences in DripScript](screenshots/memory.png)

## Use a style board

Four reference photos are loaded into the style board. The checkbox lets the ranker use them for outfit suggestions.

![Use a style board in DripScript](screenshots/board.png)

## Compare two recommendations

This example uses 12 scripted demo ratings to produce a disagreement between the baseline and personalized rankers. Choose A, B or a tie before seeing which was personalized. Comparison votes are kept separate from training feedback.

![Compare two recommendations in DripScript](screenshots/blind.png)

## Find similar products online

**Find online** previews the original crop before sharing it with SerpApi for Google Lens. The capture stops at consent. No online search was submitted.

![Find similar products online in DripScript](screenshots/shop.png)

## Check a purchase

The planner checks a grey sweater against the illustrated demo wardrobe. At this score cutoff, it suggests skipping the purchase and shows similar pieces already owned.

![Check a purchase in DripScript](screenshots/purchase.png)

## Plan a trip

The demo packs four days of outfits using an estimated 1,320 g of a 2,000 g clothing allowance. Pieces can repeat across days.

![Plan a trip in DripScript](screenshots/trip.png)

## Explore wardrobe analytics

Inspect the color distribution and select a garment to see which pieces clear the pairing threshold. The compatibility map scores tops and bottoms.

![Explore wardrobe analytics in DripScript](screenshots/stats.png)
