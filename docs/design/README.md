# DripScript screen plan

**Current direction** · Flat garment cutouts on cream, giant burgundy TODAY behind them.  
**Earlier studies** · [Walking outfit](today.png) · [Catalog grid](wardrobe.png) · [Photo prints](today-photos.png)  
**Implementation reference** · [Design rules](rules.md)

Use the same reviewed image of each piece in Today, Wardrobe, Stylist and Planner. Keep the garment's actual color, print and shape. The earlier studies document the typography and palette only. The updated mockups reference a personal upload and stay outside the project source.

## Navigation and session states

Today, Wardrobe, Stylist and Planner share a desktop header with the centered wordmark, search, Add clothes and account menu. Search opens Wardrobe with its field focused. Archive lives in Wardrobe. Keep the first-run illustration until a top and bottom are available. Allow the owner to try the demo without copying its clothes into their collection.

**Logged out** · In the private pilot, show sign-in before fetching any wardrobe data. During session checks show only the shell. On expiry or sign-out, clear photos, drafts, look history and search results from view, then return to sign-in. Keep the public sample separate and label it Demo. Never silently substitute sample items in a private look.

## Screens and states

| Screen | Reading order | Loading | Empty or first use | Error and recovery |
|---|---|---|---|---|
| Sign in and recovery | Wordmark, mode, credentials, submit, account and recovery links | Disable repeat submits | Explain required fields and pilot access | Keep username, clear secrets, offer recovery |
| Today | Outfit, title, Try another look, Why these pieces?, occasion if known, swap strip, Like and Dislike | Reserve photo space. Keep current look during refresh | Name the missing top or bottom and offer Add clothes. For restrictive filters, offer Edit brief | Preserve last valid look and retry. Show rating errors beside the vote |
| Wardrobe and Archive | Heading, search, categories, filters, sort, photo grid, archive link | Reserve tile sizes | Add first piece, clear filters or return from empty archive | Keep search and filters on retry. Show a labeled placeholder for a failed image |
| Add clothes | Photo, scan mode, waist and hem controls when relevant, scan, review crop and editable labels, save | Announce queued, scanning and saving separately | Show accepted file types and size limit | Keep edits on save failure. Offer rescan for expired drafts. Confirm each saved item |
| Piece details | Saved crop, labels, usage, optional inspection and Lens, archive or restore | Load details independently of optional checks | Mark uncertain fields Unknown | Keep edits on failure. Confirm permanent deletion from Archive. Require consent before an external photo search |
| Stylist | Collection, brief, weather and preferences, answer, ranked looks, reasons, ratings, follow-up | Keep brief visible while working | Suggest a concrete brief or ask for missing clothes | Preserve question, explain unavailable matches and offer retry |
| Preferences and style board | Memory choice, preferences, references, import, clear controls | Show import progress | Explain what enabling memory saves | Identify failed imports. Confirm forgetting history or ratings |
| Blind comparison | Brief, equal-size looks A and B, Prefer A, Tie or Prefer B, confirmation | Block double voting | Explain when there is no eligible pair | Retain pair on failed submission. Keep ranking labels hidden until the vote succeeds |
| Planner | Purchase check, packing or analytics, relevant inputs, action, result | Mark only active task busy | Give the next required input or missing piece | Keep inputs. Explain infeasible constraints and offer edit |
| Account | Account identity, recovery code, password, sessions, sign out | Disable pending action | Explain one-time code visibility | Keep secrets out of error messages. Require fresh confirmation for sensitive changes |
| Privacy and Terms | Footer links, page heading, dated sections, contact | Serve readable static text | Publish reviewed copy before launch | Provide a return link and retry. Keep accessible when signed out |

## Today with real clothes

1. Use owner-scoped images from the selected look. Put the top at upper left, the bottom slightly behind it on the right and optional shoes below the top. Overlap corners only. Leave room for controls and keep collars, prints and hems visible. With two pieces, center the pair and use two swap columns. Use a contained rectangular tile for any photo without a usable cutout.
2. Build the title from reviewed color or type labels. Fall back to “Today’s outfit” when labels are missing. Show weather and occasion only when supported by the brief or result. Derive the explanation from the selected look’s score breakdown.
3. **Try another look** advances through distinct returned looks. At the end, offer to change the brief. **Swap** requires an alternative with only the requested item ID changed. Hide unavailable swaps. Update the title, explanation and vote together with the look.
4. Open Swap as a right-hand panel. Keep the other two pieces visible, mark the current item separately from the preview and change only the selected slot. Confirm with the item name. Cancel or Escape restores the starting look. Keep controls outside the photo overlap.

## Desktop walkthrough

The local design study uses a temporary sample wardrobe. Its outfit suggestions, compatibility scores and blind comparison are examples. The sample scan, tag lookup and sign-in do not call the server. Keep the study private because the photo review includes a supplied screenshot. Reset discards preview edits. The bottom bar provides a screen picker and notes on loading, empty and error states. Keep that bar out of the actual product.

## Checked against the current backend

- The scan queue carries an alpha channel through the encrypted draft. Review lets the owner select a view. Saving the cutout writes a separate encrypted PNG into the account’s cutouts table. The original RGB crop remains available to the models and for individual review. A permanent delete removes both.
- Start with single garments. A foreground mask on a worn outfit may include the person. If the result is incomplete or includes unrelated objects, offer the reviewed crop or a retake. Do not invent missing fabric or reshape a garment into a pose.
- [Ranking](../../backend/outfits.py) returns a top, bottom and optional shoes. The example overshirt occupies the top slot. Outerwear can be a wardrobe label filter. A separate fourth layer would require a ranking change.
- POST /api/outfits/swap resolves the supplied IDs in the active personal or demo catalog. The backend pins unchanged slots, omits the selected piece, reranks and verifies that precisely one ID changed. Empty results leave the original outfit in place.
- The desktop app uses the existing JavaScript fetch wrapper and FastAPI service. Contract tests in tests/test_desktop.py cover ownership, image fidelity and locked swaps. A generated TypeScript client is still future work.
