# Blind wardrobe study

**Status — planned, no participants or human results yet.** The public illustrated
demo has no upload or feedback endpoints. Use the [private pilot launcher](OPERATIONS.md#private-participant-deployment).
Run the full app locally on each
participant's device, using a fresh study account and the same build. Confirm
setup works with one volunteer before recruitment. Keep the pilot separate if
the protocol changes. Freeze this protocol, the model files and the build ID
before enrolling the main group.

## Invitation draft

> Would you try a local wardrobe app for 14 days? You would photograph your
> own garments, rate outfits and choose between pairs of suggestions. Your
> photos stay on your device. You can skip a session or stop. I would collect
> only your coded totals and completion status for an aggregate project report.
> Participation is voluntary. Please avoid faces and identifying details.

Recruit 15–30 consenting adults. Tell them who can see their totals, when the
data will be deleted and how to withdraw before aggregation. Agree on a date
to remove the study folder and raw rows. Keep contact information separately.
Do not request passwords, wardrobe exports, screenshots or private chats.
Disable external lookup and use local storage. Only share aggregate statistics.

## Fixed procedure

1. **Days 1–4.** Save four or more distinct tops and four or more bottoms.
   Review labels. Use the personal collection. Select AI + rules, recent
   weighting on, weather mild, board and memory off. Rate 12 or more different
   looks honestly. Enable Only unrated looks. Avoid rating the entire wardrobe.
   The fitted model needs four likes and four dislikes. Never force a vote to
   meet this threshold. Record how many people fail to qualify.
2. **Days 5–14.** Freeze votes and wardrobe. For eligible participants, start
   one blind comparison a day with an empty prompt. If no pair is available,
   count that attempt and try the next day. Pick A, B or tie within 15 minutes
   before looking at the reveal. Record final cumulative totals once. Collect
   partial counts when someone stops if they still consent. A completed
   participant reached the final check-in, even if no pair was available.
3. **After collection.** The baseline uses the same brief, ranking rules and
   compatibility model. Personal ranking adds feedback signals. Both exclude
   rated combinations and rotation. Sides are randomized, but the candidates
   are deliberately selected disagreements in the top 100 baseline looks.
   Repeated choices by one person are related. The reveal after each round may
   influence later behavior. Results apply to offered disagreements only.

## Reporting

Use one opaque random code per person. Under the ignored directory
`data/study/`, create `totals.csv` with this header and no personal identifiers.

```csv
code,completed,personal,baseline,tie,no_pair
```

Use 1 or 0 for completion. The next three columns are cumulative choices by
ranking type, **not** by display side. The final column counts attempts with no
disagreement. Keep zero-choice rows. Track ineligible and withdrawal totals
separately without retaining withdrawn responses.

```powershell
python -m backend.pilot_report data/study/totals.csv
```

The primary outcome gives each person with choices equal weight. Compute
(personal wins + half the ties) divided by completed choices, then average
over participants. A score of 0.5 means equal preference. The descriptive
95% interval resamples participants 5,000 times. It can be unstable with
small samples. Report total enrollment, withdrawals, eligibility, completion,
zero-choice participants, no-pair attempts, raw wins, losses and ties, and the
score with its interval. Report a small, zero or negative difference as observed.

## Independent language check

Before showing examples, invite each volunteer to phrase a count, styling and
follow-up request in their own words using fictional clothes. Collect these
only with separate consent. Have someone label intended tools before running
the router. Freeze the router hash, count abstentions as misses and report
accuracy by tool. Evaluate context-dependent turns with their preceding turns
separately. Keep prompts private. The [32-prompt challenge](../reports/challenge-results.json)
is an authored starting point. Its examples are now development data.
