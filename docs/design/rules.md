# DripScript visual rules

The personal desktop walkthrough uses the following design rules. It opens on Today, with sign-in and onboarding available through the screen picker. The review bar belongs to the prototype only. The app must continue to check the session before it fetches the owner's wardrobe.

| Feature | Rule |
|---|---|
| Canvas | Warm cream `#F8EEDC` |
| Ink | Oxblood `#350816` for type, primary buttons, filter and swap bars. Reverse to cream on dark surfaces |
| Accent | Slate navy `#303B54` for Add clothes, active navigation underline and focus on cream. Use cream focus on dark surfaces |
| Typography | Bodoni MT Bold for the wordmark and editorial titles. Use Times New Roman or Georgia as a fallback. Segoe UI for body text and controls, with Arial as fallback |
| Type sizes | 14px labels, 16px body and controls, 32px headings. Reserve fluid display type for the wordmark, page title and TODAY artwork |
| Spacing | 4, 8, 12, 16, 24, 32px. Use grid columns for larger margins |
| Edges | 4px control radius, square photos and bands, 1px rules. Use outline SVG icons with text alternatives |
| Wardrobe | Five columns across the desktop. Fit a full garment in an oat #EBDDCA tile. Keep captions outside the image and leave room for long labels |
| Motion | 220ms initial assembly, 180ms single-piece swap, 220ms full look change. Animate opacity and transform only. Keep TODAY and unchanged pieces still |
| Interaction | 44px minimum touch targets. Provide visible keyboard focus, labels and active underlines. Expose hover actions on focus and tap. Reduced motion switches immediately |

Keep motion finite. Avoid gradients, pills, emoji controls, fabricated metrics, decorative cursor effects and scroll-driven reveals. Use plain action labels. Show actual user feedback only with permission.

## Before frontend handoff

Capture desktop screenshots with Playwright at 1280 × 720, 1440 × 900 and 1920 × 1080 for each screen in the [screen plan](README.md). Check long labels, two-piece outfits, portrait and landscape crops, keyboard navigation, motion preferences, failed scans and session expiry. Verify that switching accounts cannot display a previous user’s thumbnails, even briefly. Mobile work is deferred.
