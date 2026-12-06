# Presentation webapp

Live visuals for the 4-minute demo: a cube is scanned, flipped, its hidden face is
scanned, the anomaly map decides, and π0.5 places the cube in a bin chosen by an
instruction sentence.

Static page, no build step, no network needed (fonts are vendored).

```text
python -m http.server 8931 --bind 127.0.0.1 --directory presentation
# then open http://127.0.0.1:8931/   (opening index.html directly also works)
```

Press `F` for fullscreen. The layout keeps a fixed height and stretches to the
screen's aspect ratio, so it fills an ultrawide display.

## What is on screen

- **Instructions** — the two sentences (`ℓ_defect`, `ℓ_clean`), editable, saved in the
  browser. The one picked by the decision is sent to the policy; if it contains
  "left" or "right" the workcell figure sends the cube to that bin.
- **Figure 1** — two cubes rotated together by dragging: (a) camera texture mapped on
  the faces, (b) anomaly map (halftone dots, area ∝ score; boxed when ≥ τ).
  Hatched = not seen yet, grey = seen but inference still pending.
- **Figure 2** — the same two maps unfolded, so all six faces are visible at once.
- **Table 1 / Decision** — per-face coverage and scores, `s* = max A` against `τ`.
- **Figure 3** — workcell top view with the two bins.

## Keys

| Key | Action |
| --- | --- |
| `Space` / `→` | start the next step (or finish the running one) |
| `←` | back one step |
| `R` | reset (also resets the 4:00 timer) |
| `A` | auto-run all steps |
| `V` | view follows the scan / free view (dragging switches to free view) |
| `1` `2` `3` | simulated sample: hidden-face defect, side defect, clean |
| `F` | fullscreen |

## Data

Everything shown today is **simulated** (procedural textures and scores, labelled
"data: simulation" in the header). The page is driven through a small API, which is
where the real pipeline plugs in later:

```js
Inspect.setTexture(face, imageOrCanvasOrVideo)  // face: front,right,back,left,top,bottom
Inspect.reveal(face, i)                         // cell i of the 16×16 grid was observed
Inspect.setScore(face, i, s)                    // anomaly score in [0,1]
```

Fonts: Latin Modern (GUST Font License), from the latex-css project.
