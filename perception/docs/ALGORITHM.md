# How the perception algorithm works

This document explains what the tracking algorithm does, stage by stage, why it is built this way, and what each safeguard
is for. For how to run it see [USAGE.md](USAGE.md). Setting names are the real ones (`ColorBlobConfig`, `TrackerConfig`,
`FollowConfig`); the defaults quoted are the current ones.

## 1. What it is for

An SO-101 arm sorts coloured Duplo bricks ("cubes") into coloured bowls ("baskets"). A camera (RealSense D415: colour +
depth) watches the table. The algorithm turns each frame into:

1. **Persistent ids**: every cube and bowl gets a number that stays with it while it is hidden, moved, lifted or carried.
   A new brick gets a new number; a brick that comes back gets its old one.
2. **A masked feed for the VLA**: the camera image in which only the objects you choose are in colour, everything else is
   grey or black, and **no object the VLA is handling disappears**.

It has to keep working when: the arm or a hand shadows the bricks, a lamp makes glare, the camera is not looking from above
(sideways views), the lighting or the camera's white balance shifts the colours, and the arm moves fast.

## 2. Design principles

- **Colour is identity.** The cubes have different colours, so a brick that reappears with a known colour is assumed to be
  the same brick. Same-colour duplicates are told apart by position.
- **A scene memory, not a motion tracker.** Objects mostly sit still, so a track whose object is not detected is *kept*, and
  the algorithm decides *why* it is missing (covered, moved, in a basket) instead of deleting it.
- **Two speeds.** A full detector + identity update (about 35-55 ms) decides *who is where*; a cheap per-frame step (about
  1-2 ms) re-finds every cube's outline on the frame being shown, so the outline sticks to a fast brick and a lifted brick
  is not lost.
- **The field is controlled.** Only cubes and bowls are on the table, which allows a colour whitelist, a drawn workspace
  (ROI) and loose shape tests. Everything that depends on that assumption is a setting.
- **Never fail silently.** Every decision is logged as an event, and when a safeguard trips (wrong depth plane, unlisted
  colour) the screen says so.

## 3. Pipeline

```
 camera (BGR + depth, 30 fps)
        |
        +--------------------------------------------------------------+
        |                                                              |
   Worker thread (newest frame only, ~25-30 updates/s)           main thread (every frame)
        |                                                              |
   SceneTracker.update()                                          FastLocator.refine()
     1. ColorBlobDetector.detect()  -> cube / bowl detections       re-find each visible cube's
     2. merge bowl pieces cut by the arm                            outline on THIS frame, and
     3. match detections to tracks (position, colour, size)         re-acquire cubes the tracker
     4. unmatched tracks: covered? gone? carried?                   has lost (lifted, grasped)
     5. new objects: tentative -> reclaim an id or issue one              |
     6. forget, tidy bowls, emit events                             tracks for this frame
        |                                                              |
   snapshot of tracks  --------------------------------------->  draw overlay (tracking view)
                                                                       render masked feed (VLA)
                                                                       selection.json, recorder
```

The tracker never blocks the display: the worker always takes the newest frame, older unprocessed frames are dropped.

## 4. Stage 1 - detection (`tracking/detector.py`)

Input: a BGR frame and, optionally, a height-above-table map. Output: detections (class, full-frame mask, centroid, area, hue)
plus a mask of things that can hide a brick (dark or skin-coloured pixels; used when there is no depth).

1. **Reduce the work.** The frame is scaled to `detect_width` (800 px) wide for segmentation and the results are scaled back
   to the full frame. Every limit in the config is relative to the image, so nothing else changes.
2. **Workspace.** Pixels outside the ROI polygon are ignored. In a low camera angle the ROI is essential: the bluish wall
   and shadows otherwise merge every object into one blob.
3. **"Coloured" pixels.** A pixel counts as coloured if it is vivid enough, with a gate that depends on the hue: cool hues
   need saturation >= 50 (the pale lavender bowl is only ~70 against a table of 5-30), warm hues >= 150 (skin, wood and cables
   live there). The brightness gate is `min_value` = 70, **relative to the table** once calibrated (see section 5), which makes it
   independent of camera exposure.
4. **Shadow-proof extension.** In a listed cube colour's hue band, darker and paler pixels are accepted too (`dark_known`:
   saturation >= 60, brightness >= 35, scaled to the table). With no colour list ("any vivid colour") every cool hue gets this
   with saturation >= 90. Warm hues are excluded on purpose: dark red is also the arm's cables and shadowed skin.
5. **Clean-up.** Morphological open and close, then **holes are filled** if they are enclosed and smaller than `max_hole_frac` of
   the image: a lamp's specular highlight is a hole in a glossy brick and would break its shape.
6. **Split by colour.** Each connected blob is peeled into one-colour pieces (`hue_split_gap` 15), so touching bricks of different
   colours come apart.
7. **Classify each piece.**
   - *Bowl*: big (>= `basket_min_area_frac`) and solid (outer-contour solidity >= 0.65). Its mask is the convex hull, which stays
     solid across glare and any brick lying in it.
   - *Brick in or against a bowl*: found by a finer hue split (red vs orange are 7 units apart) or, for nearly identical hues
     (blue brick in a cyan bowl), by a depth bump over the bowl floor.
   - *Cube*: compact (aspect <= 3.5, fill >= 0.5, not a sliver), median saturation >= 100, hue inside the colour list, height
     <= `cube_max_height` (0.45 m, so a lifted cube is still a cube). A vivid cube-shaped piece rejected *only* because its colour is
     not listed is remembered (`unlisted`), and the app tells you.
   - Small same-hue pieces lying inside a known bowl are fragments of that bowl, not bricks.
8. **Heights.** With a calibrated table plane every piece gets a median height; a piece far taller than allowed is dropped and
   counted (`rejected_tall`).

## 5. Stage 2 - calibration (`SceneTracker.calibrate`, pressed with `Calibrate [C]`)

Done once on a clear table (arm parked, no hands); bricks and bowls may stay.

- **Table plane** (needs depth). RANSAC fit in *disparity* space (1/z is linear in pixel coordinates for a plane, so no camera
  intrinsics are needed), **inside the ROI**. The tolerance grows with distance squared because stereo depth noise does. A plane
  that fits less than 40 % of the table area is rejected with a reason, and calibration falls back to colour-only. Why inside
  the ROI: in a low-angle view a wall bigger than the table used to win the fit, every object then looked a metre "too tall" and
  nothing was detected. Drawing the ROI later refits the plane from the stored calibration frame.
- **Permanent clutter.** Always-dark and always-tall things are remembered so they never count as "something hiding a brick".
- **Table brightness.** The median brightness of the unsaturated pixels in the ROI; the brightness gates follow it.
- **Colour bands.** Each listed colour's hue band is widened to include the matching brick actually seen (e.g. green
  79 +- 14 -> 76 +- 17 for a brick that reads 62 under a locked white balance). It widens, never just shifts, so hues that were
  right in other lighting keep working; never past +-20.
- **Fresh scene.** All tracks are cleared (ids start again at 1).

If the depth gate ever drops everything anyway (any camera pose), a fail-safe switches heights off after 8 updates with nothing
accepted (`DEPTH-OFF` event) until the next calibration.

## 6. Stage 3 - tracking and identity (`tracking/tracker.py`)

### States

| State | Meaning | Id behaviour |
| --- | --- | --- |
| `VISIBLE` | detected (or only briefly undetected) at its place | matched by position |
| `OCCLUDED` | not detected and its spot is covered by the arm, a hand, a same-colour brick or closer depth | id and position kept; only a detection at that spot - or touching the *same* arm/hand - can be it |
| `MOVED_UNSEEN` | not detected and its spot is visible and empty for `vanish_frames` | any new same-colour detection **reuses the id** |
| `HELD` | vanished while the gripper was near (needs `gripper_xy`, not fed by the live app) | follows the gripper |
| `IN_BASKET` | vanished or released over a bowl | `container` = bowl id; reusable by colour |

A cube not detected for more than `forget_after_s` (5 s) is forgotten and its number freed; new objects take the lowest free
number, so cube numbers stay small. Bowls are never forgotten.

### One update

1. **Match** detections to tracks still in place. Cost = distance / gate + hue difference; greedy lowest cost first. The distance
   gate scales with the object's apparent size (perspective), not the image width. Bowls match by **overlap with their remembered
   footprint**, not by centroid, because the centroid jumps when the arm hides half a bowl. The size test compares **real size**
   when depth is known (area x depth^2), so a brick moved nearer to the camera is not "oversized".
2. **Unmatched detections** become *tentative* (`confirm_frames` = 3 hits; misses cost hits, so flicker never burns ids). A
   confirmed one **reclaims** the id of a lost track of the same colour (ties: nearest to where it was last seen, then most
   recently lost; the others are listed as `ambiguous_with`), else gets a new id. A same-colour detection waits while a same-colour
   track is in limbo (uncovered but not yet declared gone), so a brick moved while hidden is not split into two ids.
3. **Unmatched tracks**: is the spot covered? If yes, `OCCLUDED` - but only after `occlude_frames` (3) covered updates in a row,
   so a partly shadowed brick that flickers in and out of detection does not flap. If not covered for `vanish_frames`, it is
   gone (`HELD`, `IN_BASKET` if over a bowl, else `MOVED_UNSEEN`).
4. **Tidy**: forget, drop duplicate bowls, update which bowl a cube is in, emit events.

### Picked up, carried, lifted

- A hidden brick's spot is "covered" only by the arm/hand and by bricks of the **same colour**. A brick of another colour standing
  there proves the hidden one left (bricks can even swap places), so the ghost is freed and the brick is reclaimed by colour
  wherever it lands.
- A new same-colour detection that **touches the same occluder** that covers a hidden brick is that brick, carried off in the
  gripper: it keeps its id.
- A same-colour blob that is really oversized next to a track the tracker would otherwise lose (a brick held up to the camera) is
  **followed, not ignored** (`FOLLOW` event): the track takes its position and outline while its reference size, colour and mask
  are left alone.

### Bowls are fixtures

A bowl keeps the footprint it had when fully visible (refreshed only from views >= 95 % complete). The pieces the arm cuts a bowl
into are merged back into it instead of getting ids (`ABSORB` / `ABSORBED` events); the old track of a bowl that "moved" is dropped
once a same-colour bowl is tracked elsewhere (a leftover after the view changed).

## 7. Stage 4 - the per-frame follower (`tracking/follow.py`, `FastLocator`)

The tracker's result is already a few frames old when drawn. The follower fixes that on every camera frame:

- **Follow.** For each cube the tracker reports as seen and visible, re-segment its own colour (hue +-14, saturation >= 60,
  brightness >= 40: looser than the detector, because it only looks inside a small window) in a window around where it is going
  (last position + last motion), and take the blob nearest the prediction. Nothing is smoothed. The window grows if the brick
  jumped; blobs of the wrong size (two touching bricks, a wall of colour) are refused; the last outline is kept for up to 4 lost
  frames; if the tracker's own detection is more than 150 px away it is trusted instead.
- **Re-acquire.** A cube the tracker has *lost* (hidden, in a bowl, undetected) is searched for on every frame for 3 s near where it
  was, with a tight colour band (red/orange +-6 so an orange bowl is not "the red brick") and a size limit of only 8 % of the brick.
  A few red pixels sticking out of a gripper are enough. While found it is reported as seen, so it is outlined and stays in the
  masked feed. It never accepts a blob that belongs to another tracked cube.

The tracker's own tracks are never modified; the follower returns copies.

## 8. Stage 5 - the feed for the VLA (`tracking/render.py`, `tracking/selection.py`)

Clicking an object cycles it **normal -> focus -> hidden -> normal**:

| Marks | Masked feed |
| --- | --- |
| nothing | everything in colour |
| only hidden objects | everything in colour except the hidden ones |
| any focused object | only the focused objects in colour; hidden ones stay out even inside a focused bowl |

Hidden objects are still tracked. What is painted for an object: its mask if seen; a lost bowl's remembered footprint; a briefly
undetected still cube's last mask (`hold_s` 0.5 s, not if it moves faster than 80 px/s, so a fast cube leaves no trail). Every
change is written atomically to `selection.json` for the VLA side to read.

## 9. Observability (so a bad moment can be understood, not guessed)

- The tracker emits **events** after every update: `NEW`, `RECLAIM`, `STATE`, `FORGOT`, `ABSORB`/`ABSORBED`, `IGNORED`, `FOLLOW`,
  `SWAP`, `DEPTH-OFF`; the app adds `SELECT`, `COLOUR`, `CAMERA`.
- Recording saves the videos plus depth frames, a per-update track log, the settings and the calibration frame, so a run can be
  **replayed** exactly, **analysed** into a one-page report with flags, and **evaluated** with numbers (dropouts, detection rate, id
  churn). See USAGE.md.

## 10. What guards against what

| Problem seen on real recordings | Safeguard |
| --- | --- |
| arm cuts a bowl in pieces: phantom cube, second bowl, bowl "hidden" while in view | footprint, overlap matching, fragment merging |
| partly shadowed brick flips visible/occluded every frame | `occlude_frames` debounce, `hold_s` |
| picked-up brick comes back as a new id | same-colour-only covering, touching-the-arm claim, metric size, follow oversized |
| outline lags a fast brick (tracker result 100-250 ms old) | per-frame follower, 800 px detection |
| lifted / grasped cube vanishes from the feed | re-acquisition, `cube_max_height` 0.45 |
| bricks undetected in shadow / glare | dark-known pixels, relative brightness gate, hole filling, looser shape limits |
| locked camera shifts hues and darkens the image | relative gates, wider colour bands at calibrate, saturation limit 100, unlisted-colour hint |
| nothing detected from a low angle (wall wins the depth plane) | plane fitted in the ROI, inlier check, `DEPTH-OFF` fail-safe, "too tall" banner |
| stale bowls after moving the camera | calibrate restarts tracking, leftover bowls dropped |
| camera auto exposure / white balance drift when the white arm moves in | camera lock (RealSense) |

## 11. The settings that matter

| Setting | Default | Change it when |
| --- | --- | --- |
| `ColorBlobConfig.cube_hues` | red 178+-5, blue 100+-12, green 72+-18 | a colour is not recognised or a new colour is added (Colours panel) |
| `ColorBlobConfig.roi` | none | always: draw it on the table, redo it when the camera moves |
| `ColorBlobConfig.detect_width` | 800 | lower = faster, but small/overlapping objects suffer |
| `ColorBlobConfig.cube_min_saturation` | 100 | a vivid brick reads low saturation (dim light) |
| `ColorBlobConfig.cube_max_height` | 0.45 m | cubes are lifted higher than that |
| `TrackerConfig.forget_after_s` | 5 s | bricks stay away from the table longer |
| `ClassConfig.occlude_frames` / `vanish_frames` | 3 / 5 (cubes) | state flaps / reacts too slowly |
| `TrackerConfig.hold_s` | 0.5 s | the masked feed blinks / trails |
| `FollowConfig.reacquire_s` | 3 s | a grasped cube should be kept in the feed longer |
| `TrackerConfig.max_area_ratio` | 2.5 | colour-only runs where bricks change size a lot |

## 12. Measured results

Two live recordings (1280x720, RealSense with depth), replayed with `scripts/eval_recording.py`.

| Measurement | Before | After |
| --- | --- | --- |
| tracker update time | ~96 ms | ~35-55 ms |
| outline error on fast bricks (up to ~700 px/s), mean / p95 | 12.0 / 55 px | 1.6 / 6.7 px |
| visible still bricks missed by the detector (high-angle recording, 173 s) | 111 | 61 |
| cubes detected, locked-camera recording | 82.9 % | 96.7 % |
| visible still bricks missed, locked-camera recording | 23 | 4 |
| ids issued after 5 s, locked-camera recording | 5 | 0 |
| ids lost during hand pick-ups (first live recording) | all three original ids lost in the first minute | kept through 28-50 s, ignored detections 28 -> 0 |

## 13. Known limits

- **Not detected at all** while a cube is entirely inside a closed hand/gripper (nothing of its colour is visible); it is picked up
  again when any of it shows or when the tracker finds it.
- **Low camera angles:** a bowl partly hidden behind bricks of a similar hue (blue brick next to the cyan bowl, 3 hue units apart)
  can be missed; a higher angle or depth-based splitting would fix it. Draw the ROI again whenever the camera moves.
- Touching bricks of the same colour merge into one blob; the identity of two same-colour bricks that were both hidden and
  rearranged unseen is a guess (`ambiguous_with`, `swap_ids`).
- Colours are bands of hue measured in one scene; at a new venue check the Colours panel and press Calibrate with the bricks on the
  table.
- Positions are in pixels, not metres; the gates compensate by object size, a table-plane homography would make everything
  camera-angle independent.
- The live app does not feed `gripper_xy` (arm joint states), so `HELD` is not used there; carried bricks are covered by the
  occluder-touching rule.
- The camera lock works through the RealSense colour sensor only; a webcam or video file has nothing to lock.
- The antiglare dual-camera fusion (`perception.antiglare`) is a baseline and is not part of this pipeline. Virtual camera output,
  OpenVINO export and power benchmarks are not built.
