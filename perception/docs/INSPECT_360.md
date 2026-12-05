# Edges, corners and faces of the brick during the 360 inspection

`perception.inspect360` follows the Duplo 2x2 brick in the wrist camera while the wrist turns around it, and gives
for every frame of the rotation: the 8 corners, the 12 edges, which of them are in view, and the 6 faces, each with
a name it keeps for the whole episode.

```
python perception/scripts/inspect_360.py DATASET --episodes 16 17 --out outputs/inspect360
```

`DATASET` is the "360 inspecting" folder (`lerobot_dataset/` for the joint readings, `videos_per_episode/` for the
wrist videos). Per episode it writes `episode_NNN_overlay.mp4`, `episode_NNN_sheet.jpg` (12 frames) and
`episode_NNN.jsonl`, one line per frame of the rotation:

| field | meaning |
| --- | --- |
| `frame`, `roll` | video frame, wrist-roll reading |
| `corners` | 8 pixel positions; corner `i` is at brick (x, y, z) = (bit 0, bit 1, bit 2) of `i`, so 0-3 are on the hollow face and 4-7 on the stud face. Hidden corners are included. |
| `visible_corners` | indices of the corners on a face that is turned to the camera |
| `edges` | 12 entries: `corners` (the two ends), `visible` |
| `faces` | 6 entries: `name` (`studs`, `hollow`, `A`, `B`, `C`, `D`), `role` (`dessus`, `dessous`, `cote`), `visible` |
| `centre_mm`, `R` | brick centre and axes in the camera frame |
| `overlap` | intersection over union of the model's outline and the segmented brick, a per-frame quality score |

**Names and roles.** A name belongs to the plastic: `studs` is the face with the four studs, `hollow` the open
face, `A` to `D` the four walls, counter-clockwise seen from the stud side. A role says how the brick lies:
`dessus` is the face turned up, `dessous` the one on the table, the other four are `cote`. A brick lying on a wall
has a wall as `dessus` and `studs` and `hollow` among its `cote`. A 2x2 brick looks the same every quarter turn, so
which wall is called `A` is arbitrary at the start of an episode; from there on it is the same wall.

## How it works

1. **The rotation.** During the inspection only the wrist-roll joint moves. `rotation_phase` takes the stretch of
   the episode where the other four arm joints stay within a few units of where they are when the roll peaks.
2. **Segmentation.** The brick is the coloured blob on the grey cloth (Lab chroma against the image median), plus
   dark pixels touching it (black tape, deep shadow). Its convex outline is what the model is fitted to. Plates at
   the image border are dropped by size and shape; outline points under the gripper fingers or at the border are
   not used.
3. **One pose for the whole rotation.** The camera is fixed to the gripper, so when the wrist rolls, the brick turns
   in the camera frame about the roll axis by an angle proportional to the joint reading. The pose in every frame
   then follows from the pose in one reference frame. That pose is found by fitting a 3D model of the brick (box
   31.8 x 31.8 x 19.2 mm and the four stud rims) to the outline in about 36 frames at once. This is what makes the
   faces keep their identity: there is one brick, placed once.
   The axis and the angle per joint unit belong to the camera mount; `wrist_orbit()` holds the values measured on
   ten episodes (1.79 degrees per unit, the 187 units of the sweep are 335 degrees). `--self-calibrate` finds them
   again from the brick's path in the image.
   The image is one to two frames behind the joint reading (at 3.6 degrees per frame that is several degrees, and
   it makes the forward and the return sweep disagree). The fit is repeated for a few lags and the best is kept
   (`lag_frames` in `summary.json`).
4. **Studs or hollow.** A brick lying flat has almost the same outline either way up. The inside of its top face
   decides: edges where the four stud rims should be, against edges where the inner rim of the tube should be, over all frames.
   If the fit had it upside down, it is turned over and refitted.
5. **Following the arm.** The operator's other joints drift by a few units during the rotation and the roll joint
   has backlash, so the single pose is a few pixels off in places. Each frame gets a small correction fitted to its
   own outline, started from its neighbour's correction and held close both to it and to the whole-rotation pose.
   The correction is kept small on purpose: an outline cannot tell a brick tipped slightly towards the camera from
   one tipped slightly away, so a free per-frame fit swaps the stud end and the hollow end.

## Measured on episodes 16 to 26 (the 11 episodes that exist as separate videos, 2,939 frames of rotation)

| | |
| --- | --- |
| outline error of the whole-rotation fit | 1.5 to 3.0 px RMS per episode |
| overlap of the model outline with the segmented brick | median 0.93 to 0.975 per episode; worst tenth of frames 0.85 to 0.955 |
| studs / hollow on the six bricks lying flat | 6 of 6 right; the vote is 0 to 23 % for hollow faces and 84 % for stud faces |
| lag found | 0 to 2.25 frames, 1.5 in most episodes |
| time | about 40 s per episode on a laptop |

Overlap measures the outline only. It stayed above 0.92 on frames where an earlier version had the stud end and the
hollow end exchanged, so it does not prove the faces are right; those were checked by eye on the contact sheets
(12 frames per episode), with the black tape of episodes 23 and 25 as a landmark.

## Limits

- The 640x480 camera model is taken as the centre 960x720 of the 1280x720 calibration, scaled by 2/3. Other focal
  lengths fit the outlines about as well, so distances (`centre_mm`) carry that doubt; pixel positions do not.
- Outlines only: an edge between two faces is placed by the model, not detected in the image. Where the fingers
  cover part of the brick the pose leans on the whole-rotation fit.
- One brick, on the cloth, with a colour that stands out from it.
- The dataset's episodes 0 to 15 exist only as concatenated AV1 video; the script reads `videos_per_episode/`.
