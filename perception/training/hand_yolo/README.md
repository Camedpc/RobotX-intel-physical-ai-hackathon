# Hand model: how `models/hand_yolov8n_ft2` was made

Scripts exactly as they were run (they contain absolute paths of the machine they ran on; edit the constants at the top).
They need `ultralytics` + `openvino` + `torch`, so use a separate venv, NOT the project one (the runtime needs only openvino).

1. `build_dataset.py` - positives from a hand recording (labels: YOLO box >= 0.55 that is not the idle gripper, or a changed
   skin-coloured blob that is not orange paint; position alone never decides), negatives from hand-free robot episodes
   (empty label files). Holds out the last 40 % of the recording and episodes 024-026.
2. `train.py` - fine-tunes the public `hand_yolov8n.pt` (20 epochs, 640 px, Apple MPS ~8 min).
3. `export_ov.py` - `best.pt` -> OpenVINO IR, FP16, static 1x3x640x640 (needs the warm-up forward pass, see the script).
4. `evaluate.py` - original vs fine-tuned: recall on hand frames, false hands on robot-only frames, longest gap.

Labels are pseudo-labels (no human labelling). To retrain for the real rig: record a few minutes with several people's hands
(all poses: reaching, holding a brick, resting, near the arm base) AND with the arm moving and nobody in view, then repeat 1-4.
