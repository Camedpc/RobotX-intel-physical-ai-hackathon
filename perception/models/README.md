# models/

`hand_yolov8n_ft2.xml/.bin` - OpenVINO IR (FP16, input 1x3x640x640 RGB 0..1, output 1x5x8400 = cx, cy, w, h, hand score) used by
`perception.safety.YoloHandGuard`. 6.4 MB.

**Provenance.** Base: `hand_yolov8n.pt` (6,237,883 bytes, sha256 `3991202e...c6f29`) from
https://huggingface.co/Bingsu/adetailer (repo header: license apache-2.0; the card does not say which dataset trained this
file; the card lists wider_face and skytnt/anime-segmentation as repo datasets, and two Roboflow hand datasets, AnHDet and
hand-detection-fuao9, for the Hand models; mAP50 0.767 as published). Loaded only in an isolated venv after listing its
pickle imports (ultralytics / torch modules only). Fine-tuned with Ultralytics (AGPL-3.0, training tool only; the runtime code
does not import it) on 1 recording (1280x720, one person) + 11 hand-free robot episodes, see
`../training/hand_yolo/README.md`. Check the licences above before using this outside the hackathon.

**Why fine-tuned.** The public model reports the white robot gripper as a hand (score up to 0.72 on hand-free episodes).
