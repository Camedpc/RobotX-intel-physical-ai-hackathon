#!/usr/bin/env bash
# Create the virtual cameras the depth bridge writes to (needs sudo). Persists across reboots.
#   /dev/video40 = overhead_depth, /dev/video41 = side_depth, /dev/video42 = overhead_rgb, /dev/video43 = side_rgb
# Stop the bridge and Studio's camera previews first: the module can't reload while a device is open.
set -euo pipefail
OPTS='devices=4 video_nr=40,41,42,43 card_label="overhead_depth,side_depth,overhead_rgb,side_rgb" exclusive_caps=1'
echo "options v4l2loopback $OPTS" | sudo tee /etc/modprobe.d/robotx-depth.conf >/dev/null
echo v4l2loopback | sudo tee /etc/modules-load.d/robotx-depth.conf >/dev/null
echo 'SUBSYSTEM=="video4linux", ATTR{name}=="overhead_depth|side_depth|overhead_rgb|side_rgb", GROUP="video", MODE="0660"' | sudo tee /etc/udev/rules.d/70-robotx-depth.rules >/dev/null
sudo udevadm control --reload-rules
sudo modprobe -r v4l2loopback 2>/dev/null || true
sudo modprobe v4l2loopback
sudo udevadm trigger --subsystem-match=video4linux; sleep 1
ls -l /dev/video4[0-3]
echo "LOOPBACK_READY"
