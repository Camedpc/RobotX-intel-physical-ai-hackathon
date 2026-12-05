#!/usr/bin/env bash
# Start the Physical AI Studio backend inside a memory cap.
#
# If a camera worker runs away (we hit this when the depth bridge wasn't running: Studio's camera
# listing hangs on unfed v4l2loopback devices and grows by GBs per second), the kernel kills only that
# worker instead of the whole desktop. Start the depth bridge first: src/depth_bridge/README.md.
#
#   setup/studio.sh            backend on :7860 (run the UI separately: cd application/ui && npm run start)
#   STUDIO_MEM=24G setup/studio.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/arms.env" ] && source "$HERE/arms.env"
STUDIO_DIR="${STUDIO_DIR:-$HOME/physical-ai-studio}"

if ! pgrep -f "depth_bridge.*bridge.py|bridge.py" >/dev/null && [ -e /dev/video40 ]; then
  echo "WARNING: the depth bridge isn't running. Opening the environment would hang Studio's cameras." >&2
  echo "         Start it first: cd src/depth_bridge && uv run bridge.py" >&2
fi

cd "$STUDIO_DIR/application/backend"
exec systemd-run --user --scope -p MemoryMax="${STUDIO_MEM:-20G}" -p MemorySwapMax=0 -p OOMPolicy=continue \
  uv run --extra xpu physicalai-studio serve
