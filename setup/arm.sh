#!/usr/bin/env bash
# SO-101 arm helper for the RobotX station. Wraps lerobot from the Physical AI Studio backend venv.
#
#   ./arm.sh scan      <follower|leader>      list which motor IDs answer
#   ./arm.sh setup     <follower|leader>      give fresh motors their IDs (one motor at a time)
#   ./arm.sh calibrate <follower|leader>      record middle pose + joint ranges
#   ./arm.sh swap      <follower|leader> A B  swap two motor IDs (e.g. 5 6)
#   ./arm.sh shift     <role> <joint> <steps> shift a joint's zero (1024 steps = 90 deg)
#   ./arm.sh monitor                          live raw positions of both arms (torque off)
#   ./arm.sh teleop                           leader drives follower at 30 Hz
#
# Ports, calibration names and the Studio path come from setup/arms.env (copy arms.env.example).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/arms.env" ] && source "$HERE/arms.env"

STUDIO_DIR="${STUDIO_DIR:-$HOME/physical-ai-studio}"
FOLLOWER_PORT="${FOLLOWER_PORT:-/dev/ttyACM0}"
LEADER_PORT="${LEADER_PORT:-/dev/ttyACM1}"
FOLLOWER_ID="${FOLLOWER_ID:-erh_follower}"
LEADER_ID="${LEADER_ID:-erh_leader}"
BIN="$STUDIO_DIR/application/backend/.venv/bin"

if [ ! -x "$BIN/lerobot-calibrate" ]; then
  echo "lerobot not found in $BIN. Run: cd $STUDIO_DIR/application/backend && uv sync --extra xpu" >&2
  exit 1
fi

# Serial ports belong to the dialout group. Right after `usermod -aG dialout` the current
# login doesn't have the group yet, so borrow it through sudo instead of logging out.
run() {
  if id -nG | grep -qw dialout; then "$@"; else sudo -u "$USER" -g dialout "$@"; fi
}

role_args() {  # $1 = follower|leader
  case "$1" in
    follower) echo "--robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=$FOLLOWER_ID" ;;
    leader)   echo "--teleop.type=so101_leader --teleop.port=$LEADER_PORT --teleop.id=$LEADER_ID" ;;
    *) echo "role must be follower or leader" >&2; exit 1 ;;
  esac
}
port_of() { [ "$1" = follower ] && echo "$FOLLOWER_PORT" || echo "$LEADER_PORT"; }
calib_of() {
  local d="$HOME/.cache/huggingface/lerobot/calibration"
  [ "$1" = follower ] && echo "$d/robots/so_follower/$FOLLOWER_ID.json" || echo "$d/teleoperators/so_leader/$LEADER_ID.json"
}

cmd="${1:-}"; shift || true
case "$cmd" in
  scan)      run "$BIN/python" "$HERE/scan_motors.py" "$(port_of "${1:?role}")" ;;
  setup)     run "$BIN/lerobot-setup-motors" $(role_args "${1:?role}") ;;
  calibrate) run "$BIN/lerobot-calibrate" $(role_args "${1:?role}") ;;
  swap)      run "$BIN/python" "$HERE/swap_ids.py" "$(port_of "${1:?role}")" "${2:?id A}" "${3:?id B}" ;;
  shift)     run "$BIN/python" "$HERE/shift_joint.py" "$(port_of "${1:?role}")" "$(calib_of "$1")" "${2:?joint}" "${3:?steps}" ;;
  monitor)   run "$BIN/python" "$HERE/monitor_arms.py" "$FOLLOWER_PORT" "$LEADER_PORT" ;;
  teleop)    run "$BIN/lerobot-teleoperate" $(role_args follower) $(role_args leader) --fps=30 ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
