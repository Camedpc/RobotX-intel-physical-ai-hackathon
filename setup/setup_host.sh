#!/usr/bin/env bash
# Station host setup (run once per laptop, needs sudo): Intel Edge Pack GPU/NPU drivers for Ubuntu 26.04,
# Node.js for the Studio UI, clinfo, and the render/video/dialout groups. Reboot afterwards.
set -euo pipefail

echo "==> Groups: render/video (iGPU+NPU), dialout (SO-101 serial)"
sudo usermod -aG render,video,dialout "$USER"

echo "==> Edge Pack: Kobuk GPG key + PPA (resolute)"
sudo install -d -m 0755 /etc/apt/keyrings
curl -fsSL "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x0c0e6af955ce463c03fc51574d098d70afbe5e1f" \
  | sudo gpg --yes --dearmor -o /etc/apt/keyrings/kobuk-ppa.gpg
sudo tee /etc/apt/sources.list.d/kobuk-ppa.sources > /dev/null <<EOF
Types: deb
URIs: https://snapshot.ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu/20260830T100000Z/
Suites: resolute
Components: main
Signed-By: /etc/apt/keyrings/kobuk-ppa.gpg
EOF

echo "==> Edge Pack: Intel GPG key + repo"
curl -fsSL "https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB" \
  | sudo gpg --yes --dearmor -o /etc/apt/keyrings/intel-edge-pack.gpg
sudo tee /etc/apt/sources.list.d/intel-edge-pack.sources > /dev/null <<EOF
# External repo
Types: deb
URIs: https://apt.repos.intel.com/edgepack
Suites: resolute
Components: stable
Signed-By: /etc/apt/keyrings/intel-edge-pack.gpg
Enabled: yes
EOF
sudo tee /etc/apt/preferences.d/intel-edge-pack > /dev/null <<EOF
Package: *
Pin: origin apt.repos.intel.com
Pin-Priority: 1001
EOF

echo "==> apt update + install Edge Pack, Node.js, tools"
sudo apt update
sudo apt install -y --allow-downgrades intel-edge-base-standard nodejs npm clinfo

echo
echo "==> DONE. node $(node --version 2>/dev/null || echo '?')"
echo "SETUP COMPLETE - now reboot: sudo reboot"
