#!/bin/zsh
# Restart Chart Studio on localhost:8765 and, if Tailscale is installed, expose it to your tailnet (tailscale serve, tailnet-only).
# Per-machine settings (STUDIO_CH_HOST, STUDIO_CH_DIR, CHARTGEN_DATA_ROOT, ...) go in scripts/studio.local.env (git-ignored).
# Stop: pkill -f chartgen.studio ; tailscale serve --http=8765 off
cd "$(dirname "$0")/.." || exit 1
[[ -f scripts/studio.local.env ]] && { set -a; source scripts/studio.local.env; set +a; }
LOG="${CHARTGEN_DATA_ROOT:-${CHARTGEN_DATA:-/Volumes/maxone/chartgen}}/studio/server.log"; mkdir -p "$(dirname "$LOG")"
pkill -f "chartgen.studio" 2>/dev/null; sleep 1
PYTHONPATH=src nohup .venv/bin/python -m chartgen.studio --host 127.0.0.1 > "$LOG" 2>&1 &
if command -v tailscale >/dev/null; then
  tailscale serve status 2>/dev/null | grep -q ":8765" || tailscale serve --bg --http=8765 http://127.0.0.1:8765
fi
sleep 2; head -2 "$LOG"
echo "open http://127.0.0.1:8765 here, or http://<this machine's tailnet name>:8765 from your other devices"
