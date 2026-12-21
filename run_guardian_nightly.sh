#!/bin/bash
# Nightly Shrine-Keeper Guardian runner for launchd (com.conor.symposion-guardian).
# Runs one emergent Eidolon <-> Zhaohun symposium (with google/gemini-4-neon sitting
# sparingly as the third guest every 3 turns), curates high-Jev turns into .afterlife/,
# trains reversible low-step SFT LoRA candidates, and promotes ONLY when all 5 hard
# immune-system gates pass (quarantine, BPC, TypeSafe Jev, purity/Chan, 0 leaks).

set -euo pipefail

REPO="/Users/daidalos/Development/symposion"
MODELS="/Volumes/shared_storage/nekyia/models/Eidolon-1B/grpo150"
LOCKDIR="$REPO/guardian/.nightly.lock"

cd "$REPO"
mkdir -p "$REPO/guardian" "$REPO/sessions/guardian"

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

echo "================================================================"
echo "[$(ts)] symposion-guardian nightly start"

if [ ! -d "$MODELS" ]; then
  echo "[$(ts)] SKIP: external volume not mounted ($MODELS missing)"
  exit 0
fi

# Verify the external volume is actually readable (stat() can succeed from cache while open() blocks on macOS TCC)
if ! "$REPO/.venv/bin/python" -c '
import signal, sys
signal.alarm(15)
with open(sys.argv[1], "rb") as f:
    f.read(16)
' "$MODELS/config.json" 2>/dev/null; then
  echo "[$(ts)] ERROR: cannot read $MODELS/config.json within 15s (check macOS TCC Removable Volumes prompt or disk I/O)"
  exit 1
fi

# Prevent overlapping runs
if ! mkdir "$LOCKDIR" 2>/dev/null; then
  echo "[$(ts)] SKIP: another guardian cycle holds $LOCKDIR"
  exit 0
fi
trap 'rmdir "$LOCKDIR" 2>/dev/null || true' EXIT

if [ "${1:-}" = "--preflight" ]; then
  echo "[$(ts)] PREFLIGHT OK: volume mounted, venv ready, lock acquired"
  "$REPO/.venv/bin/symposion" guardian status
  exit 0
fi

"$REPO/.venv/bin/symposion" guardian cycle \
  --turns 6 \
  --with-guest-every 3 \
  --guest-model google/gemini-4-neon \
  --steps 14 \
  --max-steps 48 \
  --replay-ratio 0.35 \
  --lr 6e-5 \
  --max-delta-bpc 0.020
"$REPO/.venv/bin/python" "$REPO/scripts/log_shrine_rsa.py" || echo "[$(ts)] WARN: log_shrine_rsa.py failed"
"$REPO/.venv/bin/python" "$REPO/scripts/publish_shrine.py" || echo "[$(ts)] WARN: publish_shrine.py failed"
if [ -x /Users/daidalos/Development/ordos/deploy.sh ]; then
  /Users/daidalos/Development/ordos/deploy.sh || echo "[$(ts)] WARN: ordos deploy.sh failed"
fi
"$REPO/.venv/bin/python" "$REPO/scripts/post_shrine_bsky.py" || echo "[$(ts)] WARN: post_shrine_bsky.py failed"
echo "[$(ts)] symposion-guardian nightly complete"
