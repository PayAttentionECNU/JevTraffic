#!/usr/bin/env bash
# Push the working tree (code, third_party, data) to the experiment server; pull results back with --pull.
# Server-only outputs (results/, logs/, records/, ckpt/, data/{finetune,sumo_finetune,sumo_unitsa}/) are excluded, so --delete never touches them.
set -euo pipefail
cd "$(dirname "$0")/.."

# The server address is not in the repo: set REMOTE (user@host) and PORT in the environment or in .sync.env (git-ignored).
if [ -f .sync.env ]; then . ./.sync.env; fi
: "${REMOTE:?set REMOTE=user@host in the environment or in .sync.env}"
PORT=${PORT:-22}
DIR=${DIR:-zzy/JevTraffic}

if [ "${1:-}" = "--pull" ]; then
  rsync -az -e "ssh -p $PORT" "$REMOTE:$DIR/results/" results/
  exit 0
fi
rsync -az --delete -e "ssh -p $PORT" \
  --exclude .git/ --exclude .sync.env --exclude .venv/ --exclude __pycache__/ --exclude records/ --exclude results/ --exclude logs/ \
  --exclude '/dl_*.log' --exclude /ckpt/ --exclude /data/finetune/ --exclude /data/sumo_finetune/ --exclude /data/sumo_unitsa/ \
  --exclude 'third_party/USTBench/CityFlow/build/' --exclude '*.egg-info/' \
  --exclude /third_party/TransSimHub/docs/ --exclude /third_party/TransSimHub/examples/ \
  --exclude /third_party/TransSimHub/benchmark/ --exclude /third_party/TransSimHub/assets/ \
  ./ "$REMOTE:$DIR/"
echo "synced to $REMOTE:$DIR"
