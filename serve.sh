#!/usr/bin/env bash
# Start the recipe on all 8 GPUs, check it, and keep serving on http://127.0.0.1:8000/v1.
#   ./serve.sh               start        ./serve.sh --stop       stop
#   ./serve.sh --dry-run --mock-8xh100    print the exact commands, start nothing
#   ./serve.sh --rollback    replace the running fleet with stock vLLM 0.34.0 on the same weights
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
case "${1:-}" in
  --stop) exec ./repro.sh --stop ;;
  --rollback) shift; exec ./repro.sh --build v1-rollback --replace-running --keep-running "$@" ;;
esac
[[ -f assets/.ready ]] || ./fetch.sh
exec ./repro.sh --specpilot-tree assets/batch-dflash2-radix-final --specpilot-venv assets/specpilot-venv \
  --target-overlay-dir overlay --keep-running "$@"
