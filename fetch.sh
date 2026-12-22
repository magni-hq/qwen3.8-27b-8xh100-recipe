#!/usr/bin/env bash
# Download the engine into assets/ and check every file against its pinned sha256. Safe to re-run.
# Needs: gh (logged in with access to this repository), zstd, about 25 GB free.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
REPO="${RECIPE_REPO:-magni-hq/qwen3.8-27b-8xh100-recipe}"
TAG="${RECIPE_TAG:-v1.0.0}"
TREES=specpilot-trees-1058dc29-build2-a11-0634.tar.zst
VENV=specpilot-venv-1058dc29.tar.zst
mkdir -p assets/download
for c in gh zstd sha256sum; do command -v "$c" >/dev/null || { echo "missing command: $c" >&2; exit 1; }; done
if [[ ! -f assets/.ready ]] || ! cmp -s assets/.ready engine.sha256; then
  (cd assets/download && sha256sum --status -c ../../engine.sha256 2>/dev/null) \
    || gh release download "$TAG" --repo "$REPO" --dir assets/download --clobber --pattern 'specpilot-*'
  (cd assets/download && sha256sum -c ../../engine.sha256)
  rm -rf assets/specpilot-venv assets/batch-dflash2-radix-final
  mkdir assets/specpilot-venv
  cat assets/download/$VENV.part* | zstd -dc | tar -xf - --no-same-owner --strip-components=1 -C assets/specpilot-venv
  zstd -dc "assets/download/$TREES" | tar -xf - --no-same-owner -C assets ./batch-dflash2-radix-final
  test -x assets/specpilot-venv/venv/bin/python
  cp engine.sha256 assets/.ready
  rm -rf assets/download
fi
echo "engine ready in assets/"
