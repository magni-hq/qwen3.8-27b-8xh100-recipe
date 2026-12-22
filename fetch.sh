#!/usr/bin/env bash
# Download the engine into assets/ and check every file against its pinned sha256. Safe to re-run.
# Needs: zstd, patch, about 25 GB free, and gh (logged in with access to this repository) unless the files are already in assets/download.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
REPO="${RECIPE_REPO:-magni-hq/qwen3.8-27b-8xh100-recipe}"
TAG="${RECIPE_TAG:-v1.0.0}"
TREES=specpilot-trees-1058dc29-build2-a11-0634.tar.zst
VENV=specpilot-venv-1058dc29.tar.zst
mkdir -p assets/download
for c in zstd patch sha256sum; do command -v "$c" >/dev/null || { echo "missing command: $c" >&2; exit 1; }; done
WANT=$(cat engine.sha256 patches/*.patch | sha256sum)
if [[ "$(cat assets/.ready 2>/dev/null)" != "$WANT" ]]; then
  (cd assets/download && sha256sum --status -c ../../engine.sha256 2>/dev/null) \
    || gh release download "$TAG" --repo "$REPO" --dir assets/download --clobber --pattern 'specpilot-*'
  (cd assets/download && sha256sum -c ../../engine.sha256)
  rm -rf assets/specpilot-venv assets/batch-dflash2-radix-final
  mkdir assets/specpilot-venv
  cat assets/download/$VENV.part* | zstd -dc | tar -xf - --no-same-owner --strip-components=1 -C assets/specpilot-venv
  zstd -dc "assets/download/$TREES" | tar -xf - --no-same-owner -C assets ./batch-dflash2-radix-final
  test -x assets/specpilot-venv/venv/bin/python
  for p in patches/*.patch; do patch -s -p1 -d assets/specpilot-venv/venv/lib/python3.11/site-packages < "$p"; done
  echo "$WANT" > assets/.ready
  rm -rf assets/download
fi
echo "engine ready in assets/"
