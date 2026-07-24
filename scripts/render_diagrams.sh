#!/usr/bin/env bash
# Render all graphviz sources in docs/diagrams/ to SVG (committed) next to the .dot.
set -euo pipefail
cd "$(dirname "$0")/.."
for f in docs/diagrams/*.dot; do
  out="${f%.dot}.svg"
  dot -Tsvg "$f" -o "$out"
  echo "rendered $out"
done
