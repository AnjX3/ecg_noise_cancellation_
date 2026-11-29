#!/usr/bin/env bash
# Build report/report.pdf from report/report.md.
# Needs pandoc (tested 2.12) and Google Chrome (headless print to PDF).
# Run from anywhere: bash report/build.sh
set -euo pipefail
cd "$(dirname "$0")"

CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"

pandoc report.md --standalone --self-contained --mathml \
  --css style.css --resource-path=.:.. -o report.html

"$CHROME" --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$PWD/report.pdf" "file://$PWD/report.html"

echo "Wrote $PWD/report.pdf"
