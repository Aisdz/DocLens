#!/bin/bash
set -eu
cd "$(dirname "$0")"
chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if [ ! -x "$chrome" ]; then echo 'Google Chrome is required to capture screenshots.'; exit 1; fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
url=$(.venv/bin/python -c 'from pathlib import Path; print(Path("docs/index.html").resolve().as_uri())')
mkdir -p results/screenshots
for view in search compare; do
    "$chrome" --headless --disable-gpu --disable-background-networking --no-first-run --no-default-browser-check \
        --user-data-dir="$work/profile" --window-size=1320,1120 --virtual-time-budget=2200 \
        --screenshot="$work/$view.png" "$url#$view"
    test "$(wc -c < "$work/$view.png")" -gt 25000 || { echo 'Check that the page loads in Chrome.'; exit 1; }
done
if cmp -s "$work/search.png" "$work/compare.png"; then echo 'The two screenshots look identical. Check the page.'; exit 1; fi
cp "$work/search.png" "$work/compare.png" results/screenshots/
echo "Saved search.png and compare.png in $PWD/results/screenshots"
