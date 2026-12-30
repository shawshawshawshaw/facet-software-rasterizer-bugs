#!/bin/bash
# Reference solution. `files/` holds the changed files, `fix.patch` shows the same change as a diff.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cp -R "$here/files/." /app/
rm -f /app/facet/clip.py
rm -f /app/facet/depth.py
rm -f /app/facet/painter.py
rm -f /app/facet/screen.py
