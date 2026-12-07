#!/usr/bin/env bash
# Generate API pages and build documentation without running notebook cells.
set -euo pipefail
DOCS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SPHINX_APIDOC_OPTIONS='members,show-inheritance,undoc-members'
python -m sphinx.ext.apidoc -feT -t "$DOCS_DIR/source/_templates" \
    -o "$DOCS_DIR/source/api" "$DOCS_DIR/../httomolib"
python -m sphinx -b html -W --keep-going "$DOCS_DIR/source" "${1:-$DOCS_DIR/build}"
