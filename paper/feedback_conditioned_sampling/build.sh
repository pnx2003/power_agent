#!/bin/sh
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
cd "$(dirname "$0")"
if command -v latexmk >/dev/null 2>&1; then
 exec latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
fi
if command -v tectonic >/dev/null 2>&1; then
 exec tectonic --keep-logs --keep-intermediates main.tex
fi
if [ -x ./tools/tectonic ]; then
 exec ./tools/tectonic --keep-logs --keep-intermediates main.tex
fi
printf "%s\n" "Install latexmk or Tectonic, or upload the source archive to Overleaf." >&2
exit 1
