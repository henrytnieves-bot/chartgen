#!/bin/bash
# Assemble the flat cloud code directory and tar it.  Usage: experiments/aws/full/make_code_tar.sh [DIR=/tmp/fullcode]  -> DIR and DIR.tar.gz (members at the top level)
set -e
R="$(cd "$(dirname "$0")/../../.." && pwd)"; D="${1:-/tmp/fullcode}"
rm -rf "$D"; mkdir -p "$D"
for f in build_cache_cloud.py train_full_aws.py entry_full.py; do cp "$R/experiments/aws/full/$f" "$D/"; done
cp "$R/experiments/aws/aws_common.py" "$R/experiments/aws/widen.py" "$D/"
cp -R "$R/src/chartgen" "$D/chartgen"
ADT="$("$R/.venv/bin/python" -c 'import adtof_pytorch,os;print(os.path.dirname(adtof_pytorch.__file__))')"
cp -R "$ADT" "$D/adtof_pytorch"
find "$D" -name __pycache__ -type d -prune -exec rm -rf {} +
tar czf "$D.tar.gz" -C "$D" .
echo "code dir $D ($(du -sh "$D" | cut -f1)); tar $D.tar.gz ($(du -sh "$D.tar.gz" | cut -f1))"; ls "$D"
