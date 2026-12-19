#!/usr/bin/env bash
# Use the existing file provider. Verify the previous dashboard before replacing it.
set -euo pipefail
cd "$HOME/aux-opt-p3743"
dir="$HOME/vllm/examples/deployment/telemetry/grafana/dashboards"
dash="$dir/vllm-qwen38-rtxpro5000.json"
case "$1" in
  apply)
    from=before
    to=dashboard
    curl -fsS http://127.0.0.1:8007/metrics | grep '^xz_asr_preview_gap_seconds_count ' >/dev/null
    ;;
  restore)
    from=dashboard
    to=before
    ;;
  *) exit 2 ;;
esac
cmp "telemetry/$from.json" "$dash"
stage=$(mktemp "$dir/.asr43.XXXXXXXX")
trap 'rm -f "$stage"' EXIT
install -m 664 "telemetry/$to.json" "$stage"
cmp "telemetry/$from.json" "$dash"
mv -f "$stage" "$dash"
cmp "telemetry/$to.json" "$dash"
