#!/bin/bash
# Restore the two files that were active before XZSS P30.
set -euo pipefail
cd "$HOME/aux-opt-p3036/telemetry"
root="$HOME/vllm/examples/deployment/telemetry"
dash="$root/grafana/dashboards/vllm-qwen38-rtxpro5000.json"
cmp dashboard.json "$dash"
cmp scrape.yml "$root/prometheus.yml"
docker exec -i telemetry-prometheus-1 promtool check config /dev/stdin <original.yml
install -m 664 original.json "$dash.before-p30"
mv "$dash.before-p30" "$dash"
# The bind mount points at a single inode.
cat original.yml >"$root/prometheus.yml"
docker kill --signal=HUP telemetry-prometheus-1
systemctl --user disable --now xz-telemetry.service
