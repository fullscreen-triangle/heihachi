#!/usr/bin/env bash
# Copy Caddy's certificate for the station into stunnel's pem; reload stunnel when it changed.
set -euo pipefail
D=/var/lib/caddy/.local/share/caddy/certificates/acme-v02.api.letsencrypt.org-directory/crowdpullers.groupbench.com
PEM=/etc/stunnel/crowdpullers.pem
TMP=$(mktemp)
cat "$D/crowdpullers.groupbench.com.crt" "$D/crowdpullers.groupbench.com.key" > "$TMP"
if ! cmp -s "$TMP" "$PEM" 2>/dev/null; then
  install -o stunnel4 -g stunnel4 -m 0600 "$TMP" "$PEM"
  systemctl reload-or-restart crowdpullers-source 2>/dev/null || true
fi
rm -f "$TMP"
