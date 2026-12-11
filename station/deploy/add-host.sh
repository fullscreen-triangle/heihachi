#!/usr/bin/env bash
# Give a host a link. Prints only the link; run it with its output going to a file.
#   ssh olduvai 'bash -s' NAME < station/deploy/add-host.sh > host-link.txt
set -euo pipefail
NAME="${1:?name}"
ENV=/var/lib/crowdpullers/env
TOKEN=$(openssl rand -hex 24)
CUR=$(grep '^HOSTS=' "$ENV" | cut -d= -f2-)
NEW=$( { printf '%s' "$CUR" | tr ',' '\n' | grep -v -e "^$NAME:" -e '^$' || true; echo "$NAME:$TOKEN"; } | paste -sd, -)
sed -i "s|^HOSTS=.*|HOSTS=$NEW|" "$ENV"
systemctl restart crowdpullers
echo "https://crowdpullers.groupbench.com/host#t=$TOKEN"
