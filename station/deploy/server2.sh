#!/usr/bin/env bash
# Pretoria Crowd Pullers on server-2. Idempotent; run as root after the code is
# unpacked in /root/crowdpullers-upload (see station/README.md).
set -euo pipefail
SRC=/root/crowdpullers-upload
APP=/srv/crowdpullers
STATE=/var/lib/crowdpullers
DOMAIN=crowdpullers.groupbench.com
export DEBIAN_FRONTEND=noninteractive

if ! command -v icecast2 >/dev/null; then
  echo "icecast2 icecast2/icecast-setup boolean false" | debconf-set-selections
  apt-get update -qq
  apt-get install -y -qq icecast2 >/dev/null
fi

id crowdpullers >/dev/null 2>&1 || useradd --system --home-dir "$STATE" --shell /usr/sbin/nologin crowdpullers
install -d -o crowdpullers -g crowdpullers -m 0750 "$STATE"
install -d -m 0755 "$APP" "$APP/web"
install -m 0644 "$SRC/app.py" "$SRC/station.toml" "$APP/"
install -m 0644 "$SRC"/web/* "$APP/web/"

ENV="$STATE/env"
if [ ! -f "$ENV" ]; then
  ( umask 077
    { echo "ICECAST_SOURCE_PASSWORD=$(openssl rand -hex 16)"
      echo "ICECAST_ADMIN_PASSWORD=$(openssl rand -hex 16)"
      echo "STATION_HOST=$DOMAIN"
      echo "HOSTS="; } > "$ENV" )
fi
chown crowdpullers:crowdpullers "$ENV"; chmod 0600 "$ENV"
SOURCE=$(grep '^ICECAST_SOURCE_PASSWORD=' "$ENV" | cut -d= -f2)
ADMIN=$(grep '^ICECAST_ADMIN_PASSWORD=' "$ENV" | cut -d= -f2)

[ -f /etc/icecast2/icecast.xml.orig ] || cp /etc/icecast2/icecast.xml /etc/icecast2/icecast.xml.orig
sed -e "s/@SOURCE@/$SOURCE/g" -e "s/@ADMIN@/$ADMIN/g" -e "s/@HOST@/$DOMAIN/g" "$SRC/deploy/icecast.xml" > /etc/icecast2/icecast.xml
chown root:icecast /etc/icecast2/icecast.xml; chmod 0640 /etc/icecast2/icecast.xml
install -d -o icecast2 -g icecast -m 0750 /var/log/icecast2
ln -sf /dev/null /var/log/icecast2/access.log
sed -i 's/^ENABLE=.*/ENABLE=true/' /etc/default/icecast2 2>/dev/null || true
systemctl enable icecast2 >/dev/null 2>&1 || true
systemctl restart icecast2

install -m 0644 "$SRC/deploy/crowdpullers.service" /etc/systemd/system/crowdpullers.service
systemctl daemon-reload
systemctl enable crowdpullers >/dev/null 2>&1
systemctl restart crowdpullers

# hosts' audio: TLS on :8443 with Caddy's certificate (Caddy cannot carry a source)
command -v stunnel >/dev/null || apt-get install -y -qq stunnel4 >/dev/null
install -m 0644 "$SRC/deploy/stunnel.conf" /etc/stunnel/crowdpullers.cfg
install -m 0755 "$SRC/deploy/cert-sync.sh" /usr/local/sbin/crowdpullers-cert-sync
install -m 0644 "$SRC/deploy/crowdpullers-source.service" "$SRC/deploy/crowdpullers-cert.service" "$SRC/deploy/crowdpullers-cert.timer" /etc/systemd/system/
systemctl daemon-reload
ufw status | grep -q '^8443/tcp' || ufw allow 8443/tcp >/dev/null

install -m 0644 "$SRC/deploy/crowdpullers.caddy" /etc/caddy/crowdpullers.caddy
if ! grep -q '^import crowdpullers.caddy' /etc/caddy/Caddyfile; then
  cp /etc/caddy/Caddyfile "/etc/caddy/Caddyfile.bak-crowdpullers-$(date +%Y%m%d%H%M%S)"
  printf '\nimport crowdpullers.caddy\n' >> /etc/caddy/Caddyfile
fi
caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null
systemctl reload caddy

# the certificate exists once Caddy has obtained it; until then the source port waits
for i in $(seq 1 30); do [ -f /var/lib/caddy/.local/share/caddy/certificates/acme-v02.api.letsencrypt.org-directory/$DOMAIN/$DOMAIN.crt ] && break; sleep 2; done
/usr/local/sbin/crowdpullers-cert-sync
systemctl enable --now crowdpullers-cert.timer >/dev/null 2>&1
systemctl enable crowdpullers-source >/dev/null 2>&1
systemctl restart crowdpullers-source

sleep 2
systemctl is-active icecast2 crowdpullers crowdpullers-source caddy
curl -s -o /dev/null -w "station %{http_code}\n" http://127.0.0.1:8780/api/state
curl -s -o /dev/null -w "icecast %{http_code}\n" http://127.0.0.1:8100/status-json.xsl
