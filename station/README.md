# Pretoria Crowd Pullers: the station

Friends talking over music they love, public only while a host is on air. It runs at
https://crowdpullers.groupbench.com. Its shows:

- Friday: new music.
- Saturday: Man's Folly.
- Sunday: a guest DJ, or off air.

Nothing is recorded, and there is no replay. Messages from listeners are deleted when a show
ends. Only tracklists are kept, so the artists played are known.

## How it runs (server-2)

| Part | Where |
|---|---|
| Listener page, host page, API (`app.py`, standard library only) | `crowdpullers.service`, 127.0.0.1:8780, code in `/srv/crowdpullers` |
| Audio relay | Icecast 2.5 on 127.0.0.1:8100, mount `/live`, no dump file, access log to `/dev/null` |
| Listeners | Caddy at `https://crowdpullers.groupbench.com`; `/live` takes GET only |
| Hosts' audio | `crowdpullers-source.service` (stunnel) on :8443 TLS, passing bytes to Icecast |
| Certificate for :8443 | Caddy's, copied daily by `crowdpullers-cert.timer` |
| State | `/var/lib/crowdpullers`: `env` (passwords and host tokens, 0600) and `tracklists.json` |

Hosts send audio to :8443 rather than through Caddy. Icecast source clients (ffmpeg, Mixxx,
BUTT) send the stream as one request body of undeclared length. Over HTTP/1.1 through a proxy,
such a body reads as empty, so Icecast never received the audio.

The station goes on air when a stream connects on `/live`. It takes that weekday's slot from
`station.toml`. It goes off air 5 minutes after the stream ends. The tracklist fills itself
from the stream's `Artist - Title` metadata. Hosts can add, remove, retitle and end shows on
the host page.

## Deploy

From this folder:

```bash
tar czf - app.py station.toml web deploy | ssh olduvai 'rm -rf /root/crowdpullers-upload && mkdir -p /root/crowdpullers-upload && tar xzf - -C /root/crowdpullers-upload'
ssh olduvai 'bash /root/crowdpullers-upload/deploy/server2.sh'
```

The script can be run again safely: it keeps the existing `env`.

## Hosts

Each host has a link to `/host#t=<token>`, which shows the stream settings and the messages.
To make one, send the output to a file, never to the screen:

```bash
ssh olduvai 'bash -s' NAME < deploy/add-host.sh > host-NAME.txt
```

Making a link again for the same name replaces that host's old link.

A host streams with any Icecast client to `crowdpullers.groupbench.com:8443` with TLS:

- mount `/live`
- user `source`
- the password shown on the host page
- MP3 at 128 kbps or more

From a terminal:

```bash
ffmpeg -re -i INPUT -c:a libmp3lame -b:a 192k -content_type audio/mpeg -f mp3 -tls 1 \
  "icecast://source:PASSWORD@crowdpullers.groupbench.com:8443/live"
```
