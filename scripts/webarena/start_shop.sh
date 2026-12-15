#!/usr/bin/env bash
# Start WebArena's shopping site (Magento 2) in Docker on port 7770 and wait until it serves.
# Uses the WebArena-Verified image (Docker Hub, about 5.4 GB to download, 19.5 GB unpacked),
# which has the original catalog and a reset endpoint on port 7771.
#   bash scripts/webarena/start_shop.sh           # DOCKER="sudo docker" if needed
set -euo pipefail
DOCKER="${DOCKER:-docker}"
IMAGE="${WEBARENA_SHOP_IMAGE:-am1n3e/webarena-verified-shopping}"
NAME="${WEBARENA_SHOP_CONTAINER:-webarena-shopping}"
URL="http://localhost:7770"

if ! $DOCKER image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "== Pulling $IMAGE"
  start=$(date +%s)
  $DOCKER pull -q "$IMAGE"
  echo "pull took $(( $(date +%s) - start )) s"
fi
if ! $DOCKER ps --format '{{.Names}}' | grep -qx "$NAME"; then
  $DOCKER rm -f "$NAME" >/dev/null 2>&1 || true
  echo "== Starting $NAME"
  $DOCKER run -d --name "$NAME" -p 7770:80 -p 7771:8877 "$IMAGE" >/dev/null
fi

echo "== Waiting for the site"
start=$(date +%s)
for i in $(seq 1 60); do
  if curl -sf -o /dev/null --max-time 20 "$URL/"; then break; fi
  # nginx can't start on hosts without IPv6: drop its IPv6 listen line once and retry.
  if [[ $i == 6 ]] && $DOCKER exec "$NAME" sh -c 'tail -3 /var/log/nginx/error.log' 2>/dev/null |
    grep -q "Address family not supported"; then
    echo "(no IPv6 on this host: removing nginx's [::] listen line)"
    $DOCKER exec "$NAME" sh -c 'grep -rln "listen \[::\]" /etc/nginx | xargs -r sed -i "/listen \[::\]/d"; supervisorctl start nginx' || true
  fi
  sleep 5
done
curl -sf -o /dev/null "$URL/" || { echo "error: $URL does not answer" >&2; exit 1; }
echo "site up after $(( $(date +%s) - start )) s"
curl -s -o /dev/null -w "home page: HTTP %{http_code} in %{time_total} s\n" "$URL/"
