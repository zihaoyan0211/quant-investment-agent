#!/bin/sh
set -eu
: "${1:?Provide a new backup path}"
test ! -e "$1"
umask 077
tmp=$(mktemp "$1.tmp.XXXXXX")
trap 'rm -f "$tmp"' EXIT
docker compose -f compose.production.yaml exec -T postgres sh -c 'export PGPASSWORD="$(cat /run/secrets/pg_admin)"; exec pg_dump -h localhost -U quant_admin -d quant -Fc' > "$tmp"
test -s "$tmp"
mv -n "$tmp" "$1"
