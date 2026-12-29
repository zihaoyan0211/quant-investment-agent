#!/bin/sh
set -eu
: "${1:?Backup file}" "${2:?Fresh database name (quant_restore_...)}"
case "$2" in quant_restore_*) ;; *) exit 1;; esac
case "$2" in *[!a-z0-9_]*) exit 1;; esac
# createdb fails if target exists; no destructive --clean or drop.
docker compose -f compose.production.yaml exec -T postgres sh -c 'export PGPASSWORD="$(cat /run/secrets/pg_admin)"; createdb -h localhost -U quant_admin "$1"' sh "$2"
docker compose -f compose.production.yaml exec -T postgres sh -c 'export PGPASSWORD="$(cat /run/secrets/pg_admin)"; exec pg_restore -h localhost -U quant_admin --exit-on-error --single-transaction -d "$1"' sh "$2" < "$1"
