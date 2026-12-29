#!/bin/sh
set -eu
reader=$(cat /run/secrets/pg_reader)
case "$reader" in *[!a-f0-9]*|'') exit 1;; esac
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" --set=reader="$reader" <<'SQL'
CREATE ROLE quant_reader LOGIN PASSWORD :'reader';
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT CONNECT ON DATABASE quant TO quant_reader;
GRANT USAGE ON SCHEMA public TO quant_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO quant_reader;
ALTER DEFAULT PRIVILEGES FOR ROLE quant_admin IN SCHEMA public GRANT SELECT ON TABLES TO quant_reader;
SQL
