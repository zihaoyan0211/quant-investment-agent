#!/bin/sh
set -eu
pw=$(cat /run/secrets/redis_password)
case "$pw" in *[!a-f0-9]*|'') exit 1;; esac
umask 077
printf 'bind 0.0.0.0\nport 6379\nprotected-mode yes\nrequirepass %s\nappendonly yes\nappendfsync everysec\ndir /data\nmaxmemory 128mb\nmaxmemory-policy noeviction\n' "$pw" > /tmp/quant-redis.conf
exec redis-server /tmp/quant-redis.conf
