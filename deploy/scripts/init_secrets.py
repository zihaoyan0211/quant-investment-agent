"""Local-only secrets; no existing file is overwritten."""
import argparse
import os
import secrets
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("--directory",default=".secrets/m10");a=p.parse_args()
d=Path(a.directory);d.mkdir(parents=True,exist_ok=True,mode=0o700);d.chmod(0o700)
for name in ("pg_admin","pg_reader","redis_password","jwt","grafana"):
    f=d/name
    if f.exists():continue
    fd=os.open(f,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o644)
    with os.fdopen(fd,"w") as out:out.write(secrets.token_hex(32)+"\n")
print("Secret files prepared; existing files unchanged.")
