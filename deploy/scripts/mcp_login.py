"""Interactive actor JWT retrieval without printing password or token."""
import argparse,getpass,os
from pathlib import Path
from urllib.parse import urlsplit
import requests

def main():
    p=argparse.ArgumentParser(description="Acquire existing M09 actor JWT for local MCP")
    p.add_argument("--username",required=True)
    p.add_argument("--url",default="http://127.0.0.1:8190")
    p.add_argument("--output",required=True);a=p.parse_args()
    base=urlsplit(a.url)
    if base.scheme!="http" or base.hostname not in ("127.0.0.1","localhost","::1") or not base.port or base.username or base.password or base.path not in ("","/") or base.query or base.fragment:raise ValueError("Local loopback API only")
    out=Path(a.output)
    if out.exists() or out.is_symlink():raise FileExistsError("Provide a fresh token file")
    with requests.Session() as c:
        c.trust_env=False
        r=c.post(a.url.rstrip("/")+"/auth/login",json={"username":a.username,"password":getpass.getpass("Existing research account password: ")},timeout=(3,15),allow_redirects=False)
        if r.status_code!=200:raise RuntimeError(f"Login HTTP {r.status_code}")
        token=r.json()["access_token"]
    out.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w") as f:f.write(token+"\n")
    print("Short-lived JWT saved to restricted token file; token not printed.")
if __name__=="__main__":main()
