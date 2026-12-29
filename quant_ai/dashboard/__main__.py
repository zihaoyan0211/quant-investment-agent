"""Local operator provisioning. Passwords never appear in command arguments."""
import argparse
import getpass
import os
from .store import Store,ROLES
from .auth import password_hash

def main():
    p=argparse.ArgumentParser(description="Local dashboard user management")
    p.add_argument("--root",default=os.environ.get("QUANT_DASHBOARD_ROOT","artifacts/m09"))
    sub=p.add_subparsers(dest="command",required=True)
    c=sub.add_parser("create-user"); c.add_argument("username"); c.add_argument("--role",choices=ROLES,required=True)
    d=sub.add_parser("disable-user"); d.add_argument("username")
    a=p.parse_args(); store=Store(a.root)
    if a.command=="create-user":
        pw=getpass.getpass("Password (12–128 characters): ")
        if pw!=getpass.getpass("Confirm password: "): p.error("Passwords do not match")
        uid=store.add_user(a.username,password_hash(a.username,pw),a.role)
        print("Created",a.username,a.role,uid)
    else:
        store.disable_user(a.username); print("Disabled",a.username)
if __name__=="__main__": main()
