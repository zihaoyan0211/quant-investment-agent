"""Offline state snapshots. Caller must quiesce API and workers first."""
import hashlib
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path
from contextlib import closing

def sha(p):
    with p.open("rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
        return h.hexdigest()
def inventory(root):
    files={}
    for p in root.rglob("*"):
        if p.is_symlink():raise ValueError("Symlink in state tree")
        if p.is_file():files[p.relative_to(root).as_posix()]=p
        elif not p.is_dir():raise ValueError("Nonregular state entry")
    return files
def sqlite_copy(src,dst):
    with closing(sqlite3.connect(src.as_uri()+"?mode=ro",uri=True)) as a,closing(sqlite3.connect(dst)) as b:
        a.backup(b)
        if b.execute("PRAGMA quick_check").fetchone()[0]!="ok":raise ValueError("SQLite integrity failure")
def backup(root,destination):
    root=Path(root).resolve();dest=Path(destination).resolve()
    if not (root/"platform.sqlite").is_file() or dest.exists() or root==dest or root in dest.parents:raise ValueError("Use a new destination outside state root")
    files=inventory(root)
    with closing(sqlite3.connect((root/"platform.sqlite").as_uri()+"?mode=ro",uri=True)) as db:
        if db.execute("SELECT 1 FROM research_jobs WHERE status='running' LIMIT 1").fetchone():raise ValueError("Drain running jobs first")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"snapshot";stage.mkdir(mode=0o700)
        hashes={}
        for name,p in files.items():
            if name.endswith(("-wal","-shm","-journal")):continue
            if name=="MANIFEST.json":raise ValueError("Reserved manifest filename")
            out=stage/name;out.parent.mkdir(parents=True,exist_ok=True)
            if p.suffix in (".sqlite",".db"):sqlite_copy(p,out)
            else:shutil.copy2(p,out)
            hashes[name]=sha(out)
        (stage/"MANIFEST.json").write_text(json.dumps({"version":1,"files":hashes},sort_keys=True,indent=2))
        if dest.exists():raise FileExistsError(dest)
        stage.rename(dest)
    return len(hashes)
def restore(snapshot,destination):
    src=Path(snapshot).resolve();dest=Path(destination).resolve()
    if dest.exists() or src in dest.parents:raise ValueError("Restore only to a new directory")
    files=inventory(src);manifest=json.loads(files.pop("MANIFEST.json").read_text())
    if manifest["version"]!=1 or set(files)!=set(manifest["files"]):raise ValueError("Manifest inventory mismatch")
    if any(sha(p)!=manifest["files"][name] for name,p in files.items()):raise ValueError("Backup hash mismatch")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"restore";stage.mkdir(mode=0o700)
        for name,p in files.items():
            out=stage/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,out)
            if sha(out)!=manifest["files"][name]:raise ValueError("Restored hash mismatch")
        # Old heartbeat rows must never signal readiness on a new host.
        with sqlite3.connect(stage/"platform.sqlite") as db:db.execute("DELETE FROM worker_heartbeats")
        if dest.exists():raise FileExistsError(dest)
        stage.rename(dest)
    return len(files)
