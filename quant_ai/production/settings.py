"""Read runtime secrets from files or local environment; never print secrets."""
import os
from pathlib import Path
from urllib.parse import quote

def secret(name):
    file=os.environ.get(name+"_FILE")
    inline=os.environ.get(name)
    if file and inline:raise ValueError("Specify only one secret source: "+name)
    return Path(file).read_text().strip() if file else inline

def configure_env():
    # Existing M09/M02 interfaces consume these environment names.
    db=secret("M10_DB_PASSWORD")
    if db:
        user=os.environ.get("M10_DB_USER","quant_reader")
        host=os.environ.get("M10_DB_HOST","postgres")
        name=os.environ.get("M10_DB_NAME","quant")
        os.environ["DATABASE_URL"]=f"postgresql+psycopg://{quote(user,safe='')}:{quote(db,safe='')}@{host}:5432/{quote(name,safe='')}"
    pw=secret("M10_REDIS_PASSWORD")
    if pw:
        os.environ["QUANT_QUEUE_URL"]=f"redis://:{quote(pw,safe='')}@{os.environ.get('M10_REDIS_HOST','redis')}:6379/0"
    os.environ.setdefault("QUANT_QUEUE_URL","redis://127.0.0.1:56379/1")
