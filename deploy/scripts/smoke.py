"""Live HTTP deployment smoke test. Optional synthetic E2E uses provisioned test actors."""
import argparse
import os
import time
import uuid
import requests
p=argparse.ArgumentParser()
p.add_argument("--url",default="http://127.0.0.1:8190")
p.add_argument("--e2e",action="store_true")
a=p.parse_args()
def call(method,path,code=200,**kwargs):
    r=requests.request(method,a.url+path,timeout=15,**kwargs)
    if r.status_code!=code:raise RuntimeError(f"{method} {path}: HTTP {r.status_code}")
    return r
def wait(fn):
    for _ in range(120):
        try:
            if fn():return
        except (requests.RequestException,RuntimeError):pass
        time.sleep(2)
    raise TimeoutError("Deployment did not reach expected state")
wait(lambda:call("GET","/ready").json()["status"]=="ready")
assert call("GET","/health").json()["real_orders"] is False
assert "quant_http_request_duration_seconds_bucket" in call("GET","/metrics").text
call("GET","/sessions",401)
if a.e2e:
    def login(name,pw):
        t=call("POST","/auth/login",json={"username":name,"password":pw}).json()
        return {"Authorization":"Bearer "+t["access_token"]}
    h=login(os.environ["M10_SMOKE_RESEARCHER"],os.environ["M10_SMOKE_RESEARCHER_PASSWORD"])
    b=login(os.environ["M10_SMOKE_APPROVER"],os.environ["M10_SMOKE_APPROVER_PASSWORD"])
    headers=h|{"Idempotency-Key":uuid.uuid4().hex}
    body={"source_id":"demo","mode":"compute","question":"Synthetic risk smoke test","trials":1}
    s=call("POST","/sessions",202,headers=headers,json=body).json()
    assert call("POST","/sessions",202,headers=headers,json=body).json()["id"]==s["id"]
    path="/sessions/"+s["id"]
    def status(expected):
        row=call("GET",path,headers=h).json()
        if row["status"]=="failed":raise AssertionError(row["error_code"])
        return row["status"]==expected
    wait(lambda:status("pending"))
    plan=call("GET",path,headers=h).json()["plan"]["plan_id"]
    call("POST",path+"/approval",403,headers=h|{"Idempotency-Key":uuid.uuid4().hex},json={"plan_id":plan,"decision":"approve"})
    call("POST",path+"/approval",202,headers=b|{"Idempotency-Key":uuid.uuid4().hex},json={"plan_id":plan,"decision":"approve"})
    wait(lambda:status("completed"))
    assert call("GET",path+"/dashboard",headers=h).json()["view"]["real_orders"] is False
    call("GET",path+"/export/zip",headers=h)
print("Module 10 smoke checks passed.")
