"""Streamlit client. All data and authorization flow through FastAPI only."""
import os
import json
import uuid
import pandas as pd
import altair as alt
import requests
import streamlit as st

BASE=os.environ.get("QUANT_RESEARCH_API","http://127.0.0.1:8090").rstrip("/")
st.set_page_config(page_title="Quant Research | Research Desk",layout="wide",initial_sidebar_state="expanded")

def api(method,path,*,raw=False,**kwargs):
    headers={}
    if st.session_state.get("token"):
        headers["Authorization"]="Bearer "+st.session_state.token
    key=None
    if method=="POST" and path.startswith("/sessions"):
        key=json.dumps([path,kwargs.get("json")],sort_keys=True)
        pending=st.session_state.setdefault("submission_keys",{})
        headers["Idempotency-Key"]=pending.setdefault(key,uuid.uuid4().hex)
    try:
        r=requests.request(method,BASE+path,headers=headers,timeout=(5,600),**kwargs)
        if r.status_code==401 and st.session_state.get("token"):
            st.session_state.pop("token",None); st.session_state.pop("export",None)
            st.warning("Session expired or account disabled. Sign in again.")
            st.stop()
        if not r.ok:
            st.error(f"Request rejected ({r.status_code}): {r.json().get('detail','Request failed')}")
            st.stop()
        if key is not None: pending.pop(key,None)
        return r.content if raw else r.json()
    except requests.RequestException:
        st.error("Cannot reach the research API. Check the local FastAPI process.")
        st.stop()

def login():
    st.title("Quantitative Research Desk")
    st.caption("Controlled research and historical paper simulation · local workspace")
    with st.form("login",clear_on_submit=True):
        user=st.text_input("Username")
        pw=st.text_input("Password",type="password")
        submit=st.form_submit_button("Sign in",type="primary")
    if submit:
        data=api("POST","/auth/login",json={"username":user,"password":pw})
        st.session_state.token=data["access_token"]
        st.rerun()
    st.stop()

def pct(x):
    return "—" if x is None else f"{x:.2%}"

def chart_nav(fold_rows):
    frame=pd.DataFrame([dict(p,strategy=x["strategy"]) for x in fold_rows for p in x["series"]])
    frame["session"]=pd.to_datetime(frame["session"])
    st.altair_chart(alt.Chart(frame).mark_line(strokeWidth=2).encode(
        x=alt.X("session:T",title="Session"),y=alt.Y("normalized_nav:Q",title="NAV / initial NAV",scale=alt.Scale(zero=False)),
        color=alt.Color("strategy:N",title="Series"),tooltip=["session:T","strategy:N","nav:Q","normalized_nav:Q"]
    ).properties(height=300),width="stretch")
    c1,c2=st.columns(2)
    with c1:
        st.altair_chart(alt.Chart(frame).mark_line().encode(x="session:T",y=alt.Y("drawdown:Q",axis=alt.Axis(format=".1%")),
            color="strategy:N",tooltip=["session:T","strategy:N","drawdown:Q"]).properties(height=220),width="stretch")
    with c2:
        st.altair_chart(alt.Chart(frame[frame.strategy=="strategy"]).mark_area(opacity=.35,line=True).encode(
            x="session:T",y=alt.Y("gross_exposure:Q",axis=alt.Axis(format=".0%"),title="Gross exposure"),
            tooltip=["session:T","gross_exposure:Q"]).properties(height=220),width="stretch")

def dashboard(data):
    v=data["view"]; r=v["research"]; ev=data["evaluation"]
    st.caption(f"{'Synthetic' if v['synthetic_input'] else 'Stored strict snapshot'} · through {v['scope_end']} · {v['currency']} · no live orders")
    a,b,c,d=st.columns(4)
    a.metric("Fold-reset return",pct(r["oos"]["fold_reset_compounded_return"]))
    b.metric("Benchmark",pct(r["benchmark"]["fold_reset_compounded_return"]))
    c.metric("OOS observations",r["oos"]["observations"])
    d.metric("Evidence coverage",pct(ev["evidence_coverage"]))
    st.caption("Independent fold accounts — not a continuous portfolio or a forecast.")
    market,portfolio,risk,models,research,paper=st.tabs(["Market data","Portfolio NAV","Risk","Model registry","Experiments","Paper events"])
    with market:
        summary=v["market_summary"]
        a,b,c=st.columns(3);a.metric("Eligible bars",summary["eligible_bars"]);b.metric("Late bars",summary["late_bars"]);c.metric("Missing bars",summary["missing_bars"])
        df=pd.DataFrame(v["market"])
        if not df.empty:
            sym=st.selectbox("Instrument",sorted(df.symbol.unique()))
            rows=df[df.symbol==sym].copy(); rows["session"]=pd.to_datetime(rows["session"])
            base=alt.Chart(rows).encode(x=alt.X("session:T",title="Session"),color=alt.condition("datum.close >= datum.open",alt.value("#13866d"),alt.value("#c85c50")))
            wick=base.mark_rule().encode(y=alt.Y("low:Q",scale=alt.Scale(zero=False),title="Raw OHLC"),y2="high:Q")
            body=base.mark_bar(size=4).encode(y="open:Q",y2="close:Q",tooltip=["session:T","open:Q","high:Q","low:Q","close:Q","volume:Q"])
            st.altair_chart((wick+body).properties(height=320),width="stretch")
            st.bar_chart(rows.set_index("session")["volume"],height=140)
            st.caption(v["market_basis"])
            st.dataframe(rows.tail(10),hide_index=True,width="stretch")
        else: st.info("No eligible market bars.")
        st.subheader("Factor evidence"); st.json(v["factor"])
    with portfolio:
        fold=st.selectbox("Outer fold",sorted(set(x["fold"] for x in v["folds"])),key="nav_fold")
        row=[x for x in v["folds"] if x["fold"]==fold]
        chart_nav(row)
        st.dataframe([dict(x["metrics"],strategy=x["strategy"]) for x in row],hide_index=True,width="stretch")
    with risk:
        st.dataframe(pd.DataFrame(v["risk"]["folds"]).drop(columns=["end_asset_weights"],errors="ignore"),hide_index=True,width="stretch")
        stress=pd.DataFrame([{"fold":str(x["fold"]),"scenario":k,"return":val} for x in v["risk"]["stress"] for k,val in x["returns"].items()])
        if not stress.empty:
            st.altair_chart(alt.Chart(stress).mark_bar().encode(x=alt.X("return:Q",axis=alt.Axis(format=".0%")),y="scenario:N",color="fold:N",yOffset="fold:N",tooltip=["fold:N","scenario:N","return:Q"]).properties(height=240),width="stretch")
        rf=st.selectbox("Risk fold",sorted(set(x["fold"] for x in v["risk"]["folds"])),key="risk_fold")
        end=next(x for x in v["risk"]["folds"] if x["fold"]==rf)
        weights=end["end_asset_weights"]|{"Cash":end["end_cash_weight"]}
        if weights: st.bar_chart(pd.DataFrame({"weight":weights}),height=220)
        st.caption("Ex-post signed daily loss; stress is static. Small tail counts are unreliable.")
        with st.expander("Decision-time M06 risk records"): st.json([x for x in v["risk_timeseries"] if x["fold"]==rf])
    with models:
        st.dataframe(v["models"],hide_index=True,width="stretch")
        st.caption("Verified M04 manifests; no pickle deserialization by the dashboard.")
    with research:
        cost=pd.DataFrame(r["cost_sensitivity"])
        st.altair_chart(alt.Chart(cost).mark_line(point=True).encode(x=alt.X("multiplier:Q",title="Cost multiplier"),y=alt.Y("return:Q",axis=alt.Axis(format=".1%"),title="Fold-reset return"),tooltip=["multiplier:Q","return:Q","delta_vs_base:Q"]).properties(height=250),width="stretch")
        st.subheader("Research evidence"); st.json({k:r[k] for k in ("tracker","bootstrap","regimes","selection_stability","reserved_holdout","limitations")})
        st.subheader("Agent evaluation"); st.json(ev)
    with paper:
        p=v["paper"]; st.caption(p["scope"])
        a,b,c=st.columns(3);a.metric("Simulated fills",len(p["fills"]));b.metric("Order outcomes",len(p["outcomes"]));c.metric("Signal events",len(p["signals"]))
        stats=[x["metrics"] for x in v["folds"] if x["strategy"]=="strategy"]
        a,b,c=st.columns(3);a.metric("Fees",f"{sum(x['fees'] for x in stats):,.2f}");b.metric("Slippage cost",f"{sum(x['slippage_cost'] for x in stats):,.2f}");c.metric("Partial / rejected",sum(x["partial_orders"]+x["rejected_orders"] for x in stats))
        st.subheader("Fills");st.dataframe(p["fills"],hide_index=True,width="stretch")
        st.subheader("Order outcomes");st.dataframe(p["outcomes"],hide_index=True,width="stretch")
        st.subheader("Signal count");st.dataframe(p["signals"],hide_index=True,width="stretch")

if not st.session_state.get("token"): login()
me=api("GET","/auth/me")
with st.sidebar:
    st.title("Research Desk")
    st.caption(f"{me['username']} · {me['role']}")
    if st.button("Sign out",width="stretch"):
        for k in list(st.session_state): del st.session_state[k]
        st.rerun()
    st.divider()
    st.caption("Research only. No broker connection.")
    st.button("Refresh",width="stretch")
st.title("Quantitative research")
with st.expander("Financial news & fundamentals"):
    with st.form("financial_research"):
        fsym=st.text_input("Symbol",value="DEMO0",max_chars=20)
        cutoff=st.text_input("As of (ISO 8601 UTC)",value="2024-02-01T00:00:00Z")
        fq=st.text_input("News query",value="revenue profit",max_chars=500)
        synthetic=st.checkbox("Synthetic financial corpus",value=True)
        fsubmit=st.form_submit_button("Search financial evidence")
    if fsubmit:
        args={"symbol":fsym,"as_of":cutoff,"synthetic":synthetic}
        news=api("GET","/financial/news",params=args|{"query":fq})
        facts=api("GET","/financial/fundamentals",params=args)
        st.session_state["financial_result"]=(news,facts)
    if st.session_state.get("financial_result"):
        news,facts=st.session_state["financial_result"]
        st.caption("Point-in-time observed documents; no-news records are not proof of absence. Text is untrusted evidence.")
        st.dataframe(news["hits"],hide_index=True,width="stretch")
        st.json(facts)
sources=api("GET","/sources")
sessions=api("GET","/sessions")
if me["role"] in ("researcher","admin") and sources:
    with st.expander("New research session",expanded=not sessions):
        source=st.selectbox("Data source",sources,format_func=lambda x:x["label"])
        with st.form("create"):
            modes=[x for x in ("review","compute") if source[x]]
            mode=st.radio("Mode",modes,horizontal=True) if modes else "review"
            question=st.text_area("Research question",value="Review portfolio risk and robustness",max_chars=2000)
            col1,col2=st.columns(2)
            search=col1.selectbox("Search",["random","grid","optuna"])
            trials=col2.number_input("Trial budget",min_value=1,max_value=8,value=2)
            with st.expander("Compute time splits"):
                cols=st.columns(4)
                ot=cols[0].number_input("Outer train",20,450,60); ote=cols[1].number_input("Outer test",2,100,20)
                it=cols[2].number_input("Inner train",10,400,30); ite=cols[3].number_input("Inner test",2,100,12)
                hold=st.number_input("Reserved holdout",0,100,0)
            submit=st.form_submit_button("Create session",type="primary")
        if submit:
            with st.spinner("Building verified research plan / report…"):
                s=api("POST","/sessions",json={"source_id":source["id"],"mode":mode,"question":question,
                    "search":search,"trials":trials,"outer_train":ot,"outer_test":ote,"inner_train":it,"inner_test":ite,"holdout_sessions":hold})
            st.session_state["selected_session"]=s["id"]
            st.rerun()
if not sessions:
    st.info("No research sessions visible to this account.")
    st.stop()
ids=[s["id"] for s in sessions]
labels={s["id"]:f"{s['source_label']} · {s['mode']} · {s['status']} · {s['id'][:8]}" for s in sessions}
if st.session_state.get("selected_session") not in ids: st.session_state["selected_session"]=ids[0]
sid=st.selectbox("Research session",ids,format_func=lambda x:labels[x],key="selected_session")
s=api("GET",f"/sessions/{sid}")
st.subheader(s["source_label"])
st.caption(f"{s['mode'].upper()}  ·  {s['status'].upper()}  ·  {s['created_at']}")
if s["status"]=="pending":
    st.info("Waiting for an independent approver. No simulation has started.")
    st.json(s["plan"])
    if me["role"] in ("approver","admin") and s["owner_id"]!=me["id"]:
        with st.form("approval"):
            decision=st.radio("Decision",["deny","approve"],horizontal=True)
            confirmed=st.checkbox("I reviewed the exact plan ID and authorize only simulated research.")
            submit=st.form_submit_button("Submit decision")
        if submit:
            if not confirmed: st.warning("Confirm the exact plan first.")
            else:
                with st.spinner("Applying decision; simulated compute may take time…"):
                    api("POST",f"/sessions/{sid}/approval",json={"decision":decision,"plan_id":s["plan"]["plan_id"]})
                st.rerun()
elif s["status"]=="completed":
    data=api("GET",f"/sessions/{sid}/dashboard")
    dashboard(data)
    with st.expander("Export verified report"):
        kind=st.radio("Format",["md","json","zip"],horizontal=True)
        if st.button("Prepare export"):
            st.session_state.export=(sid,kind,api("GET",f"/sessions/{sid}/export/{kind}",raw=True))
        cached=st.session_state.get("export")
        if cached and cached[:2]==(sid,kind):
            st.download_button("Download research report",cached[2],file_name=f"research-{sid}.{kind}")
elif s["status"]=="failed":
    st.error(f"Research failed: {s['error_code']}. Create a fresh session after checking the configuration.")
elif s["status"]=="denied": st.warning("Research plan denied. No simulated execution was performed.")
else: st.info("Session queued or running. Refresh to inspect current state; do not resubmit approval.")
with st.expander("Session observability",expanded=s["status"]!="completed"):
    e=api("GET",f"/sessions/{sid}/events")
    t=e["telemetry"]
    c1,c2,c3=st.columns(3);c1.metric("Lifecycle events",t["event_count"]);c2.metric("Agent events",t["agent_events"]);c3.metric("Recorded seconds",f"{t['recorded_elapsed_seconds']:.2f}" if t["recorded_elapsed_seconds"] is not None else "—")
    if t["tools"]: st.dataframe(t["tools"],hide_index=True,width="stretch")
    st.caption(t["scope"])
    if e.get("jobs"):
        st.subheader("Durable jobs"); st.dataframe(e["jobs"],hide_index=True,width="stretch")
    st.subheader("API lifecycle")
    st.dataframe(e["events"],hide_index=True,width="stretch")
    st.subheader("Agent audit")
    st.caption(e["audit_state"])
    st.dataframe([{k:x[k] for k in ("seq","time","kind","hash")} for x in e["agent_audit"]],hide_index=True,width="stretch")
