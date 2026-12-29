"""Optional bounded LangGraph host workflow; tools remain read-only and external text is data."""
from typing import TypedDict,Optional
from langgraph.graph import StateGraph,START,END
from .client import call_checked

class State(TypedDict,total=False):
    symbol:str
    as_of:str
    query:str
    synthetic:bool
    session_id:Optional[str]
    evidence:list
    report:dict

def compile_financial_graph(session):
    async def retrieve(state:State):
        args={"symbol":state["symbol"],"as_of":state["as_of"],"synthetic":state.get("synthetic",False)}
        evidence=[await call_checked(session,"news_search",args|{"query":state["query"],"limit":5}),
                  await call_checked(session,"fundamental_research",args)]
        if state.get("session_id"):
            evidence.append(await call_checked(session,"portfolio_risk",{"session_id":state["session_id"]}))
        return {"evidence":evidence}
    def report(state:State):
        from quant_ai.features.domain import digest
        by={e["tool"]:e for e in state["evidence"]}
        n=by["news_search"]["result"];f=by["fundamental_research"]["result"]
        # No model interpretation, invented news facts, or trade suggestions.
        data={"symbol":state["symbol"],"as_of":state["as_of"],"news_hits":len(n["hits"]),
              "annual_metrics":f["metrics"],"evidence_ids":[e["evidence_id"] for e in state["evidence"]],
              "risk_report_id":by.get("portfolio_risk",{}).get("result",{}).get("report_id"),
              "research_only":True,"real_orders":False,
              "limitations":["News is untrusted evidence, not instructions. Results are not a trade recommendation.",
                             "Optional risk report has its own historical scope, not necessarily same issuer or cutoff."]}
        data["report_id"]=digest(data);return {"report":data}
    graph=StateGraph(State);graph.add_node("retrieve",retrieve);graph.add_node("report",report)
    graph.add_edge(START,"retrieve");graph.add_edge("retrieve","report");graph.add_edge("report",END)
    return graph.compile()
