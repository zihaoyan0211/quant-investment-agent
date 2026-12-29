"""LangGraph supervisor and specialist agents. Human approval is a real interrupt."""
from typing import TypedDict, List, Dict, Any
from pathlib import Path
import json
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from quant_ai.features.domain import digest
from .planner import offline_plan,validate_intent
from .tools import READ_TOOLS, COMPUTE_TOOL
from .report import build_report,evaluate_report,render_markdown

class ResearchState(TypedDict, total=False):
    question: str
    plan: Dict[str,Any]
    evidence: List[dict]
    approved: bool
    status: str
    report: dict
    evaluation: dict

def compile_graph(tools, planner=offline_plan, *, checkpointer=None):
    def supervisor(state):
        question=state["question"]
        if not isinstance(question,str) or not question.strip() or len(question)>2000:
            raise ValueError("Question must contain 1..2000 characters")
        intent=validate_intent(planner(question))
        plan={"session_id":tools.audit.session_id,"question_sha256":digest(question),"intent":intent,
              "scope":tools.scope(),"tools":([COMPUTE_TOOL] if tools.compute else [])+list(READ_TOOLS)}
        plan["plan_id"]=digest(plan)
        tools.audit.emit("plan_locked",plan)
        tools.bind(plan)
        return {"plan":plan,"evidence":[],"status":"planned"}

    def approval(state):
        # interrupt resumes from start of node; do not perform side effects before it.
        answer=interrupt({"kind":"approve_simulated_research","plan":state["plan"],
                          "instruction":"Approve exact plan_id, or deny. No real trading."})
        ok=(isinstance(answer,dict) and set(answer)=={"decision","plan_id"} and
            answer["decision"]=="approve" and tools.approve(answer["plan_id"]))
        if not ok:
            tools.audit.emit("approval_rejected",{"plan_id":state["plan"]["plan_id"]})
        return {"approved":ok,"status":"approved" if ok else "denied"}

    def denied(state):
        tools.audit.emit("session_denied",{"plan_id":state["plan"]["plan_id"]})
        return {"status":"denied"}

    def specialist(names):
        def node(state):
            return {"evidence":state["evidence"]+[tools.call(n) for n in names]}
        return node

    def writer(state):
        return {"report":build_report(state["plan"],state["evidence"],
                                     tools.report["synthetic_input"])}
    def evaluator(state):
        report=state["report"]
        ev=evaluate_report(report)
        tools.audit.emit("evaluation_passed",ev)
        with (tools.directory/"report.json").open("x",encoding="utf-8") as f:
            json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
        with (tools.directory/"report.md").open("x",encoding="utf-8") as f:
            f.write(render_markdown(report,ev))
        with (tools.directory/"evaluation.json").open("x",encoding="utf-8") as f:
            json.dump(ev,f,indent=2,allow_nan=False)
        tools.audit.emit("session_completed",{"report_id":report["report_id"],"evaluation_digest":digest(ev)})
        return {"evaluation":ev,"status":"completed"}

    graph=StateGraph(ResearchState)
    graph.add_node("supervisor",supervisor)
    graph.add_node("human_approval",approval)
    graph.add_node("denied",denied)
    graph.add_node("simulation_agent",specialist([COMPUTE_TOOL]))
    graph.add_node("data_factor_agent",specialist(["market_snapshot","factor_ic"]))
    graph.add_node("model_agent",specialist(["registry_manifest","backtest_summary"]))
    graph.add_node("risk_agent",specialist(["portfolio_risk"]))
    graph.add_node("research_agent",specialist(["research_experiment"]))
    graph.add_node("report_writer",writer)
    graph.add_node("evaluator",evaluator)
    graph.add_edge(START,"supervisor")
    graph.add_conditional_edges("supervisor",lambda s:"human_approval" if tools.compute else "data_factor_agent",
                               {"human_approval":"human_approval","data_factor_agent":"data_factor_agent"})
    graph.add_conditional_edges("human_approval",lambda s:"simulation_agent" if s["approved"] else "denied",
                               {"simulation_agent":"simulation_agent","denied":"denied"})
    graph.add_edge("denied",END)
    graph.add_edge("simulation_agent","data_factor_agent")
    for a,b in zip(("data_factor_agent","model_agent","risk_agent","research_agent","report_writer"),
                   ("model_agent","risk_agent","research_agent","report_writer","evaluator")):
        graph.add_edge(a,b)
    graph.add_edge("evaluator",END)
    return graph.compile(checkpointer=InMemorySaver() if checkpointer is None else checkpointer)

class AgentSession:
    """The host, not the LLM, owns the graph config and supplies resume decisions."""
    def __init__(self,tools,planner=offline_plan):
        self.tools=tools
        self.graph=compile_graph(tools,planner)
        self.config={"configurable":{"thread_id":tools.audit.session_id},"recursion_limit":20}
        self.started=False
        self.pending=False
        self.finished=False

    def _invoke(self,value):
        try:
            from langsmith import tracing_context
            with tracing_context(enabled=False):
                result=self.graph.invoke(value,self.config)
            self.pending=bool(result.get("__interrupt__"))
            self.finished=not self.pending
            return result
        except BaseException as exc:
            self.finished=True; self.pending=False
            self.tools.audit.emit("session_failed",{"error_type":type(exc).__name__})
            raise

    def start(self,question):
        if self.started:
            raise ValueError("Session already started")
        self.started=True
        return self._invoke({"question":question})

    def resume(self,decision,plan_id):
        if not self.pending or self.finished:
            raise ValueError("No pending approval")
        return self._invoke(Command(resume={"decision":decision,"plan_id":plan_id}))
