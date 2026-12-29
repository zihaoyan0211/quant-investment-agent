"""Deterministic evidence-bound reasoning and evaluation; no free-form numerical LLM output."""
from quant_ai.features.domain import digest, canonical
from .tools import READ_TOOLS, COMPUTE_TOOL, check_id

LABELS = {
    "market_snapshot":"行情覆盖与可用时间",
    "factor_ic":"因子 IC / Rank IC（事后描述）",
    "registry_manifest":"样本外模型与训练边界",
    "backtest_summary":"独立 Fold 回测及基准",
    "portfolio_risk":"组合 VaR / CVaR 与压力测试",
    "research_experiment":"搜索、成本及稳健性证据",
}
FOCUS_TOOL={"market":"market_snapshot","factor":"factor_ic","model":"registry_manifest",
            "performance":"backtest_summary","risk":"portfolio_risk","robustness":"research_experiment"}

def claims_from(evidence, focus):
    """All values are copied/derived via fixed code; descriptions cannot invent numbers."""
    e={r["tool"]:r for r in evidence}
    ordered=list(READ_TOOLS)
    if focus in FOCUS_TOOL:
        first=FOCUS_TOOL[focus]; ordered.remove(first); ordered.insert(0,first)
    claims=[]
    def add(tool,label,path,value):
        claims.append({"label":label,"evidence_id":e[tool]["evidence_id"],"path":path,"value":value})
    for tool in ordered:
        p=e[tool]["payload"]
        if tool=="market_snapshot":
            add(tool,LABELS[tool],"/",p)
        elif tool=="factor_ic":
            add(tool,LABELS[tool],"/summary",p["summary"])
            add(tool,"因子标签截止时间","/label_cutoff",p["label_cutoff"])
        elif tool in ("registry_manifest","backtest_summary","portfolio_risk"):
            add(tool,LABELS[tool],"/models" if tool=="registry_manifest" else "/folds",
                p["models"] if tool=="registry_manifest" else p["folds"])
            if tool=="portfolio_risk":
                add(tool,"静态压力场景","/stress",p["stress"])
        else:
            for field,label in (("oos","样本外 Fold 复合统计"),("benchmark","同期基准"),
                                ("cost_sensitivity","成本重新回测"),("bootstrap","Bootstrap 条件百分位"),
                                ("regimes","已观察市场状态"),("selection_stability","参数选择稳定性"),
                                ("reserved_holdout","未评价保留期"),("tracker","实验追踪状态")):
                add(tool,label,"/"+field,p[field])
    return claims

def conclusions(evidence):
    e={r["tool"]:r for r in evidence}
    r=e["research_experiment"]["payload"]; risk=e["portfolio_risk"]["payload"]
    market=e["market_snapshot"]["payload"]; factor=e["factor_ic"]["payload"]
    out=[]
    def note(tool,text):
        out.append({"text":text,"evidence_id":e[tool]["evidence_id"]})
    note("backtest_summary","各外层 Fold 的资金账户独立重置；不能将复合统计解释为连续实盘 NAV。")
    if market["late_bars"] or market["missing_bars"]:
        note("market_snapshot","存在迟到或缺失行情；解释结果时必须考虑可用性覆盖不足。")
    if factor["summary"]["days"]==0:
        note("factor_ic","没有满足最小横截面样本与成熟标签要求的 IC 观测，证据不足。")
    else:
        note("factor_ic","IC 衡量历史横截面关联，并非因果效应；本次 IC 未反馈到参数搜索。")
    if any(f["effective_tail_count"]<5 for f in risk["folds"]):
        note("portfolio_risk","至少一个 Fold 的有效尾部观测少于 5，经验 VaR/CVaR 估计不稳定。")
    if any(f["solver_failures"] for f in risk["folds"]):
        note("portfolio_risk","存在组合优化求解失败后退至现金的决策，不应忽略。")
    higher=[x for x in r["cost_sensitivity"] if x["multiplier"]>1]
    if higher:
        note("research_experiment", "至少一个更高成本场景的复合收益低于基础场景。"
             if any(x["delta_vs_base"]<0 for x in higher)
             else "已测试的更高成本场景未降低复合收益；成交路径变化可能导致非单调结果。")
    if len(r["regimes"])<4:
        note("research_experiment","并未覆盖所有四种已定义市场状态；不能推断跨市场状态稳健性。")
    note("research_experiment","Bootstrap 为样本条件性统计而非未来收益区间；研究结果不构成真实交易依据。")
    if r["reserved_holdout"]["sessions"]:
        note("research_experiment","最终保留期未被本研究评价，不能声称通过独立 Holdout 验证。")
    if r["tracker"]["status"]!="matched":
        note("research_experiment","未提供实验追踪库；已校验内容身份，但未独立核对参数锁定事件顺序。")
    return out

def build_report(plan,evidence,synthetic):
    result={"engine":"m08-v1","research_only":True,"real_orders":False,"synthetic_input":synthetic,
            "plan":plan,"evidence":evidence,"claims":claims_from(evidence,plan["intent"]["focus"]),
            "reasoning":conclusions(evidence),
            "limitations":["Evidence comes from operator-selected local artifacts; hashes are not authenticity signatures.",
                           "Fixed role nodes and bounded tools; no autonomous live market access or investment advice.",
                           "No external LLM numerical claims; no final holdout evaluation."]}
    result["report_id"]=digest(result)
    return result

def evaluate_report(report):
    check_id(report,"report_id")
    plan=report["plan"]
    check_id(plan,"plan_id")
    if report["research_only"] is not True or report["real_orders"] is not False:
        raise ValueError("Unsafe report")
    evidence=report["evidence"]
    for e in evidence:
        check_id(e,"evidence_id")
        if e["scope_end"]!=plan["scope"]["end"]:
            raise ValueError("Evidence scope mismatch")
    names=[e["tool"] for e in evidence]
    if len(set(names))!=len(names) or set(names)!=set(plan["tools"]) or not set(READ_TOOLS)<=set(names):
        raise ValueError("Evidence coverage mismatch")
    expected=claims_from(evidence,plan["intent"]["focus"])
    if report["claims"]!=expected or report["reasoning"]!=conclusions(evidence):
        raise ValueError("Unsupported claim or reasoning")
    ids={e["evidence_id"]:e for e in evidence}
    for c in report["claims"]:
        value=ids[c["evidence_id"]]["payload"]
        if c["path"]!="/":
            for k in c["path"].strip("/").split("/"):
                value=value[k]
        if value!=c["value"]:
            raise ValueError("Claim does not resolve to evidence")
    return {"status":"passed","expected_tools":len(plan["tools"]),"completed_tools":len(evidence),
            "evidence_coverage":len(evidence)/len(plan["tools"]),"claim_count":len(expected),
            "supported_claims":len(expected),"citation_precision":1.0,
            "reasoning_rule_count":len(report["reasoning"]),
            "scope":"structural grounding checks, not expert validation or prediction quality"}

def render_markdown(report,evaluation):
    lines=["# Module 08 — 量化研究报告", "",
           "**仅用于量化研究与模拟交易；不连接真实交易接口。**",
           "", f"- Report ID: `{report['report_id']}`",
           f"- FeatureRun: `{report['plan']['scope']['feature_run_id']}`",
           f"- Scope end: {report['plan']['scope']['end']}",
           f"- Synthetic input: {report['synthetic_input']}",
           f"- Focus: {report['plan']['intent']['focus']}", "",
           "## 执行摘要",""]
    evidence={e["tool"]:e for e in report["evidence"]}
    r=evidence["research_experiment"]; p=r["payload"]
    lines += [f"- 独立 Fold 复合净收益：{p['oos']['fold_reset_compounded_return']:.2%}；同期 Buy & Hold："
              f"{p['benchmark']['fold_reset_compounded_return']:.2%}。 [证据 `{r['evidence_id']}`]",
              f"- 外层收益观测：{p['oos']['observations']}；独立 Fold 数：{p['oos']['fold_count']}。 [证据 `{r['evidence_id']}`]",
              "", "| Fold | 净收益 | 最大回撤 | 历史 VaR | 历史 CVaR |",
              "|---|---:|---:|---:|---:|"]
    b=evidence["backtest_summary"]; k=evidence["portfolio_risk"]
    for x,y in zip(b["payload"]["folds"],k["payload"]["folds"]):
        m=x["metrics"]
        lines.append(f"| {x['fold']} | {m['cumulative_return']:.2%} | {m['max_drawdown']:.2%} | {y['historical_var']:.2%} | {y['historical_cvar']:.2%} |")
    lines += ["",f"回测证据 `{b['evidence_id']}`；风险证据 `{k['evidence_id']}`。日损失 VaR/CVaR，置信度及观测数见详细证据。",
              "", "## 有证据的研究结果",""]
    for c in report["claims"]:
        lines += [f"### {c['label']}",f"证据 `{c['evidence_id']}` · `{c['path']}`",
                  "", "```json", __import__("json").dumps(c["value"],ensure_ascii=False,indent=2,allow_nan=False),"```",""]
    lines+=["## 研究推理与限制",""]
    for r in report["reasoning"]:
        lines.append(f"- {r['text']} [证据 `{r['evidence_id']}`]")
    lines+=["","## 自动验收","","```json",canonical(evaluation),"```","","## 证据索引",""]
    for e in report["evidence"]:
        lines.append(f"- `{e['evidence_id']}` — {e['source']} ({e['scope_end']})")
    lines += ["","完整 evidence payload 见同目录 report.json；结构验证不等同于人工金融研究审核。"]
    return "\n".join(lines)+"\n"
