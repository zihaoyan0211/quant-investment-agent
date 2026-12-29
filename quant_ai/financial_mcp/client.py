"""Reference MCP host: discover, allowlist, call through an actual stdio subprocess."""
import argparse,asyncio,json,os,sys
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from .gateway import TOOL_NAMES

async def call_checked(session,name,arguments):
    if name not in TOOL_NAMES:raise PermissionError("Host-side tool allowlist")
    result=await session.call_tool(name,arguments=arguments)
    if result.isError:raise RuntimeError("MCP tool rejected the request")
    data=result.structuredContent
    if data is None:
        matches=[x.text for x in result.content if x.type=="text"]
        if len(matches)!=1:raise ValueError("Unexpected MCP tool response")
        data=json.loads(matches[0])
    from quant_ai.agent.tools import check_id
    check_id(data,"evidence_id")
    if data["tool"]!=name or data["research_only"] is not True or data["real_orders"] is not False:raise ValueError("Unexpected tool result")
    return data

def params():
    # Do not propagate DB keys, API JWT signing secret or other provider credentials.
    keys=("QUANT_MCP_TOKEN","QUANT_MCP_TOKEN_FILE","QUANT_RESEARCH_API","QUANT_MCP_AUDIT_DIR","QUANT_MCP_ALLOWED_TOOLS","PYTHONPATH")
    return StdioServerParameters(command=sys.executable,args=["-m","quant_ai.financial_mcp.server"],
                                 env={k:os.environ[k] for k in keys if k in os.environ})

async def run(a):
    async with stdio_client(params()) as (read,write):
        async with ClientSession(read,write) as session:
            await session.initialize()
            discovered=await session.list_tools()
            names=[t.name for t in discovered.tools]
            if not set(names)<=set(TOOL_NAMES):raise PermissionError("Unexpected discovered tool")
            result={"tools":names,"research_only":True,"real_orders":False}
            if a.graph:
                if not a.symbol or not a.as_of:raise ValueError("Graph requires symbol and as-of")
                from .graph import compile_financial_graph
                state=await compile_financial_graph(session).ainvoke({"symbol":a.symbol,"as_of":a.as_of,"query":a.query,"synthetic":a.synthetic,"session_id":a.session_id})
                result["graph_report"]=state["report"]
            elif not a.list_only:
                result["sources"]=await call_checked(session,"list_sources",{})
                if a.symbol and a.as_of:
                    args={"symbol":a.symbol,"as_of":a.as_of,"synthetic":a.synthetic}
                    result["news"]=await call_checked(session,"news_search",args|{"query":a.query,"limit":5})
                    result["fundamentals"]=await call_checked(session,"fundamental_research",args)
                if a.session_id:
                    result["risk"]=await call_checked(session,"portfolio_risk",{"session_id":a.session_id})
            print(json.dumps(result,ensure_ascii=False,indent=2))
def main():
    p=argparse.ArgumentParser(description="Read-only financial MCP host")
    p.add_argument("--list-only",action="store_true");p.add_argument("--graph",action="store_true");p.add_argument("--symbol");p.add_argument("--as-of")
    p.add_argument("--query",default="revenue profit");p.add_argument("--synthetic",action="store_true");p.add_argument("--session-id")
    a=p.parse_args();asyncio.run(run(a))
if __name__=="__main__":main()
