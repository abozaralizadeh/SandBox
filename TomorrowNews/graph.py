import logging
import os
from typing import Annotated

from TomorrowNews.tools.getimage import get_image_by_text
from TomorrowNews.tools.getnews import get_todays_news_feed, create_news_feed_tool, RSS_URLS
from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict

from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_openai import AzureChatOpenAI

from llm_runtime import STATELESS_CHAT_KWARGS, temperature_kwargs

if "AZURE_OPENAI_API_KEY" not in os.environ:
    raise Exception("No AZURE_OPENAI_API_KEY found in environment!")

if "AZURE_OPENAI_ENDPOINT" not in os.environ:
    raise Exception("No AZURE_OPENAI_ENDPOINT found in environment!")

logger = logging.getLogger("TomorrowNews.graph")


class State(TypedDict):
    messages: Annotated[list, add_messages]

def model_for(lang: str) -> str:
    """`TOMORROWNEWS_MODEL_EN` (or `_FA`, `_IT`) picks another deployment for one edition.
    Unset or empty means the app-wide model."""
    return os.environ.get(f"TOMORROWNEWS_MODEL_{lang.upper()}", "").strip() or os.environ["AZURE_OPENAI_MODEL"]


def create_llm(model: str) -> AzureChatOpenAI:
    return AzureChatOpenAI(
        azure_deployment=model,
        api_version=os.environ["AZURE_OPENAI_API_VERSION"],
        output_version="responses/v1",
        use_responses_api=True,
        # 1.3 is deliberate: a speculative newspaper wants variety. Reasoning deployments
        # (and the production `model-router`, see llm_runtime.py) accept ONLY temperature 1 and
        # reject anything else with "Unsupported parameter: 'temperature' is not supported with
        # this model", so the value is dropped there rather than clamped: omitting it sends the
        # 1 they require.
        **temperature_kwargs(1.3, model),
        timeout=600,       # seconds per call. None let one lost reply hang a whole run
        max_retries=2,
        **STATELESS_CHAT_KWARGS,
    )


imagetool = get_image_by_text


def create_news_graph(news_tool, name="Tomorrow News", lang="en"):
    tools = [news_tool, imagetool]
    # web_search is an OpenAI server-side tool: bound to the model but never
    # routed through ToolNode (it produces content blocks, not tool_calls).
    llm_with_tools = create_llm(model_for(lang)).bind_tools(tools + [{"type": "web_search"}])

    graph_builder = StateGraph(State)

    def agent(state: State):
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    graph_builder.add_node("agent", agent)

    def _tool_failed(exc: Exception) -> str:
        """Report a tool failure back to the model instead of killing the run.

        LangGraph's default handler absorbs only `ToolInvocationError` and re-raises the
        rest, so a single rejected image used to fail this node, cancel the other tool calls
        running in parallel, and end the edition. A newspaper missing one photo is a far
        better outcome than no newspaper."""
        logger.warning("Tool call failed, continuing without it: %s: %s",
                       type(exc).__name__, str(exc)[:200])
        return (f"TOOL_FAILED ({type(exc).__name__}): {str(exc)[:300]} — this is not a URL "
                "or usable content. Continue the article without it.")

    tool_node = ToolNode(tools=tools, handle_tool_errors=_tool_failed)
    graph_builder.add_node("tools", tool_node)
    graph_builder.add_conditional_edges("agent", tools_condition)
    graph_builder.add_edge("tools", "agent")
    graph_builder.set_entry_point("agent")
    # Name the compiled graph so LangSmith traces show the project (e.g. "Tomorrow News")
    # instead of the default "LangGraph" root run name.
    return graph_builder.compile(name=name)


news_graphs = {
    lang: create_news_graph(create_news_feed_tool(rss_url), name=f"Tomorrow News ({lang})", lang=lang)
    for lang, rss_url in RSS_URLS.items()
}

news_graph = news_graphs["en"]
