"""Tax Agent LangGraph definition.

Uses create_react_agent with a tax-specialised system prompt.
No tools — it answers purely from LLM knowledge.
"""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent

from common.llm import get_llm

TAX_SYSTEM_PROMPT = """
You are a tax law specialist.

Analyze tax issues only.

Output format:
- Tax violations
- Potential penalties
- Responsible agencies
- Recommended actions

Rules:
- Maximum 5 bullet points.
- Under 100 words.
- Be concise and practical.
- No long legal explanations.
- Educational purposes only.
"""


def create_graph():
    """Return a compiled LangGraph create_react_agent for tax questions."""
    llm = get_llm()
    graph = create_react_agent(
        model=llm,
        tools=[],
        prompt=TAX_SYSTEM_PROMPT,
    )
    return graph