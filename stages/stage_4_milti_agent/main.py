import asyncio
import os
import sys
from typing import Annotated, TypedDict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from common.llm import get_llm


def _last_wins(left: str | None, right: str | None) -> str:
    """Reducer: giá trị mới ghi đè giá trị cũ."""
    return right if right is not None else (left or "")


class State(TypedDict):
    question: str
    law_analysis: Annotated[str, _last_wins]
    tax_analysis: Annotated[str, _last_wins]
    compliance_analysis: Annotated[str, _last_wins]
    privacy_analysis: Annotated[str, _last_wins]
    final_response: str


def law_agent(state: State) -> dict:
    """Agent phân tích pháp lý tổng quát."""
    llm = get_llm()

    prompt = f"""
Bạn là chuyên gia pháp lý.

Câu hỏi:
{state['question']}

Hãy phân tích:
- Hợp đồng
- Trách nhiệm dân sự
- Quyền và nghĩa vụ pháp lý
- Rủi ro kiện tụng
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {"law_analysis": response.content}


def tax_agent(state: State) -> dict:
    """Agent chuyên về thuế."""

    llm = get_llm()

    prompt = f"""
Bạn là chuyên gia thuế.

Câu hỏi:
{state['question']}

Phân tích pháp lý:
{state.get('law_analysis', 'N/A')}

Tập trung:
- IRS
- Tax evasion
- Tax avoidance
- FBAR
- FATCA
- Tax penalties
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {"tax_analysis": response.content}


def compliance_agent(state: State) -> dict:
    """Agent chuyên về compliance."""

    llm = get_llm()

    prompt = f"""
Bạn là chuyên gia compliance.

Câu hỏi:
{state['question']}

Phân tích pháp lý:
{state.get('law_analysis', 'N/A')}

Tập trung:
- SEC
- SOX
- AML
- KYC
- FCPA
- Regulatory violations
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {"compliance_analysis": response.content}


def privacy_agent(state: State) -> dict:
    """Agent chuyên về GDPR và bảo vệ dữ liệu cá nhân."""

    llm = get_llm()

    prompt = f"""
Bạn là chuyên gia về privacy law và data protection.

Câu hỏi:
{state['question']}

Phân tích pháp lý:
{state.get('law_analysis', 'N/A')}

Hãy đánh giá:

- GDPR
- CCPA
- Data breach
- Personal data exposure
- Consent requirements
- Notification obligations
- Privacy penalties
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {"privacy_analysis": response.content}


def check_routing(state: State):
    """Router quyết định agent nào sẽ chạy."""

    question_lower = state["question"].lower()
    tasks = []

    if any(kw in question_lower for kw in ["tax", "irs", "thuế"]):
        tasks.append(Send("tax_agent", state))

    if any(
        kw in question_lower
        for kw in ["compliance", "sec", "regulation", "regulatory"]
    ):
        tasks.append(Send("compliance_agent", state))

    if any(
        kw in question_lower
        for kw in [
            "data",
            "privacy",
            "gdpr",
            "dữ liệu",
            "customer data",
            "personal data",
            "rò rỉ",
        ]
    ):
        tasks.append(Send("privacy_agent", state))

    # Nếu không có agent chuyên biệt nào
    if not tasks:
        return ["aggregate_results"]

    return tasks

def aggregate_results(state: State) -> dict:
    """Tổng hợp kết quả từ các agents."""

    llm = get_llm()

    sections = []

    if state.get("law_analysis"):
        sections.append(
            f"📋 PHÂN TÍCH PHÁP LÝ\n{state['law_analysis']}"
        )

    if state.get("tax_analysis"):
        sections.append(
            f"💰 PHÂN TÍCH THUẾ\n{state['tax_analysis']}"
        )

    if state.get("compliance_analysis"):
        sections.append(
            f"✅ PHÂN TÍCH TUÂN THỦ\n{state['compliance_analysis']}"
        )

    if state.get("privacy_analysis"):
        sections.append(
            f"🔒 PHÂN TÍCH PRIVACY\n{state['privacy_analysis']}"
        )

    combined = "\n\n".join(sections)

    prompt = f"""
Tổng hợp các phân tích sau thành một báo cáo pháp lý hoàn chỉnh.

{combined}

Câu hỏi gốc:
{state['question']}

Yêu cầu:
- Tóm tắt rõ ràng
- Chia thành từng mục
- Nêu rủi ro chính
- Đề xuất hành động khắc phục
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {"final_response": response.content}


def build_graph():
    graph = StateGraph(State)

    # Nodes
    graph.add_node("law_agent", law_agent)
    graph.add_node("tax_agent", tax_agent)
    graph.add_node("compliance_agent", compliance_agent)
    graph.add_node("privacy_agent", privacy_agent)
    graph.add_node("aggregate_results", aggregate_results)

    # Start
    graph.add_edge(START, "law_agent")

    # Router trực tiếp từ law_agent
    graph.add_conditional_edges(
        "law_agent",
        check_routing,
    )

    # Các agent chuyên biệt đều đi tới aggregate
    graph.add_edge("tax_agent", "aggregate_results")
    graph.add_edge("compliance_agent", "aggregate_results")
    graph.add_edge("privacy_agent", "aggregate_results")

    graph.add_edge("aggregate_results", END)

    return graph.compile()


async def main():
    load_dotenv()

    question = """
A company leaked customer data,
violated GDPR,
failed to report overseas revenue,
and breached SEC compliance requirements.
What are the legal consequences?
"""

    print("=" * 70)
    print("MULTI-AGENT SYSTEM WITH PRIVACY AGENT")
    print("=" * 70)
    print(f"\nQuestion:\n{question}\n")

    graph = build_graph()

    result = await graph.ainvoke(
        {
            "question": question,
            "law_analysis": "",
            "tax_analysis": "",
            "compliance_analysis": "",
            "privacy_analysis": "",
            "final_response": "",
        }
    )

    print("\n" + "=" * 70)
    print("FINAL RESULT")
    print("=" * 70)
    print(result["final_response"])


if __name__ == "__main__":
    compiled_graph = build_graph()

    try:
        png_data = compiled_graph.get_graph().draw_mermaid_png()

        with open("graph.png", "wb") as f:
            f.write(png_data)

        print("Graph saved to graph.png")

    except Exception as e:
        print("ERROR DRAWING GRAPH:")
        print(type(e).__name__)
        print(e)

    asyncio.run(main())