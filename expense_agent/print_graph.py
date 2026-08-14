"""Print the Mermaid diagram straight from the compiled graph objects --
a way to verify the hand-drawn diagram in README.md still matches the real
graph structure (or regenerate it, if the graph has changed since).

Usage:
    python -m expense_agent.print_graph
"""
from expense_agent.assessment_graph import build_assessment_graph
from expense_agent.graph import build_graph
from expense_agent.notify_graph import build_notify_graph

if __name__ == "__main__":
    print("=== assessment subgraph, standalone ===")
    print(build_assessment_graph().compile().get_graph().draw_mermaid())

    print("=== notify subgraph, standalone ===")
    print(build_notify_graph().compile().get_graph().draw_mermaid())

    print("=== parent graph, both subgraphs collapsed (default) ===")
    print(build_graph().compile().get_graph().draw_mermaid())

    print("=== parent graph, both subgraphs expanded ===")
    print(build_graph().compile().get_graph(xray=True).draw_mermaid())
