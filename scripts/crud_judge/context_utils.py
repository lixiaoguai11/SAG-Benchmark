"""Context preparation shared by the generation and retrieval evaluators.

Both phases receive the same ``context`` field from a converted prediction and
have to agree on what counts as "the context" before scoring it, so the two
helpers live here rather than being copied into each evaluator.
"""

from typing import Any


def is_graph_based_context(context: str) -> bool:
    """Return whether context uses the structured graph-section format."""
    return isinstance(context, str) and context.strip().startswith("-----")


def preprocess_context(context: Any, context_top_k: int = 5) -> str:
    """Preserve graph context and limit plain passage context to top-k chunks.

    Graph context is emitted as sections separated by ``-----`` markers and is
    passed through untouched: its sections are not interchangeable passages, so
    truncating to top-k would cut a section in half. A plain passage context is
    joined into one string and cut to the first ``context_top_k`` chunks.
    ``context_top_k <= 0`` disables the cut.
    """
    if context is None:
        return ""
    if isinstance(context, list):
        context = "\n\n".join(str(item) for item in context if item)
    if not isinstance(context, str) or not context.strip():
        return ""
    if is_graph_based_context(context) or context_top_k <= 0:
        return context
    chunks = [chunk.strip() for chunk in context.split("\n\n") if chunk.strip()]
    return "\n\n".join(chunks[:context_top_k])
