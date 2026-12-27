from ..drawings.check import check
from ..drawings.codec import MAX_TOKENS, Tokens, encode
from ..drawings.drawing import GridDrawing
from ..drawings.fit import RawStroke, Rejected, fit
from .layout import Box


def fit_in_box(raw: list[RawStroke], box: Box) -> GridDrawing:
    """Fits a QuickDraw doodle into a box of the grid, or raises Rejected with the rule it breaks"""
    fitted = fit(raw, size=box.size)

    return [[(x + box.x, y + box.y) for x, y in stroke] for stroke in fitted]


def compose(drawings: list[GridDrawing], max_tokens: int = MAX_TOKENS) -> Tokens:
    """Returns the tokens of the drawings' strokes joined in order, or raises Rejected with the rule the scene breaks"""
    joined = [stroke for drawing in drawings for stroke in drawing]
    if not joined:
        raise Rejected("A scene has at least one stroke.")
    problem = check(joined)
    if problem is not None:
        raise Rejected(problem)
    tokens = encode(joined)
    if len(tokens) > max_tokens:
        raise Rejected(f"A drawing has at most {max_tokens} tokens.")

    return tokens
