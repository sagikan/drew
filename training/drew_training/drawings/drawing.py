GRID_SIZE = 32
MAX_STROKES = 64
MAX_POINTS = 256


type GridPoint = tuple[int, int]
type GridStroke = list[GridPoint]
type GridDrawing = list[GridStroke]
