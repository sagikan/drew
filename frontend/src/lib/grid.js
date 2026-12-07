// Dots per side; the API sends the size with every drawing, so this only matters before the first one
export const GRID_SIZE = 32;
// Room kept clear around the drawing, and under it for the prompt box (px)
const PADDING = 32;
const PROMPT_SPACE = 112;
const MIN_SPACING = 8;
const MAX_SPACING = 28;

// Keeps a value between two bounds
export function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

// Fits a size × size grid of dots into the space above the prompt box, centered
export function layoutGrid(width, height, size = GRID_SIZE) {
  const roomHeight = height - PROMPT_SPACE - PADDING;
  const room = Math.min(width - PADDING * 2, roomHeight);
  const spacing = clamp(Math.floor(room / (size - 1)), MIN_SPACING, MAX_SPACING);
  const span = spacing * (size - 1);

  return {
    size,
    spacing,
    span,
    originX: Math.round((width - span) / 2),
    originY: Math.round(PADDING + Math.max(0, (roomHeight - span) / 2))
  };
}

// Finds the first on-screen position of the dot rows (or columns) that line up with `origin`
export function firstDot(origin, spacing) {
  return ((origin % spacing) + spacing) % spacing;
}

// Turns a grid point into screen coordinates
export function toScreen([x, y], { originX, originY, spacing }) {
  return [originX + x * spacing, originY + y * spacing];
}

// Measures a stroke in grid units
export function strokeLength(stroke) {
  let length = 0;

  for (let i = 1; i < stroke.length; i++) {
    length += Math.hypot(stroke[i][0] - stroke[i - 1][0], stroke[i][1] - stroke[i - 1][1]);
  }

  return length;
}

// Measures all the strokes of a drawing in grid units
export function drawingLength(strokes) {
  return strokes.reduce((total, stroke) => total + strokeLength(stroke), 0);
}

// Cuts the strokes down to their first `length` grid units, in order, to draw them a bit at a time
export function partialDrawing(strokes, length) {
  const parts = [];
  let left = length;

  for (const stroke of strokes) {
    // A dot takes no time to draw, so it shows as soon as the pen gets to it
    if (left <= 0 && strokeLength(stroke) > 0) {
      break;
    }

    const part = [stroke[0]];

    for (let i = 1; i < stroke.length; i++) {
      const [x0, y0] = stroke[i - 1];
      const [x1, y1] = stroke[i];
      const segment = Math.hypot(x1 - x0, y1 - y0);

      if (segment <= left) {
        part.push(stroke[i]);
        left -= segment;
      } else {
        const t = left / segment;

        part.push([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]);
        left = 0;
        break;
      }
    }

    parts.push(part);
  }

  return parts;
}
