// Empty in dev, where Vite forwards /api to the local server
const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");
export const MAX_PROMPT_LENGTH = 500;

// Pings the API so a sleeping server starts waking up while the visitor types
export function wake() {
  fetch(`${API_URL}/api/health`).catch(() => {});
}

// Hands the API a drawing the page made, to keep; a failure only loses the row, so nothing waits for it or shows it
export function keepDrawing(prompt, drawing) {
  fetch(`${API_URL}/api/drawings`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, drawing }),
    keepalive: true
  }).catch(() => {});
}
