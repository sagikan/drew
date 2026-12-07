// Empty in dev, where Vite forwards /api to the local server
const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");
export const MAX_PROMPT_LENGTH = 500;

// Pings the API so a sleeping server starts waking up while the visitor types
export function wake() {
  fetch(`${API_URL}/api/health`).catch(() => {});
}

// Asks Drew to draw the prompt; resolves to { size, strokes, model } or throws an error worded for the page
export async function requestDrawing(prompt, signal) {
  let response;

  try {
    response = await fetch(`${API_URL}/api/draw`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
      signal
    });
  } catch (err) {
    if (err.name === "AbortError") {
      throw err;
    }

    throw new Error("Can't reach Drew right now.", { cause: err });
  }

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(data.error || "Something went wrong.");
  }

  return data;
}
