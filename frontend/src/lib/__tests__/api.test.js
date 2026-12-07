import { describe, expect, it, vi } from "vitest";
import { requestDrawing, wake } from "../api";

const DRAWING = { size: 32, strokes: [[[0, 0], [1, 1]]], model: "placeholder" };

// Answers fetch with a JSON body
function respond(status, body) {
  return vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status }));
}

describe("requestDrawing", () => {
  it("posts the prompt and returns the drawing", async () => {
    const fetch = respond(200, DRAWING);
    vi.stubGlobal("fetch", fetch);
    const drawing = await requestDrawing("a cat");

    expect(drawing).toEqual(DRAWING);
    expect(fetch).toHaveBeenCalledWith("/api/draw", expect.objectContaining({ method: "POST", body: '{"prompt":"a cat"}' }));
  });

  it.each([
    ["the server's message", () => respond(429, { error: "Drew needs a moment. Try again shortly." }), "Drew needs a moment. Try again shortly."],
    ["a plain message for a reply that isn't JSON", () => vi.fn().mockResolvedValue(new Response("Bad gateway", { status: 502 })), "Something went wrong."],
    ["a plain message when the server can't be reached", () => vi.fn().mockRejectedValue(new TypeError("Failed to fetch")), "Can't reach Drew right now."]
  ])("throws %s", async (_case, makeFetch, message) => {
    vi.stubGlobal("fetch", makeFetch());

    await expect(requestDrawing("a cat")).rejects.toThrow(message);
  });

  it("passes a cancel through untouched", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new DOMException("Aborted", "AbortError")));

    await expect(requestDrawing("a cat")).rejects.toMatchObject({ name: "AbortError" });
  });
});

describe("wake", () => {
  it("pings the health check and ignores a failure", () => {
    const fetch = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    vi.stubGlobal("fetch", fetch);
    wake();

    expect(fetch).toHaveBeenCalledWith("/api/health");
  });
});
