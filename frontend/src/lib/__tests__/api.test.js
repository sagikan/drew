import { describe, expect, it, vi } from "vitest";
import { keepDrawing, wake } from "../api";

const DRAWING = { size: 32, strokes: [[[0, 0], [1, 1]]], model: "drew@test" };

describe("keepDrawing", () => {
  it("posts the prompt with its drawing", () => {
    const fetch = vi.fn().mockResolvedValue(new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fetch);
    keepDrawing("a cat", DRAWING);

    expect(fetch).toHaveBeenCalledWith("/api/drawings", expect.objectContaining({ method: "POST", body: JSON.stringify({ prompt: "a cat", drawing: DRAWING }), keepalive: true }));
  });

  it("ignores a failure", async () => {
    const fetch = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    vi.stubGlobal("fetch", fetch);
    keepDrawing("a cat", DRAWING);
    // An unhandled rejection would fail the run once the failed call settles
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(fetch).toHaveBeenCalledTimes(1);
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
