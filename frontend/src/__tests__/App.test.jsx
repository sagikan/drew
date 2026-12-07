import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import App from "../App";

const DRAWING = { size: 32, strokes: [[[0, 0], [1, 1]]], model: "placeholder" };

// Routes fetch calls: the health check always answers, the drawing call gets `draw`
function stubApi(draw) {
  const fetch = vi.fn((url, options) => (url.endsWith("/api/health") ? Promise.resolve(new Response('{"status":"ok"}')) : draw(url, options)));

  vi.stubGlobal("fetch", fetch);

  return fetch;
}

// Answers the drawing call after the request is cancelled, the way fetch does
function waitForCancel(url, { signal }) {
  return new Promise((resolve, reject) => {
    signal.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
  });
}

describe("App", () => {
  it("wakes the API, then shows the drawing for a prompt", async () => {
    const fetch = stubApi(() => Promise.resolve(new Response(JSON.stringify(DRAWING))));
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "a cat{Enter}");
    const drawing = await screen.findByRole("img", { name: "Drawing: a cat" });

    expect(drawing).toBeInTheDocument();
    expect(fetch).toHaveBeenCalledWith("/api/health");
    expect(screen.getByRole("button", { name: "Draw" })).toBeEnabled();
  });

  it("shows why a drawing failed", async () => {
    stubApi(() => Promise.resolve(new Response('{"error":"Drew couldn\'t draw that."}', { status: 500 })));
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "a cat{Enter}");
    const alert = await screen.findByRole("alert");

    expect(alert).toHaveTextContent("Drew couldn't draw that.");
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("hides the last error while Drew thinks about the next prompt", async () => {
    const draw = vi.fn()
      .mockResolvedValueOnce(new Response('{"error":"Drew couldn\'t draw that."}', { status: 500 }))
      .mockImplementationOnce(waitForCancel);
    stubApi(draw);
    const user = userEvent.setup();
    render(<App />);
    const input = screen.getByRole("textbox", { name: "Prompt" });
    await user.type(input, "a cat{Enter}");
    await screen.findByRole("alert");
    await user.type(input, "{Enter}");
    await screen.findByRole("button", { name: "Stop" });

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("stops a drawing under way without an error", async () => {
    stubApi(waitForCancel);
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "a cat{Enter}");
    await user.click(await screen.findByRole("button", { name: "Stop" }));

    await waitFor(() => expect(screen.getByRole("button", { name: "Draw" })).toBeEnabled());
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
