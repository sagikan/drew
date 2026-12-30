import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import App from "../App";

const DRAWING = { size: 32, strokes: [[[0, 0], [1, 1]]], model: "drew@test" };

// Answers every API call: the health check and the drawing the page keeps
function stubApi() {
  const fetch = vi.fn((url) => Promise.resolve(url.endsWith("/api/health") ? new Response('{"status":"ok"}') : new Response(null, { status: 204 })));

  vi.stubGlobal("fetch", fetch);

  return fetch;
}

// A drawer whose drawings go the way `draw` says
function fakeDrawer(draw) {
  return { prepare: vi.fn(), draw: vi.fn(draw) };
}

// Draws until the drawing is cancelled, then rejects the way the browser drawer does
function waitForCancel(prompt, { signal }) {
  return new Promise((resolve, reject) => {
    signal.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
  });
}

// Renders the page with a drawer, and types a prompt and Enter
async function ask(drawer, prompt = "a cat") {
  const user = userEvent.setup();
  render(<App drawer={drawer} />);
  await user.type(screen.getByRole("textbox", { name: "Prompt" }), `${prompt}{Enter}`);

  return user;
}

describe("App", () => {
  it("wakes the API, draws the prompt in the browser and keeps the drawing", async () => {
    const fetch = stubApi();
    const drawer = fakeDrawer(async () => DRAWING);
    await ask(drawer);
    const drawing = await screen.findByRole("img", { name: "Drawing: a cat" });

    expect(drawing).toBeInTheDocument();
    expect(drawer.draw).toHaveBeenCalledWith("a cat", expect.objectContaining({ signal: expect.any(AbortSignal) }));
    expect(fetch).toHaveBeenCalledWith("/api/health");
    expect(fetch).toHaveBeenCalledWith("/api/drawings", expect.objectContaining({ body: JSON.stringify({ prompt: "a cat", drawing: DRAWING }) }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Draw" })).toBeEnabled());
  });

  it("shows the strokes as they come, and can be stopped until the drawing is done", async () => {
    stubApi();
    const drawer = fakeDrawer((prompt, { onStrokes, signal }) => {
      onStrokes([[[0, 0]]]);

      return waitForCancel(prompt, { signal });
    });
    await ask(drawer);

    expect(await screen.findByRole("img", { name: "Drawing: a cat" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Stop" })).toBeInTheDocument();
  });

  it("starts loading the model while the visitor types", async () => {
    stubApi();
    const drawer = fakeDrawer(async () => DRAWING);
    const user = userEvent.setup();
    render(<App drawer={drawer} />);
    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "a");

    expect(drawer.prepare).toHaveBeenCalled();
    expect(drawer.draw).not.toHaveBeenCalled();
  });

  it("shows why a drawing failed", async () => {
    stubApi();
    await ask(fakeDrawer(async () => {
      throw new Error("Drew can't draw in this browser.");
    }));
    const alert = await screen.findByRole("alert");

    expect(alert).toHaveTextContent("Drew can't draw in this browser.");
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("hides the last error while Drew thinks about the next prompt", async () => {
    stubApi();
    const drawer = fakeDrawer(waitForCancel);
    drawer.draw.mockRejectedValueOnce(new Error("Can't reach Drew right now."));
    const user = await ask(drawer);
    await screen.findByRole("alert");
    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "{Enter}");
    await screen.findByRole("button", { name: "Stop" });

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("stops a drawing under way without an error, and keeps nothing", async () => {
    const fetch = stubApi();
    const user = await ask(fakeDrawer((prompt, { onStrokes, signal }) => {
      onStrokes([[[0, 0]]]);

      return waitForCancel(prompt, { signal });
    }));
    await user.click(await screen.findByRole("button", { name: "Stop" }));

    await waitFor(() => expect(screen.getByRole("button", { name: "Draw" })).toBeEnabled());
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalledWith("/api/drawings", expect.anything());
  });
});
