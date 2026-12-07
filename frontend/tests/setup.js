import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";

// jsdom has no canvas: the renderer sees no context and does nothing
HTMLCanvasElement.prototype.getContext = () => null;

// Blocks real network calls: a test that needs fetch stubs it
beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn(() => Promise.reject(new Error("Unmocked fetch: stub it in the test"))));
});

afterEach(() => {
  cleanup();
});
