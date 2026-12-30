import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import PromptBox from "../PromptBox";

// Renders the prompt box with spies for its callbacks
function setup(props = {}) {
  const onSubmit = vi.fn();
  const onStop = vi.fn();

  render(<PromptBox busy={false} error="" onSubmit={onSubmit} onStop={onStop} {...props} />);

  return { onSubmit, onStop, input: screen.getByRole("textbox", { name: "Prompt" }), user: userEvent.setup() };
}

describe("PromptBox", () => {
  it("sends the trimmed prompt on Enter", async () => {
    const { onSubmit, input, user } = setup();
    await user.type(input, "  a cat {Enter}");

    expect(onSubmit).toHaveBeenCalledWith("a cat");
  });

  it("adds a line on Shift+Enter", async () => {
    const { onSubmit, input, user } = setup();
    await user.type(input, "a cat{Shift>}{Enter}{/Shift}on a mat");

    expect(onSubmit).not.toHaveBeenCalled();
    expect(input).toHaveValue("a cat\non a mat");
  });

  it("can't send a blank prompt", async () => {
    const { onSubmit, input, user } = setup();
    await user.type(input, "   {Enter}");

    expect(onSubmit).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Draw" })).toBeDisabled();
  });

  it("sends with the button", async () => {
    const { onSubmit, input, user } = setup();
    await user.type(input, "a cat");
    await user.click(screen.getByRole("button", { name: "Draw" }));

    expect(onSubmit).toHaveBeenCalledWith("a cat");
  });

  it("stops with the button or Escape while busy, and doesn't send", async () => {
    const { onSubmit, onStop, input, user } = setup({ busy: true });
    await user.click(screen.getByRole("button", { name: "Stop" }));
    await user.type(input, "{Escape}");
    await user.type(input, "x{Enter}");

    expect(onStop).toHaveBeenCalledTimes(2);
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("tells the page each time the text changes", async () => {
    const onType = vi.fn();
    const { input, user } = setup({ onType });
    await user.type(input, "cat");

    expect(onType).toHaveBeenCalledTimes(3);
  });

  it("shows the error", () => {
    setup({ error: "Can't reach Drew right now." });

    expect(screen.getByRole("alert")).toHaveTextContent("Can't reach Drew right now.");
  });

  it("hides the count far from the limit", async () => {
    const { input, user } = setup();
    await user.click(input);
    await user.paste("x".repeat(449));

    expect(screen.queryByText(/\/500$/)).not.toBeInTheDocument();
  });

  it("shows the count near the limit", async () => {
    const { input, user } = setup();
    await user.click(input);
    await user.paste("x".repeat(450));

    expect(screen.getByText("450/500")).not.toHaveClass("full");
  });

  it("stops typing at the limit and marks the count", async () => {
    const { input, user } = setup();
    await user.click(input);
    await user.paste("x".repeat(600));

    expect(input).toHaveValue("x".repeat(500));
    expect(screen.getByText("500/500")).toHaveClass("full");
  });
});
