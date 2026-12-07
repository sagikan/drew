import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import DotGrid from "../DotGrid";

const DRAWING = { size: 32, strokes: [[[0, 0], [1, 1]]], model: "placeholder" };

describe("DotGrid", () => {
  it("hides the empty grid from screen readers", () => {
    const { container } = render(<DotGrid drawing={null} busy={false} label="" />);

    expect(container.querySelector("canvas")).toHaveAttribute("aria-hidden", "true");
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("labels a drawing with its prompt", () => {
    render(<DotGrid drawing={DRAWING} busy={false} label="a cat" />);

    expect(screen.getByRole("img", { name: "Drawing: a cat" })).toBeInTheDocument();
  });
});
