import { useEffect, useRef } from "react";
import { createRenderer } from "../lib/renderer";

// The full-screen dot grid, with the current drawing on it
export default function DotGrid({ drawing, busy, label }) {
  const canvasRef = useRef(null);
  const rendererRef = useRef(null);

  useEffect(() => {
    const renderer = createRenderer(canvasRef.current);

    rendererRef.current = renderer;

    return () => {
      renderer.destroy();
      rendererRef.current = null;
    };
  }, []);

  useEffect(() => {
    rendererRef.current.setDrawing(drawing);
  }, [drawing]);

  useEffect(() => {
    rendererRef.current.setBusy(busy);
  }, [busy]);

  return (
    <canvas
      ref={canvasRef}
      className="grid"
      role={drawing ? "img" : undefined}
      aria-label={drawing ? `Drawing: ${label}` : undefined}
      aria-hidden={drawing ? undefined : "true"}
    />
  );
}
