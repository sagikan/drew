import { useEffect, useRef, useState } from "react";
import DotGrid from "./components/DotGrid";
import PromptBox from "./components/PromptBox";
import { useMachine } from "./hooks/useMachine";
import { keepDrawing, wake } from "./lib/api";
import { DRAWING } from "./lib/drawingMachines";
import { browserDrawer } from "./lib/model/client";
import { MODEL_GRID_SIZE } from "./lib/model/grammar";

// The page: the dot grid with Drew's drawing, and the prompt box under it; `drawer` draws in the browser
export default function App({ drawer = browserDrawer }) {
  const [status, send] = useMachine(DRAWING);
  const [drawing, setDrawing] = useState(null);
  const [label, setLabel] = useState("");
  const [error, setError] = useState("");
  const requestRef = useRef(null);
  const drawingsRef = useRef(0);
  const thinking = status === "thinking";
  const busy = thinking || status === "drawing";

  useEffect(() => {
    wake();
  }, []);

  // Draws the prompt in the browser, showing its points as they come; the prompt box sends nothing until Drew is done
  async function handleSubmit(prompt) {
    const request = new AbortController();
    const id = ++drawingsRef.current;

    // Shows the strokes so far; the first point ends the thinking and starts the drawing
    function show(strokes, done) {
      setDrawing({ id, size: MODEL_GRID_SIZE, strokes, done });
      setLabel(prompt);
      send("draw");
    }

    requestRef.current = request;
    setDrawing(null);
    send("ask");

    try {
      const result = await drawer.draw(prompt, { signal: request.signal, onStrokes: (strokes) => show(strokes, false) });

      show(result.strokes, true);
      send("finish");
      keepDrawing(prompt, result);
    } catch (err) {
      setDrawing(null);

      if (err.name === "AbortError") {
        send("stop");
      } else {
        setError(err.message);
        send("fail");
      }
    } finally {
      requestRef.current = null;
    }
  }

  // Cancels the drawing under way
  function handleStop() {
    requestRef.current?.abort();
  }

  return (
    <main>
      <DotGrid drawing={status === "drawing" || status === "drawn" ? drawing : null} busy={thinking} label={label} />
      <PromptBox busy={busy} error={status === "failed" ? error : ""} onSubmit={handleSubmit} onStop={handleStop} onType={drawer.prepare} />
    </main>
  );
}
