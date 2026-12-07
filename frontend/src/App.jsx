import { useEffect, useRef, useState } from "react";
import DotGrid from "./components/DotGrid";
import PromptBox from "./components/PromptBox";
import { useMachine } from "./hooks/useMachine";
import { requestDrawing, wake } from "./lib/api";
import { DRAWING } from "./lib/drawingMachines";

// The page: the dot grid with Drew's drawing, and the prompt box under it
export default function App() {
  const [status, send] = useMachine(DRAWING);
  const [drawing, setDrawing] = useState(null);
  const [label, setLabel] = useState("");
  const [error, setError] = useState("");
  const requestRef = useRef(null);
  const thinking = status === "thinking";

  useEffect(() => {
    wake();
  }, []);

  // Asks Drew to draw the prompt; the prompt box sends nothing while Drew is thinking
  async function handleSubmit(prompt) {
    const request = new AbortController();

    requestRef.current = request;
    send("ask");

    try {
      const result = await requestDrawing(prompt, request.signal);

      setDrawing(result);
      setLabel(prompt);
      send("draw");
    } catch (err) {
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
      <DotGrid drawing={status === "drawn" ? drawing : null} busy={thinking} label={label} />
      <PromptBox busy={thinking} error={status === "failed" ? error : ""} onSubmit={handleSubmit} onStop={handleStop} />
    </main>
  );
}
