import { useLayoutEffect, useRef, useState } from "react";
import { MAX_PROMPT_LENGTH } from "../lib/api";

// The textarea grows with its text up to this height (px), then scrolls
const MAX_INPUT_HEIGHT = 192;
// The character count only shows this close to the limit
const COUNT_FROM = MAX_PROMPT_LENGTH - 50;

/* The prompt input: Enter draws, Shift+Enter adds a line, and while Drew draws the button (or Escape) stops it.
   `onType` hears each change to the text, so the model can start loading while the visitor types */
export default function PromptBox({ busy, error, onSubmit, onStop, onType }) {
  const [text, setText] = useState("");
  const inputRef = useRef(null);
  const prompt = text.trim();

  useLayoutEffect(() => {
    const input = inputRef.current;

    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, MAX_INPUT_HEIGHT)}px`;
  }, [text]);

  // Draws the prompt, or stops the drawing under way
  function handleSubmit(event) {
    event?.preventDefault();

    if (busy) {
      onStop();
    } else if (prompt) {
      onSubmit(prompt);
    }
  }

  // Sends on Enter, except while typing with an input method or when Shift is held
  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();

      if (!busy) {
        handleSubmit();
      }
    } else if (event.key === "Escape" && busy) {
      onStop();
    }
  }

  return (
    <form className="prompt" onSubmit={handleSubmit} aria-busy={busy}>
      {error && (
        <p className="prompt-error" role="alert">
          {error}
        </p>
      )}
      <div className="prompt-box">
        <textarea
          ref={inputRef}
          rows={1}
          value={text}
          maxLength={MAX_PROMPT_LENGTH}
          placeholder="What should Drew draw?"
          aria-label="Prompt"
          autoFocus
          onChange={(event) => {
            setText(event.target.value);
            onType?.();
          }}
          onKeyDown={handleKeyDown}
        />
        {text.length >= COUNT_FROM && (
          <span className={text.length >= MAX_PROMPT_LENGTH ? "prompt-count full" : "prompt-count"}>
            {text.length}/{MAX_PROMPT_LENGTH}
          </span>
        )}
        <button type="submit" className="send" disabled={!busy && !prompt} aria-label={busy ? "Stop" : "Draw"}>
          {busy ? <StopIcon /> : <ArrowIcon />}
        </button>
      </div>
    </form>
  );
}

// An arrow pointing up
function ArrowIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M12 19V5M5 12l7-7 7 7" />
    </svg>
  );
}

// A rounded square
function StopIcon() {
  return (
    <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
      <rect width="12" height="12" rx="2.5" fill="currentColor" />
    </svg>
  );
}
