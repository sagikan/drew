import { useCallback, useState } from "react";

// Holds a state that only changes by the moves its machine allows; a move that isn't allowed is ignored
export function useMachine(machine, initial = machine.initial) {
  const [state, setState] = useState(initial);
  const send = useCallback((event, pick) => {
    setState((current) => machine.follow(current, event, pick));
  }, [machine]);

  return [state, send];
}
