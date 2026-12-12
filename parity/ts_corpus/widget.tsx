import React, { useState, type FC } from "react";
import type { Props } from "./types";
import Default, * as NS from "./ns";

/**
 * A counter widget.
 */
export const Counter: FC<Props> = ({ start }) => {
  const [n, setN] = useState<number>(start ?? 0);
  if (n > 10 && start) {
    return <div>big</div>;
  }
  return <button onClick={() => setN(n + 1)}>{n}</button>;
};

export abstract class Shape {
  abstract area(): number;
  /** Describe. */
  describe(): string {
    return this.area() > 10 ? "large" : "small";
  }
}

export function useThing<T>(x: T, flag?: boolean): [T, boolean] {
  try {
    return [x, !!flag];
  } finally {
    console.log("done");
  }
}

// Plain comment above.
function sum(...xs: number[]): number {
  let t = 0;
  for (const x of xs) {
    t += x;
  }
  return t;
  t = -1;
}

interface Foo {
  bar(): void;
}

export default Counter;
