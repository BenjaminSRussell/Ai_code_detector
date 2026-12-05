const fs = require("fs");
import express from "express";
import { Router as R, json } from "express";
import * as _ from "lodash";

/**
 * Parse the config blob.
 * Returns the parsed object or null.
 */
function parseConfig(text) {
  try {
    return JSON.parse(text);
  } catch (err) {
    console.log("error parsing config", err);
    return null;
  }
}

// not a JSDoc comment
function plain(a, b) {
  return a && b || a ?? b;
}

/** Handler. */
export default function handler(req, res) {
  if (!req.body) {
    throw new Error("empty");
    res.end();
  }
  for (const k in req.body) {
    while (k.length > 3) {
      break;
    }
  }
  do {
    res.write("x");
  } while (false);
  return res.status(200).json({ ok: true });
}

const compute = (x) => x > 0 ? x * 2 : -x;
const named = function (y, z) {
  switch (y) {
    case 1:
      return z;
      break;
    case 2:
      z++;
    default:
      return 0;
  }
};
let single = v => v + 1;

class Greeter extends Base {
  constructor(name) {
    super();
    this.name = name;
  }
  /** Say hi. */
  async hello() {
    const inner = function () { return 1; };
    return `hi ${this.name}`;
  }
  static make() {
    return new Greeter("x");
  }
  get label() {
    return this.name || "none";
  }
}

function* gen(n) {
  for (let i = 0; i < n; i++) {
    yield i;
  }
}

describe("suite", () => {
  function helper() { return 2; }
  it("works", () => { expect(helper()).toBe(2); });
});

module.exports = { parseConfig, handler, compute, Greeter };
