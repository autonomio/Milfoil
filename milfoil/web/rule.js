// A rule a solver returned, and the only arithmetic the page does with it: work it out at the reader's numbers.
//
//   The page may turn, look up, count, weigh and replay what a solver returned.
//   It may never search, prove, draw anything new or invent.
//
// A rule comes as trees in JSON, never as code to run. A tree is a whole number, a name, or a list whose first item says
// what to do with the rest: ["+", a, b, ...] and ["*", a, b, ...] add and multiply, ["-", a] negates, ["/", a, b] divides,
// ["^", a, b] raises a to b, ["e", m, k] is m times ten to the k, ["pi"] and ["E"] are the constants, and exp, log, sqrt,
// sin, cos, tan, asin, acos, atan, abs, floor and ceil take one tree, min and max two or more. A name is a quantity or the
// result. Where a step has no real value, the whole tree has none, and work gives NaN.

const ONE = {exp:Math.exp, log:Math.log, sqrt:Math.sqrt, sin:Math.sin, cos:Math.cos, tan:Math.tan, asin:Math.asin,
  acos:Math.acos, atan:Math.atan, abs:Math.abs, floor:Math.floor, ceil:Math.ceil};
// A name from a rule picks a step or a comparison only when it is one of those named here, never one that every object
// has, such as constructor or toString.
const own = (table, name) => typeof name === "string" && Object.hasOwn(table, name);
const DEPTH = 64, PARTS = 4000;
const real = v => Number.isFinite(v) ? v : NaN;

// Whether a value is a tree in this form, no deeper or larger than the page will work out.
export function isTree(node, depth = 0, count = {n:0}) {
  if (++count.n > PARTS || depth > DEPTH) return false;
  if (typeof node === "number") return Number.isSafeInteger(node);
  if (typeof node === "string") return node.length > 0 && node.length <= 60;
  if (!Array.isArray(node) || !node.length || typeof node[0] !== "string") return false;
  const [kind, ...rest] = node;
  if (kind === "pi" || kind === "E") return rest.length === 0;
  if (kind === "e") return rest.length === 2 && rest.every(Number.isSafeInteger) && Math.abs(rest[1]) <= 330;
  const arity = kind === "+" || kind === "*" || kind === "min" || kind === "max" ? rest.length >= 2 :
    kind === "/" || kind === "^" ? rest.length === 2 : kind === "-" || own(ONE, kind) ? rest.length === 1 : false;
  return arity && rest.every(part => isTree(part, depth + 1, count));
}

// A tree worked out at these values: {name: number}. NaN where it has no real value.
export function work(node, values) {
  if (typeof node === "number") return node;
  if (typeof node === "string") return Object.hasOwn(values, node) && typeof values[node] === "number" ? values[node] : NaN;
  const [kind, ...rest] = node;
  if (kind === "pi") return Math.PI;
  if (kind === "E") return Math.E;
  if (kind === "e") return real(rest[0] * 10 ** rest[1]);
  const parts = rest.map(part => work(part, values));
  if (parts.some(Number.isNaN)) return NaN;
  switch (kind) {
    case "+": return real(parts.reduce((a, b) => a + b, 0));
    case "*": return real(parts.reduce((a, b) => a * b, 1));
    case "-": return -parts[0];
    case "/": return parts[1] ? real(parts[0] / parts[1]) : NaN;
    case "^": return parts[0] < 0 && !Number.isInteger(parts[1]) ? NaN : real(parts[0] ** parts[1]);
    case "min": return Math.min(...parts);
    case "max": return Math.max(...parts);
    default: return own(ONE, kind) ? real(ONE[kind](parts[0])) : NaN;
  }
}

const COMPARE = {"<":(a, b) => a < b, "<=":(a, b) => a <= b, ">":(a, b) => a > b, ">=":(a, b) => a >= b};
// Whether a value is one of the comparisons a rule's conditions may make.
export const isComparison = op => own(COMPARE, op);
// Whether a comparison holds, counting a gap below a billionth of the two as none, as people do.
export function compare(a, op, b) {
  if (!Number.isFinite(a) || !Number.isFinite(b) || !own(COMPARE, op)) return false;
  if (Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b), 1e-300)) return op === "<=" || op === ">=";
  return COMPARE[op](a, b);
}
