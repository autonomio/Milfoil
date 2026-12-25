// Prints the decision evidence a reader sees for each receipt on stdin. Run by tests/test_causal_decision.py.
import {causalEvidence} from "../milfoil/web/causation.js";

let source = "";
for await (const chunk of process.stdin) source += chunk;
const pages = JSON.parse(source).map(({plan, result}) => {
  const lines = [];
  causalEvidence(plan, result, (tag, text) => lines.push(text), () => {});
  return lines;
});
console.log(JSON.stringify(pages));
