// A small DOM stand-in for running the desk modules in node. Shared by the node tests.
export class Text {
  constructor(value) { this.nodeType = 3; this.textContent = String(value); }
}
export class Element {
  constructor(tag, ns = "") {
    this.nodeType = 1;
    this.tagName = tag;
    this.namespaceURI = ns;
    this.attributes = new Map();
    this.childNodes = [];
    this.parentNode = null;
    this.style = {};
    this.options = [];
    this.listeners = {};
    this.listenerOptions = {};
    const own = this;
    this.dataset = new Proxy({}, {
      get: (_, k) => own.getAttribute("data-" + String(k).replace(/[A-Z]/g, c => "-" + c.toLowerCase())) ?? undefined,
      set: (_, k, v) => (own.setAttribute("data-" + String(k).replace(/[A-Z]/g, c => "-" + c.toLowerCase()), v), true),
    });
    this.classList = {
      add: (...names) => own.setAttribute("class", [...new Set([...own.classes(), ...names])].join(" ")),
      remove: (...names) => own.setAttribute("class", own.classes().filter(c => !names.includes(c)).join(" ")),
      contains: name => own.classes().includes(name),
      toggle: (name, force = !own.classes().includes(name)) => {
        (force ? own.classList.add : own.classList.remove)(name);
        return force;
      },
    };
  }
  classes() { return (this.getAttribute("class") ?? "").split(/\s+/).filter(Boolean); }
  get className() { return this.getAttribute("class") ?? ""; }
  set className(v) { this.setAttribute("class", v); }
  setAttribute(k, v) { this.attributes.set(k, String(v)); }
  getAttribute(k) { return this.attributes.has(k) ? this.attributes.get(k) : null; }
  hasAttribute(k) { return this.attributes.has(k); }
  removeAttribute(k) { this.attributes.delete(k); }
  get children() { return this.childNodes.filter(n => n.nodeType === 1); }
  append(...nodes) {
    for (let node of nodes) {
      if (!(node instanceof Element) && !(node instanceof Text)) node = new Text(node);
      node.parentNode?.childNodes.splice(node.parentNode.childNodes.indexOf(node), 1);
      node.parentNode = this;
      this.childNodes.push(node);
    }
  }
  appendChild(node) { this.append(node); return node; }
  prepend(...nodes) {
    const rest = this.childNodes.splice(0);
    this.append(...nodes);
    this.childNodes.push(...rest);
  }
  insertBefore(node, ref) {
    this.append(node);
    if (ref) this.childNodes.splice(this.childNodes.indexOf(ref), 0, this.childNodes.pop());
    return node;
  }
  remove() {
    this.parentNode?.childNodes.splice(this.parentNode.childNodes.indexOf(this), 1);
    this.parentNode = null;
  }
  before(...nodes) { for (const node of nodes) this.parentNode.insertBefore(node, this); }
  after(...nodes) {
    const parent = this.parentNode, next = parent.childNodes[parent.childNodes.indexOf(this) + 1] ?? null;
    for (const node of nodes) parent.insertBefore(node, next);
  }
  get childElementCount() { return this.children.length; }
  get firstElementChild() { return this.children[0] ?? null; }
  get lastElementChild() { return this.children.at(-1) ?? null; }
  click() { this.onclick?.({target: this, preventDefault() {}}); }
  replaceChildren(...nodes) {
    for (const node of this.childNodes) node.parentNode = null;
    this.childNodes = [];
    this.append(...nodes);
  }
  get textContent() { return this.childNodes.map(n => n.textContent).join(""); }
  set textContent(v) { this.replaceChildren(...(v === "" || v == null ? [] : [String(v)])); }
  get isConnected() { return this.connected || !!this.parentNode?.isConnected; }
  add(option) { this.options.push(option); }
  addEventListener(type, fn, options) {
    (this.listeners[type] ??= []).push(fn);
    (this.listenerOptions[type] ??= []).push(options);
  }
  focus() { document.activeElement = this; }
  contains(node) {
    for (let n = node; n; n = n.parentNode) if (n === this) return true;
    return false;
  }
  closest() { return null; }
  getBoundingClientRect() { return {left: 0, top: 0, width: this.clientWidth ?? 0, height: 0}; }
  *descendants() {
    for (const child of this.children) {
      yield child;
      yield* child.descendants();
    }
  }
  matches(selector) {
    return selector.match(/[.#]?[\w-]+|\[[^\]]+\]/g).every(part => {
      if (part.startsWith(".")) return this.classes().includes(part.slice(1));
      if (part.startsWith("[")) {
        const [, name, op, value] = part.match(/^\[([\w-]+)(?:([\^]?=)"([^"]*)")?\]$/);
        const own = this.getAttribute(name);
        return op === "^=" ? own?.startsWith(value) : op ? own === value : own !== null;
      }
      return this.tagName === part;
    });
  }
  querySelectorAll(selector) { return [...this.descendants()].filter(n => n.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
}
// Lettering outside the kit's glyph table is measured as an average glyph.
const canvas = {font: "", measureText(s) { return {width: [...String(s)].length * .55 * parseFloat(this.font)}; }};
globalThis.document = {
  createElementNS: (ns, tag) => new Element(tag, ns),
  createElement: tag => Object.assign(new Element(tag), tag === "canvas" ? {getContext: () => canvas} : {}),
  fonts: {ready: Promise.resolve()},
  activeElement: null,
  documentElement: new Element("html"),
  addEventListener() {},
};
globalThis.Option = class { constructor(text, value) { this.text = text; this.value = String(value); } };
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
globalThis.requestAnimationFrame = () => 0;
globalThis.cancelAnimationFrame = () => {};
