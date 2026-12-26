// Living forms. A solver may ship milfoil/web/solvers/<name>.js, and a <name>.css beside it. The desk then draws its
// form where the solver's sentence stands. Every form keeps one rule:
//
//   The page may turn, look up, count, weigh and replay what a solver returned.
//   It may never search, prove, draw anything new or invent.
//
// Whatever a form needs beyond its sentence, the solver has already returned in details.shows: a JSON object of at
// most 256 KB. The server refuses a larger one, and the page draws no form for a check that carries one.
// The catalog says which solvers have a form, so the desk never asks for one that is not there.
//
// A form is an ES module that may export:
//   glyph(sentence, check)       A drawing about ten pixels high, under the number in the sentence that came from the solver.
//                                The words of the sentence stay as they are.
//   show(place, check, context)  The living form, drawn into place, an element right after the sentence. It may return
//                                {move(), pull(world), mark(layer, chart)}: the one move it makes by itself when its
//                                sentence is read, its answer when the reader pulls its claim's thread to another possible
//                                world, and its own mark on that thread (milfoil/web/solvers/README.md, "The thread").
// check is the solver's evidence. context is {claim, checks, model}: the claim it answered, every check on that claim, and
// the claim's small model as it was asked, if it had one. copy is true where the page draws the sentence a second time,
// and such a form keeps its live words to itself unless the reader is working in it. voice is voice() below, for a form
// whose words should speak only where the reader works.
// world is {name: value}: what the reader moved, each a number, a word, true or false. The names are the claim's
// quantities, or the things its solver's own binding names. null goes back to what the solver returned. A form answers
// from details.shows alone, and says so where it has nothing for that world. It follows every pull itself, and the page
// never draws it again for one. Its own controls stay inside it, and one named in data-figure-control gets the focus back
// when the page is drawn again for something else.

export const SHOWS=256*1024;

// Where the reader works: the element the focus went to, a key, a click or a pointer pressed, last, with every element
// it stood in then, and whether a pointer is held now, as in a drag. Live words on the page speak only where the reader
// works, so that what the page changes for another claim, or a press elsewhere, is not read out, and a drag is read out
// once, when it lets go.
const reader={path:[],held:false,owed:new Set()};
const work=event=>{
  const path=[];
  for (let node=event.target; node; node=node.parentNode ?? node.host) path.push(node);
  reader.path=path;
};
const MODIFIERS=new Set(["Shift","Control","Alt","Meta"]);
globalThis.addEventListener?.("focusin",work,true);
globalThis.addEventListener?.("click",work,true);
// A key other than a modifier means no drag goes on, even where a pointer let go outside the window unheard.
globalThis.addEventListener?.("keydown",event=>{ work(event); if (!MODIFIERS.has(event.key)) reader.held=false; },true);
globalThis.addEventListener?.("pointerdown",event=>{ work(event); reader.held=true; },true);
// Once the pointer lets go, and what letting go changes is written, the words that waited are read out, each once.
const release=()=>setTimeout(()=>{
  reader.held=false;
  const owed=[...reader.owed];
  reader.owed.clear();
  for (const again of owed) again();
});
for (const type of ["pointerup","pointercancel"]) globalThis.addEventListener?.(type,release,true);

// Whether the reader works in scope, an element or a list of them: the focus, a key or a press was last in one of them.
export const working=scope=>[scope].flat().some(node=>!!node && reader.path.includes(node));

// voice(region, scope) gives say(...nodes), which puts nodes, or strings, in place of what a live region holds. scope()
// is the element the words belong to, such as a claim's item, or a copy of a form, or a list of elements: a copy and the
// sentence it is drawn after, so that a press on the sentence's glyph counts as working in the copy. The words are read
// out only where the reader works in it, and only when they change. Elsewhere they change quietly. While a pointer is
// held, they wait, and are read out once, as they stand when it lets go.
export function voice(region, scope) {
  const again=()=>{
    if (!region.isConnected || !working(scope())) return;
    region.setAttribute("aria-live","polite");
    // The same words, put in afresh, are read out.
    region.append(...region.childNodes);
  };
  return (...nodes)=>{
    const text=nodes.map(node=>typeof node==="string" ? node : node.textContent).join("");
    if (text===region.textContent) return;
    const here=working(scope());
    region.setAttribute("aria-live",here && !reader.held ? "polite" : "off");
    region.replaceChildren(...nodes);
    if (here && reader.held) reader.owed.add(again);
  };
}

// Whether a check's details.shows, if it has one, is a JSON object small enough to draw from.
export function fits(check) {
  const shows=check?.details?.shows;
  if (shows===undefined) return true;
  if (!shows || typeof shows!=="object" || Array.isArray(shows)) return false;
  try { return JSON.stringify(shows).length<=SHOWS; } catch { return false; }
}

// The page is drawn again for a new turn, or for a view that came from elsewhere, and every form with it. A control that
// had the focus in a form gets it back in the same form drawn again. The form is found by its solver and its place among
// that solver's forms on the page, and the control by its name in data-figure-control. Where that control cannot take the
// focus now, the form's first named control that can gets it. Call this before the page is drawn again, and what it returns after.
// The forms come in a moment after the page, so the focus goes back in the next frame, and only if it fell off the page.
export function keepFocus(page) {
  const active=document.activeElement, control=active?.dataset?.figureControl;
  let form=control ? active : null;
  while (form && !(form.classList?.contains("solver-form") && form.dataset?.solver)) form=form.parentNode;
  if (!form || !page?.contains(form)) return ()=>{};
  const solver=form.dataset.solver, forms=()=>[...page.querySelectorAll(".solver-form")].filter(place=>place.dataset.solver===solver);
  const at=forms().indexOf(form);
  return ()=>requestAnimationFrame(()=>{
    const now=document.activeElement;
    if (now && now!==document.body && now.isConnected) return;
    const named=[...(forms()[at]?.querySelectorAll("[data-figure-control]") ?? [])];
    for (const node of [...named.filter(node=>node.dataset.figureControl===control), ...named]) {
      node.focus?.({preventScroll:true});
      if (document.activeElement===node) return;
    }
  });
}

// cards: the catalog's cards, {name: {asks, library, order, form, style}}. load: how a form arrives, for tests.
export function solverForms(cards={}, {load=name=>import("./solvers/"+name+".js"), base="/solvers/"}={}) {
  const modules=new Map(), shown=new Set(), moves=new WeakMap(), said=new Set();
  const has=name=>typeof name==="string" && Object.hasOwn(cards,name) && !!cards[name]?.form;
  const watch=typeof IntersectionObserver==="function" ? new IntersectionObserver(entries=>{
    for (const {target,isIntersecting} of entries) {
      const move=isIntersecting && moves.get(target);
      if (!move) continue;
      watch.unobserve(target);
      moves.delete(target);
      try { move(); } catch { /* A form that fails leaves its sentence as it was. */ }
    }
  },{threshold:.6}) : null;
  // Let go of forms that have left the page. A page may place what it draws a moment later, so a new one stays a second.
  function forget(all) {
    const now=Date.now();
    for (const entry of shown) {
      if (entry.place.isConnected || (!all && now-entry.born<1000)) continue;
      watch?.unobserve(entry.sentence);
      shown.delete(entry);
    }
    for (const entry of said) if (!entry.sentence.isConnected && (all || now-entry.born>=1000)) said.delete(entry);
  }
  function module(name) {
    if (!modules.has(name)) {
      if (cards[name].style && document.head) {
        const sheet=document.createElement("link");
        sheet.rel="stylesheet";
        sheet.href=base+name+".css";
        document.head.append(sheet);
      }
      modules.set(name,Promise.resolve().then(()=>load(name)).catch(()=>null));
    }
    return modules.get(name);
  }
  // Give a solver's sentence its glyph, and its form after it, once its module is in. Without one the sentence stays alone.
  function attach(sentence, check, context={}) {
    const name=check?.solver;
    forget(false);
    // Every solver's sentence is known, with a form or without, so that the thread can tell which solver is being read.
    if (typeof name==="string" && sentence?.parentNode) said.add({sentence,claim:context.claim ?? null,solver:name,born:Date.now()});
    if (!has(name) || !fits(check) || !sentence?.parentNode) return Promise.resolve(null);
    const place=document.createElement("div");
    place.className="solver-form";
    place.dataset.solver=name;
    sentence.after(place);
    return module(name).then(form=>{
      try { form?.glyph?.(sentence,check); } catch { /* The sentence still reads. */ }
      let made=null;
      try { if (typeof form?.show==="function") made=form.show(place,check,{...context,voice})||{}; } catch { made=null; }
      if (!made) {
        place.remove();
        return null;
      }
      shown.add({sentence,place,made,born:Date.now(),claim:context.claim ?? null,solver:name});
      if (typeof made.move==="function" && watch) {
        moves.set(sentence,()=>made.move());
        watch.observe(sentence);
      }
      return made;
    });
  }
  // A claim is named by its id, or by the claim itself where two checks of a turn ask claims with the same id.
  const ours=(own, claim)=>own!==null && (own===claim || typeof claim==="string" && own.id===claim);
  // Pass a pull of one claim's thread to every form still on the page for that claim.
  function pull(claim, world) {
    forget(true);
    for (const {made,claim:own} of shown) {
      if (!ours(own,claim) || typeof made.pull!=="function") continue;
      try { made.pull(world ?? null); } catch { /* One form failing leaves the others to answer. */ }
    }
  }
  // The marks the forms on the page for one claim put on its thread, each with the sentence and form it belongs to.
  function marks(claim) {
    forget(true);
    return [...shown].filter(({made,claim:own})=>ours(own,claim) && typeof made.mark==="function")
      .map(({made,solver,sentence,place})=>({solver,sentence,place,mark:(layer,chart)=>made.mark(layer,chart)}));
  }
  // Every solver's sentence on the page for one claim, with its form where it has one, and whether that form marks the
  // thread. A sentence with no mark is still a solver's being read.
  function sentences(claim) {
    forget(true);
    return [...said].filter(({claim:own})=>ours(own,claim)).map(({sentence,solver})=>{
      const entry=[...shown].find(entry=>entry.sentence===sentence);
      return {solver,sentence,place:entry?.place ?? null,marks:typeof entry?.made.mark==="function"};
    });
  }
  return {attach, pull, marks, sentences, has};
}
