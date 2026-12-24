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
// the claim's small model as it was asked, if it had one.
// world is {name: value}: what the reader moved, each a number, a word, true or false. The names are the claim's
// quantities, or the things its solver's own binding names. null goes back to what the solver returned. A form answers
// from details.shows alone, and says so where it has nothing for that world. Its own controls stay inside it.

export const SHOWS=256*1024;

// Whether a check's details.shows, if it has one, is a JSON object small enough to draw from.
export function fits(check) {
  const shows=check?.details?.shows;
  if (shows===undefined) return true;
  if (!shows || typeof shows!=="object" || Array.isArray(shows)) return false;
  try { return JSON.stringify(shows).length<=SHOWS; } catch { return false; }
}

// cards: the catalog's cards, {name: {asks, library, order, form, style}}. load: how a form arrives, for tests.
export function solverForms(cards={}, {load=name=>import("./solvers/"+name+".js"), base="/solvers/"}={}) {
  const modules=new Map(), shown=new Set(), moves=new WeakMap();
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
    if (!has(name) || !fits(check) || !sentence?.parentNode) return Promise.resolve(null);
    forget(false);
    const place=document.createElement("div");
    place.className="solver-form";
    place.dataset.solver=name;
    sentence.after(place);
    return module(name).then(form=>{
      try { form?.glyph?.(sentence,check); } catch { /* The sentence still reads. */ }
      let made=null;
      try { if (typeof form?.show==="function") made=form.show(place,check,context)||{}; } catch { made=null; }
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
  return {attach, pull, marks, has};
}
