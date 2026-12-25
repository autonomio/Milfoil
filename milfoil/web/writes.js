// The desk's writes to its inquiry. One goes at a time, and the rest wait their turn in the order they were asked for,
// so none is dropped: a question, the Setup panel, a fork, an import. A view the page settles itself, as a claim's pull
// or a figure's rerun, takes the place of one that waits, so the newest goes. A write asked for again while the same one
// is out or waits is that write, so a second click sends it once.
//
// writes({request, api, state, render, notice, settling, stale, sent})
//   request(path, options)  the desk's fetch; api is the inquiry's path
//   state()                 the inquiry the page shows
//   render(next)            draws an answer from the server
//   notice(text)            tells the reader what went wrong, or clears that with ""
//   settling                the views the page settles itself (settles() in thread.js)
//   stale()                 the page waits to reload for a new version, so it draws nothing more it reads
//   sent(action)            follows each write the server took, before its answer is drawn
// It returns
//   send(action, data, {wait})  a write. wait() is called if it has to wait: it says so where the reader asked for it,
//                               and returns what takes the words away once the write goes.
//   settle(inspect, thread)     a view the page settles itself; thread is the claim's, for a claim's pull
//   run(go, {wait})             any other write, as an import, which go() makes whole
//   busy()                      whether a write is out
// A write that changes an inquiry, or a view of one of its turns, goes only to the inquiry it was asked on. These change
// none, or name their own.
const FREE = new Set(["view", "open", "new", "delete", "sync"]);
// These carry a view of the page beside what they change. Where the page shows another page or turn by the time one goes,
// it goes without that view (settles().later), which would land there or be refused.
const SIDE = new Set(["keep", "unkeep"]);
// A view refused because the inquiry changed reads it again and goes again, this many times at most.
const AGAIN = 2;
// Two views are the same where they hold the same, whatever order their names come in.
const text = view => JSON.stringify(view ?? {}, (_, v) => v && typeof v === "object" && !Array.isArray(v) ?
  Object.fromEntries(Object.entries(v).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)) : v);

export function writes({request, api, state, render, notice, settling, stale = () => false, sent = () => {}}) {
  const line = [];
  let out = null;

  function next() {
    if (out || !line.length) return;
    const write = out = line.shift();
    write.unwait?.();
    write.unwait = null;
    Promise.resolve().then(write.go).catch(() => {}).finally(() => {
      out = null;
      write.done();
      next();
    });
  }

  function ask(go, {key = null, settle = false, wait = null} = {}) {
    const same = key === null ? null : [out, ...line].find(write => write?.key === key);
    if (same) return same.promise;
    if (settle) {
      const older = line.findIndex(write => write.settle);
      if (older >= 0) {
        const [gone] = line.splice(older, 1);
        gone.unwait?.();
        gone.done();
      }
    }
    const write = {go, key, settle, unwait: null};
    write.promise = new Promise(done => { write.done = done; });
    line.push(write);
    if (out) write.unwait = wait?.() ?? null;
    next();
    return write.promise;
  }

  // The inquiry as the server holds it now, drawn, or false where it cannot be read or drawn.
  async function reread() {
    if (stale()) return false;
    const res = await request(api);
    if (!res.ok) return false;
    const fresh = await res.json();
    if (stale()) return false;
    render(fresh);
    return true;
  }

  async function post({action, data, thread = null, asked = null}) {
    try {
      for (let tries = 0; ; tries++) {
        const now = state();
        if (!now) return;
        // One asked for on an inquiry no longer open goes no more. One that would have changed it says so. A view of
        // one of its turns had nothing of the reader's to keep, so it says nothing, and leaves what was said before.
        if (thread !== null && now.thread.id !== thread) {
          if (action !== "view") notice("This was not sent, because another inquiry opened before it.");
          return;
        }
        notice("");
        const sync = action === "sync";
        const res = await request(sync ? api + "/sync" : api, {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({revision: now.revision, action: sync ? undefined : action, ...data})});
        const result = await res.json();
        // A view changes only what is shown. One the server refused because the inquiry changed since the page read it
        // reads the inquiry again and goes again, so a pull the page shows is saved. One that a newer one of the page's
        // own takes the place of goes no more, nor does one the page was drawn anew without for a view saved elsewhere.
        // Drawn anew for another change, as a Keep from elsewhere, it is still the reader's newest, and goes again.
        const held = now.layout?.inspect;
        if (res.status === 409 && action === "view" && tries < AGAIN && await reread()) {
          if (asked && !settling.again(asked, text(held) === text(state()?.layout?.inspect))) return;
          continue;
        }
        if (!res.ok) throw new Error(result.error);
        sent(action);
        settling.answer(asked);
        render(result);
        return;
      }
    } catch (error) {
      // A view of the page's own that the server did not save: the page reads the inquiry again and is drawn from what it
      // holds, so it shows no pull the server lost.
      if (asked) {
        settling.fail(asked);
        try { await reread(); } catch {}
      }
      notice(error.message);
    }
    finally { settling.done(asked); }
  }

  return {
    send(action, data = {}, {wait = null} = {}) {
      const now = state();
      if (!now) return Promise.resolve();
      const turn = action === "view" && data.layout?.focus != null;
      const thread = (FREE.has(action) && !turn) || data.thread != null ? null : now.thread.id;
      const later = SIDE.has(action) ? settling.later(data) : () => data;
      return ask(() => post({action, data: later(), thread}), {key: action + " " + JSON.stringify(data), wait});
    },
    settle(inspect, thread = null) {
      const waits = out !== null, asked = settling.ask(inspect, thread, waits);
      return ask(() => (!waits || settling.next() === asked) && post({action: "view", data: {layout: {inspect}}, asked}),
        {settle: true});
    },
    run: (go, {wait = null} = {}) => ask(go, {wait}),
    busy: () => out !== null,
  };
}
