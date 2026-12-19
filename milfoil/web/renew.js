// A desk left open notices when a new version of Milfoil is live. At a quiet moment it says so in the
// middle of the screen, reloads, and comes back to the same place: the same notice stands on both sides
// of the reload, so the old page fades into it and the new one fades out of it.
const KEY="milfoil-renew", SWEEP=2400, root=document.documentElement;
const motion=()=>!matchMedia("(prefers-reduced-motion: reduce)").matches && root.dataset.motion!=="reduced";
const wait=ms=>new Promise(done=>setTimeout(done,ms));
let running=null, coming=null, since=0, timer=0, active=Date.now(), leaving=false, quiet=()=>true, save=()=>({});
for (const type of ["keydown","pointerdown","wheel","touchstart","input"])
  addEventListener(type,()=>{ active=Date.now(); },{capture:true,passive:true});

// What the page saved before it reloaded itself, read once on arrival.
export const returned=(()=>{
  try {
    const saved=JSON.parse(sessionStorage.getItem(KEY) || "null");
    sessionStorage.removeItem(KEY);
    return saved && Date.now()-saved.at < 20000 ? saved : null;
  } catch { return null; }
})();
if (!returned) delete root.dataset.renew;

export function watch(options) { ({quiet,save}=options); }
// Once a new version has answered, the page keeps showing what it had: a restarted server opens on the
// latest turn, and drawing that would lose the reader's place before it could be saved.
export const stale=()=>coming!==null || leaving;

// Every reply names the build that sent it. A new one must hold for a moment, so a deploy that briefly
// answers from both versions does not reload the page twice.
export function seen(build) {
  if (!build || leaving) return;
  running??=build;
  if (build===running) { coming=null; return; }
  if (coming!==build) { coming=build; since=Date.now(); }
  timer||=setInterval(attempt,1000);
}

function attempt() {
  if (!coming || Date.now()-since < 2000 || returned && Date.now()-returned.at < 60000) return;
  // A field being written in gets a longer pause than a page being read: its text comes back either way.
  const field=document.activeElement?.matches?.("input,textarea,select,[contenteditable]");
  if (!document.hidden && (Date.now()-active < (field ? 12000 : 2500) || !quiet())) return;
  clearInterval(timer);
  leave();
}

async function leave() {
  leaving=true;
  const shown=!document.hidden;
  if (shown) {
    root.dataset.renew="out";
    root.getBoundingClientRect();
    root.dataset.renew="in";
    document.body.inert=true;
    await wait(motion() ? 1700 : 1200);
  }
  const line=document.querySelector("#renew .renew-line")?.getAnimations?.()[0];
  try {
    sessionStorage.setItem(KEY,JSON.stringify({...save(), at:Date.now(), theme:root.dataset.theme,
      motion:root.dataset.motion, sweep:Math.round(line?.currentTime ?? 0) % SWEEP, shown}));
  } catch {}
  location.reload();
}

// Once the new page stands where the old one was, the notice fades away.
export async function arrived() {
  await document.fonts?.ready;
  await wait(80);
  if (!motion()) return delete root.dataset.renew;
  root.dataset.renew="out";
  await wait(900);
  if (root.dataset.renew==="out") delete root.dataset.renew;
}
