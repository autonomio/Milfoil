import {causalEvidence,repeated} from "./causation.js";
import {story} from "./story.js";
import {reading as readAnswer, hint, clearHints} from "./reading.js";
import {mountSharing} from "./sharing.js";
import {mountSettings} from "./settings.js";
import {caption, number, svg, varied} from "./plot.js";
import {field} from "./field.js";
import {figure, disposeFigures, enterFull, leaveFull, steady} from "./figures.js";
import {notebook, history} from "./notebook.js";
import {openPause, suggestions} from "./pause.js";
import {rerun} from "./rerun.js";
import {futures} from "./futures.js";
import {stage} from "./explore.js";
import {board} from "./board.js";
import {watch, seen, stale, returned, arrived} from "./renew.js";
import {solverForms, keepFocus} from "./solver-forms.js";
import {drawThread, settles} from "./thread.js";
import {used, counts, account, claimed} from "./used.js";
import {writes} from "./writes.js";

const $ = id => document.getElementById(id);
const api = "/api/v1/inquiry";
const animate = field(document.querySelector("canvas"));
const icons = {
  canvas:"M4 8V4h4m8 0h4v4m0 8v4h-4M8 20H4v-4M7 12l5-5 5 5-5 5z",
  path:"M7 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0M21 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0M7 6h9a3 3 0 0 1 0 6H8a3 3 0 0 0 0 6h9",
  journal:"M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
  board:"M2 8h2M8 8h4M16 8h6M8 8a2 2 0 1 1-4 0 2 2 0 1 1 4 0M16 8a2 2 0 1 1-4 0 2 2 0 1 1 4 0M6 10v2a5 5 0 0 0 5 5h3M18 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0M18 17h4",
  plus:"M12 4v16M4 12h16", close:"M6 6l12 12M6 18 18 6", check:"M4 12l5 5L20 6",
  up:"M12 20V4m-7 7 7-7 7 7", arrow:"M4 12h16m-7-7 7 7-7 7",
  sun:"M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 1v3m0 16v3M1 12h3m16 0h3M4 4l2.2 2.2m11.6 11.6L20 20M4 20l2.2-2.2M17.8 6.2 20 4",
  moon:"M19.5 15a9 9 0 0 1-11-11 9 9 0 1 0 11 11Z",
  left:"M3 4h18v16H3zM9 4v16", right:"M3 4h18v16H3zM15 4v16", bar:"M3 4h18v16H3zM3 15h18",
  folder:"M3 19V5h7l2 3h8v3M3 19l3-8h16l-3 8z",
  fork:"M6 4v13m0-4c0-6 12 0 12-7M9 19a3 3 0 1 1-6 0 3 3 0 1 1 6 0M14 7l4-4 4 4",
  repo:"M5 18V6a3 3 0 0 1 3-3h11v18H8a3 3 0 0 1 0-6h11M10 3v6l2-1 2 1V3",
  download:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  retry:"M4 11a8 8 0 1 1 2 7M4 5v6h6", rerun:"M20 12a8 8 0 1 1-2.3-5.7M20 4v5h-5", back:"M20 12H4m7-7-7 7 7 7",
  keep:"M6 3h12v18l-6-4.5L6 21z",
  lens:"M17 9a6 6 0 1 1-12 0 6 6 0 1 1 12 0M19 15a6 6 0 1 1-12 0 6 6 0 1 1 12 0",
  solver:"M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5",
  rubric:"M3 6l1.5 1.5L8 4m3 2h10M3 12l1.5 1.5L8 10m3 2h10M3 18l1.5 1.5L8 16m3 2h10",
  write:"M15 5l4 4M4 20l5-1L21 7a2.8 2.8 0 0 0-4-4L5 15z",
  trash:"M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3",
  down:"M6 9l6 6 6-6",
  formed:"M9 6h11M9 12h11M9 18h11M4.5 6h.01M4.5 12h.01M4.5 18h.01"
};
function icon(key) {
  const shape = svg("svg", {viewBox:"0 0 24 24", width:19, height:19, "aria-hidden":true, class:"icon"});
  svg("path",{d:icons[key]},shape);
  return shape;
}
function add(parent, tag, cls="", text="") {
  const node=document.createElement(tag);
  node.className=cls;
  node.textContent=text;
  parent.append(node);
  return node;
}
// The composer, Setup and the docs call the rubric Conditions.
const setupName=key=>key==="rubric"?"Conditions":key[0].toUpperCase()+key.slice(1);
function button(parent, text, run, cls="") {
  const b=add(parent,"button",cls,text);
  b.type="button";
  b.onclick=run;
  return b;
}
function label(parent, text) {
  caption(add(parent,"span","caption"), text);
}
const plural=(n,name) => n+" "+name+(n===1 ? "" : name==="lens" ? "es" : "s");
const same=(a,b) => JSON.stringify(a)===JSON.stringify(b);
// A table the data gives, looked up by a name the data gives: a quantity named as every object's own members are, such as
// toString, finds nothing it does not hold.
const ownOf=(table,name) => table!=null && Object.hasOwn(table,name) ? table[name] : undefined;
// Each solver's library name, and its living form if it has one, from its card in the catalog.
const solverNames={};
let forms=solverForms();
const phaseText={empty:"Ready", ready:"Your turn", thinking:"Thinking", checking:"Interpreting results",
  waiting:"Waiting for agent", interrupted:"Interrupted", finished:"Finished"};
const drafts=new Map();
const draftKey=book=>book.turns.length ? book.id : "untitled";
if (returned?.draft) drafts.set(returned.draft.key,{text:returned.draft.text,choice:returned.draft.choice});
let state, catalog, design, choice=null, reading=false, boardView=null, arrival=null;
// A claim's thread on the page settles its pull into the canvas view itself, and its forms follow the pull themselves.
// settling holds the views the page settles itself, in flight or waiting to go. claimThreads are the threads on the page.
const settling=settles();
let claimThreads=[];

function notice(message) {
  $("notice").textContent=message;
  $("notice").hidden=!message;
}
$("notice").onclick=()=>notice("");
let settings, openSettings, user, sharing;
async function request(path, options) {
  const response=await fetch(path,options);
  seen(response.headers.get("X-Milfoil-Build"));
  const identity=response.headers.get("X-Milfoil-User");
  if (user && (response.status===401 || response.status===403 || identity && identity!==user)) {
    // A previous member's workspace must never survive a sign-in change.
    location.replace("/");
    throw new Error("Portal sign-in changed");
  }
  user??=identity;
  return response;
}
function applySettings(next) {
  settings=next;
  document.documentElement.dataset.motion=next.motion;
  document.documentElement.dataset.theme=next.theme;
  if (state) read();
}
async function toggleTheme() {
  const theme=state.layout.theme==="dark"?"light":"dark";
  if (!settings) return view({theme});
  try {
    const response=await request("/api/v1/settings",{method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({revision:settings.revision,action:"save",changes:{theme}})});
    if (!response.ok) return openSettings("appearance");
    applySettings(await response.json());
    openSettings.update(settings);
  } catch { notice("Could not save your theme."); }
}
function canAnswer() {
  if (!settings || settings.accounts[settings.provider].connected) return true;
  openSettings(Object.values(settings.accounts).some(a=>a.connected)?"models":"accounts");
  return false;
}
async function read() {
  if (reading || writer.busy() || document.hidden) return;
  reading=true;
  const before=state?.revision;
  try {
    if (!catalog) {
      const response=await request(api+"/catalog");
      if (!response.ok) throw new Error("Cannot open Milfoil");
      catalog=await response.json();
      for (const [id,card] of Object.entries(catalog.cards||{})) solverNames[id]=card.library;
      forms=solverForms(catalog.cards);
      if (!catalog.settings) openSettings=mountSettings(null,null,request,showRepository);
    }
    let first=false;
    if (catalog.settings && !settings) {
      const response=await request("/api/v1/settings");
      if (!response.ok) throw new Error("Cannot load settings");
      applySettings(await response.json());
      openSettings=mountSettings(settings,applySettings,request,showRepository);
      if (catalog.sharing) {
        sharing=mountSharing({request,getState:()=>state,render,notice,visuals:catalog.visuals,lenses:catalog.lenses,solverNames,told});
        const refresh=()=>{ if (!document.hidden && state) sharing.refresh(); };
        setInterval(refresh,20000);
        document.addEventListener("visibilitychange",refresh);
      }
      first=true;
    }
    if (state?.progress) {
      const progress=await request(api+"/progress");
      if (progress.ok) {
        const next=await progress.json();
        if (writer.busy() || state.revision!==before || stale()) return;
        if (next.revision===before && next.progress) {
          showProgress(next.progress);
          updateFormed(next.progress);
          return;
        }
      }
    }
    const res=await request(api,{headers:before ? {"If-None-Match":'"'+before+'"'} : {}});
    if (res.status===304) return;
    if (!res.ok) throw new Error("Cannot open the inquiry");
    const next=await res.json();
    if (!writer.busy() && state?.revision===before && !stale()) {
      render(next);
      if (first && !next.library.length) canAnswer();
    }
    else if (stale() && $("notice").textContent.endsWith("Retrying")) notice("");
  } catch (error) { notice(error.message+" · Retrying"); }
  finally { reading=false; }
}
// Every write waits for the one out, and goes in the order the reader asked for it (writes.js). A sent question leaves
// the reply, and the next turn starts with none.
const writer=writes({request,api,state:()=>state,render,notice,settling,stale,sent:action=>{
  if (action!=="turn") return;
  drafts.delete(draftKey(state.thread));
  $("input").value="";
  rewordFor=null;
}});
// Where the reader last asked for something: the control they used, or the form they sent.
let acted=null;
for (const type of ["click","submit"]) addEventListener(type,ev=>{
  const at=(type==="submit" ? ev.submitter??ev.target.querySelector?.('[type="submit"]') :
    ev.target.closest?.("button,a,select,input,[role=button]"))??null;
  acted=at;
  setTimeout(()=>{ if (acted===at) acted=null; });
},true);
// A write that has to wait for the one before it says so beside the control the reader used, until it goes. A wait too
// short to see says nothing. A dialog says so in its own words.
const WAITS="Goes once the change before it is saved.";
const waits=add(document.body,"div","waits-note");
waits.role="status";
const waitingAt=[];
let waitsTimer=0;
function waitHere(at) {
  return ()=>{
    if (!at?.isConnected || at.closest("dialog")) return null;
    waitingAt.push(at);
    placeWaits();
    return ()=>{
      waitingAt.splice(waitingAt.indexOf(at),1);
      if (!waitingAt.includes(at)) at.classList.remove("waits-turn");
      placeWaits();
    };
  };
}
// The words are written once, so they are read out once, however many writes wait. They are in the layer the reader
// works in: a modal one, as the full canvas, keeps the page behind it from sight and from reading.
function placeWaits() {
  clearTimeout(waitsTimer);
  if (!waitingAt.length) return void (waits.textContent="");
  const layer=waitingAt.findLast(n=>n.isConnected)?.closest('[aria-modal="true"]')??document.body;
  if (waits.parentNode!==layer) layer.append(waits);
  waits.inert=false;
  waitsTimer=setTimeout(()=>{
    const at=waitingAt.findLast(n=>n.isConnected);
    if (!at) return void (waits.textContent="");
    for (const n of waitingAt) n.classList.add("waits-turn");
    if (waits.textContent!==WAITS) waits.textContent=WAITS;
    const box=at.getBoundingClientRect(), {width,height}=waits.getBoundingClientRect();
    waits.style.left=Math.max(8,Math.min(box.left+(box.width-width)/2,innerWidth-width-8))+"px";
    waits.style.top=(box.top-height-8>=8 ? box.top-height-8 : box.bottom+8)+"px";
  },150);
}
function send(action, data={}) {
  if (state && (action==="turn" || action==="retry" || action==="fork" && data.choice!=null) && !canAnswer()) return Promise.resolve();
  return writer.send(action,data,{wait:waitHere(acted)});
}
const view=layout => send("view",{layout});
// A view the page settles itself, as a claim's pull or a figure's rerun, waits behind the writes asked for before it,
// and takes the place of one of its own that waits, so the newest goes. It goes only while the page shows the inquiry,
// page and turn it was asked on.
const settleView=(inspect, thread=null) => writer.settle(inspect,thread);
const show=focus => view({page:"current",focus});
const setup=setup => view({setup,right:true,left:false});
const pending=() => ["thinking","waiting","checking"].includes(state.thread.phase) && !openPause(state.thread.turns.at(-1),state.thread.phase);
for (const el of document.querySelectorAll("[data-icon]")) {
  el.prepend(icon(el.dataset.icon));
  if (!el.title && el.ariaLabel) el.title=el.ariaLabel;
}
$("setup").append(icon("right"));
$("setup").title="Research setup";
$("current").onclick=()=>show(null);
$("path").onclick=()=>{
  const {origin,turns}=state.thread;
  view({page:"path",focus:state.layout.focus??forkStart(origin,turns.length)});
};
$("journal").onclick=()=>view({page:"journal"});
$("board").onclick=()=>view({page:"board"});
$("new").onclick=()=>send("new");
$("theme").onclick=toggleTheme;
$("status").onclick=()=>view({status:!state.layout.status});
$("library").onclick=()=>view({left:!state.layout.left,right:false});
$("setup").onclick=()=>view({right:!state.layout.right,left:false});
$("close-left").onclick=()=>view({left:false});
$("close-right").onclick=()=>view({right:false});
$("finish").onclick=()=>send(state.thread.phase==="finished"?"resume":"finish");
$("retry-sync").onclick=()=>send("sync");
const itemTip=add(document.body,"div","item-tip");
itemTip.role="tooltip";
itemTip.hidden=true;
let tipTimer, tipTarget;
function hideItemTip() {
  clearTimeout(tipTimer);
  tipTarget=null;
  itemTip.hidden=true;
}
function showItemTip(item,lines) {
  hideItemTip();
  tipTarget=item;
  tipTimer=setTimeout(()=>{
    const row=item.getBoundingClientRect();
    if (!row.height) return;
    itemTip.replaceChildren();
    for (const line of lines) add(itemTip,"p","",line);
    itemTip.hidden=false;
    const {width,height}=itemTip.getBoundingClientRect();
    const beside=row.left>width+20;
    const top=beside ? row.top+(row.height-height)/2 :
      row.bottom+height+14<innerHeight ? row.bottom+6 : row.top-height-6;
    itemTip.style.left=(beside ? row.left-width-12 : Math.min(row.left,innerWidth-width-8))+"px";
    itemTip.style.top=Math.max(8,Math.min(top,innerHeight-height-8))+"px";
  },500);
}
$("options").onscroll=hideItemTip;
window.addEventListener("resize",hideItemTip);
document.addEventListener("keydown",ev=>{
  if ($("preview").open || $("delete-dialog").open) return;
  if (ev.key==="Escape" && !itemTip.hidden) return hideItemTip();
  if (ev.key==="Escape" && state && (state.layout.left || state.layout.right)) view({left:false,right:false});
});

function resizeInput() {
  const input=$("input");
  input.style.height="auto";
  input.style.height=input.scrollHeight+"px";
  $("send").disabled=!input.value.trim();
  if (!state.thread.turns.length) animate(input.value, state.thread.design.lenses.length, false);
  markChoice();
}
// The chosen option stays marked while its line leads the reply. Editing that line drops the link, visibly.
function markChoice() {
  const kept=reply().choice;
  for (const b of $("decision").querySelectorAll("[data-choice]")) b.ariaPressed=String(+b.dataset.choice===kept);
}
$("input").oninput=resizeInput;
window.addEventListener("resize",()=>{
  if (!$("composer").hidden) resizeInput();
});
$("input").onkeydown=e=>{
  if(e.key==="Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
};
function reply() {
  const text=$("input").value;
  // A question cut off before its answer replies to the answer before it.
  const label=state.thread.turns.findLast(t=>t.answer)?.answer?.choices[choice];
  // Keep the thread's choice marker only while its full line is intact.
  if (label && (text===label || text.startsWith(label+"\n"))) return {choice,text:text.slice(label.length+1)};
  return {text};
}
// A question stays as it was sent until it has gone, and goes once however often Send is pressed.
$("composer").onsubmit=async e=>{
  e.preventDefault();
  const input=$("input");
  if ($("send").disabled || input.readOnly) return;
  input.readOnly=true;
  try { await send("turn",reply()); }
  finally { input.readOnly=false; }
};
for(const b of document.querySelectorAll("[data-setup]")) b.onclick=()=>setup(b.dataset.setup);
for(const b of document.querySelectorAll("[data-section]")) b.onclick=()=>setup(b.dataset.section);

// Keep the original bytes intact. Parsing files in JavaScript can round saved numbers.
function downloadBlob(name,blob) {
  const link=document.createElement("a");
  link.href=URL.createObjectURL(blob);
  link.download=name;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),30000);
}
$("download").onclick=async ev=>{
  ev.preventDefault();
  notice("");
  const {href,download}=ev.currentTarget;
  try {
    const response=await request(href);
    if (!response.ok) throw new Error((await response.json()).error);
    downloadBlob(download,await response.blob());
  } catch (error) { notice(error.message); }
};

const preview=$("preview");
let selectedFile;
$("open-file").onclick=()=>$("file").click();
$("cancel-file").onclick=()=>preview.close();
preview.oncancel=ev=>{ if ($("cancel-file").disabled) ev.preventDefault(); };
preview.onclose=()=>{ if (!preview.open) selectedFile=null; };
$("file").onchange=()=>{
  const [file]=$("file").files;
  if (!file) return;
  $("file").value="";
  notice("");
  selectedFile=file;
  $("file-name").textContent=file.name;
  $("file-title").textContent=$("file-info").textContent="";
  $("import-file").hidden=$("replay-checks").hidden=$("file-note").hidden=true;
  preview.showModal();
  fileAction("verify");
};
$("replay-checks").onclick=()=>fileAction("replay");
$("import-file").onclick=()=>fileAction("import");

async function fileAction(action) {
  const file=selectedFile, importing=action==="import";
  const status=$("verification"), open=$("import-file"), replay=$("replay-checks");
  const words={verify:"Checking file integrity…",replay:"Rechecking calculations…",import:"Opening a copy…"}[action];
  $("cancel-file").disabled=importing;
  open.disabled=replay.disabled=true;
  status.textContent=words;
  // An import writes the inquiry, so it takes its turn among the desk's writes: it waits for one out, saying so here, and
  // the writes asked for while it runs go once it is done.
  if (!importing) return checkFile(file,action);
  return writer.run(()=>checkFile(file,action),{wait:()=>{
    status.textContent=WAITS;
    return ()=>{ status.textContent=words; };
  }});
}
async function checkFile(file, action) {
  const importing=action==="import";
  const status=$("verification"), open=$("import-file"), replay=$("replay-checks");
  const headers={"Content-Type":"application/json"};
  if (importing) headers["If-Match"]='"'+state.revision+'"';
  try {
    if (file.size>128*1024**2) throw new Error("Use the Milfoil command line for files larger than 128 MiB.");
    const response=await request(api+"/"+action,{method:"POST",headers,body:file});
    const result=await response.json();
    if (file!==selectedFile || !preview.open) return;
    if (!response.ok) throw new Error(result.error);
    if (importing) {
      preview.close();
      render(result);
      return;
    }
    $("file-title").textContent=result.title;
    $("file-info").textContent=[plural(result.turns,"turn"),plural(result.checks,"check"),
      result.legacy?"Earlier JSON":"Milfoil "+result.milfoil_version].join(" · ");
    status.textContent=result.legacy?"Turn history checked. This file has no whole-file checksum.":"File integrity verified.";
    if (result.replay) {
      const matched=result.replay.filter(item=>item.matched).length;
      // A receipt made by another Milfoil cannot match byte for byte. Say so once per reason, not as a failure.
      const older={};
      for (const item of result.replay) if (!item.matched && item.reproduced) (older[item.reason]??=[]).push(item);
      add(status,"p","",matched+" of "+plural(result.replay.length,"calculation")+" matched.");
      for (const [reason,items] of Object.entries(older)) add(status,"p","",plural(items.length,"calculation")+" · "+reason);
      for (const item of result.replay.filter(item=>!item.reproduced))
        add(status,"p","", "Turn "+item.turn+" · Check "+item.check+" · "+item.reason);
    }
    replay.hidden=!result.checks;
    open.hidden=$("file-note").hidden=false;
    $("file-note").textContent="Opening creates a separate copy."+(result.checks?" Only recheck calculations from files you trust.":"");
  } catch (error) {
    if (file===selectedFile) status.textContent=error.message;
  } finally {
    if (file===selectedFile) $("cancel-file").disabled=open.disabled=replay.disabled=false;
  }
}

function originLabel(origin) {
  if (!origin) return "Original";
  if (origin.shared_by) return "Fork from @"+origin.shared_by+" · Turn "+origin.turn;
  return origin.kind==="fork" ? "Fork from turn "+origin.turn : "Imported";
}

const isFork=entry=>entry.origin?.kind==="fork";
// A fork is named by its first step beside its parent. A fork whose parent was deleted keeps the question it carries.
const threadName=entry=>{
  if (!isFork(entry) || entry.origin.shared_by) return entry.title;
  if (entry.first_step) return entry.first_step;
  return state?.library.some(e=>e.id===entry.origin.thread) ? "Awaiting first step" : entry.title;
};
const forkStart=(origin,count)=>origin?.kind==="fork"?Math.min(origin.turn,count-1):null;
const openPath=(entry,focus=forkStart(entry.origin,entry.turns))=>send("open",{thread:entry.id,layout:{page:"path",focus}});

function library() {
  const root=$("questions"), query=$("find").value.trim().toLowerCase();
  root.replaceChildren();
  const ids=new Set(state.library.map(item=>item.id)), children=new Map();
  for (const entry of state.library) {
    const id=isFork(entry)&&ids.has(entry.origin.thread) ? entry.origin.thread : null;
    if (!children.has(id)) children.set(id,[]);
    children.get(id).push(entry);
  }
  function branch(parent,entry,matched=false) {
    const group=add(parent,"div","branch"), name=threadName(entry);
    const b=button(group,"",()=>state.layout.page==="path"?openPath(entry):
      send("open",{thread:entry.id,layout:{page:state.layout.page}}));
    add(b,"span","",name);
    b.title=name;
    const forks=children.get(entry.id);
    const kind=forks&&!entry.origin ? "Main thread" : originLabel(entry.origin);
    const meta=add(b,"small","",kind+" · "+plural(entry.turns,"turn"));
    if (isFork(entry)) meta.prepend(icon("fork"));
    b.ariaPressed=entry.id===state.thread.id;
    b.disabled=pending();
    const remove=button(group,"",()=>confirmDelete(entry),"remove");
    remove.append(icon("trash"));
    remove.ariaLabel="Delete “"+name+"”";
    remove.title="Delete inquiry";
    remove.disabled=pending();
    matched=matched||name.toLowerCase().includes(query);
    for (const child of forks||[]) branch(group,child,matched);
    // Keep the ancestry visible when only a descendant matches the search.
    if (!matched && !group.querySelector(":scope > .branch")) group.remove();
  }
  for (const entry of children.get(null)||[]) branch(root,entry);
  if (!root.childElementCount) add(root,"p","muted",state.library.length ? "No matches" : "Your first question will appear here.");
}
$("find").oninput=library;
// Deleting asks first and says what goes with the inquiry. Forks keep their own copies of its turns.
const removal=$("delete-dialog");
let removing=null;
function confirmDelete(entry) {
  removing=entry;
  const forks=state.library.filter(e=>isFork(e) && e.origin.thread===entry.id).length;
  const repo=state.repository;
  $("delete-title").textContent=threadName(entry);
  $("delete-info").textContent=[
    "This removes "+plural(entry.turns,"turn")+" from this desk. It cannot be undone.",
    forks===1 ? "Its fork stays, with its own copy of the turns." :
      forks ? "Its "+forks+" forks stay, with their own copies of the turns." : "",
    sharing ? "Any shares you sent of it are withdrawn." : "",
    repo ? "The next sync removes its folder from "+repo.name+". Earlier commits keep it." : "",
  ].filter(Boolean).join(" ");
  removal.showModal();
  $("keep-inquiry").focus();
}
$("keep-inquiry").onclick=()=>removal.close();
removal.onclose=()=>{ removing=null; };
$("delete-inquiry").onclick=async()=>{
  const entry=removing;
  removal.close();
  if (!entry) return;
  await send("delete",{thread:entry.id});
  if (state.library.some(e=>e.id===entry.id)) return;
  drafts.delete(entry.id);
  sharing?.refresh();
  // The deleted row took the focus with it.
  if (state.layout.left) $("find").focus();
};
// The status bar and the Setup panel say the same thing: what ran in the shown turn, and what the next one is asked to use.
const counted=spec=>[plural(spec.lenses.length,"lens"), plural(spec.solvers.length,"solver")].join(" · ");
function setupSummary(turn,index) {
  const {design:next}=state.thread;
  const ran=turn?.answer && counts(used(turn));
  if (ran) return "Turn "+(index+1)+" ran "+ran;
  if (turn?.formulation) return counted(turn.formulation);
  if (next.lenses.length || next.solvers.length) return counted(next);
  return "Lenses chosen per turn";
}
function shownTurn() {
  const {thread:{turns},layout:{focus}}=state, index=focus??turns.length-1;
  return {turn:turns[index], index};
}
function setupNote() {
  const section=state.layout.setup, note=$("setup-note");
  note.hidden=section==="rubric";
  if (note.hidden) return;
  const {turn,index}=shownTurn(), rows=turn?.answer ? used(turn)[section] : [];
  const names=rows.filter(row=>row.ran).map(nameOf).join(", ");
  const lenses=section==="lenses", most=words[catalog.most]||catalog.most, extra=design.lenses.length-catalog.most;
  note.textContent=(rows.length ? "Turn "+(index+1)+" ran "+(names||"none of its "+section)+". " : "")+
    (lenses && extra>0 ? "A turn looks through "+most+" lenses at most. Uncheck "+extra+" to apply this setup." :
      design[section].length ? lenses ? "The next turn looks through every lens checked here, "+most+" at most." :
        "The next turn is asked to use the solvers checked here." :
      "With none checked, Milfoil chooses "+(lenses ? "up to "+most+" lenses" : "the solvers")+" for each turn.");
}
const words=["no","one","two","three","four","five","six","seven","eight","nine"];
// A full setup takes no further lens until one is unchecked. A saved one may hold more than a turn looks through.
function capLenses() {
  const n=design.lenses.length, full=state.layout.setup==="lenses" && n>=catalog.most;
  for (const box of $("options").querySelectorAll("input")) box.disabled=full && !box.checked;
  $("save").disabled=n>catalog.most;
}
function options() {
  const section=state.layout.setup, rubric=section==="rubric", list=$("options");
  const {turn,index}=shownTurn();
  const ran=turn?.answer && !rubric ? used(turn)[section].filter(row=>row.ran).map(row=>row.id) : [];
  setupNote();
  $("grades").hidden=section!=="lenses";
  $("criterion").hidden=!rubric;
  $("rubric").value=design.rubric;
  list.hidden=$("filter").hidden=rubric;
  list.classList.toggle("lenses",section==="lenses");
  hideItemTip();
  $("filter").placeholder="Filter "+section;
  for(const b of document.querySelectorAll("[data-section]")) b.ariaPressed=b.dataset.section===section;
  list.replaceChildren();
  if (rubric) return;
  const query=$("filter").value.trim().toLowerCase();
  // Each list shows names alone, in alphabetical order. The tip says the rest. A saved inquiry may still select a solver
  // that is no longer offered.
  const lenses=section==="lenses", nameOf=id=>lenses ? catalog.lenses[id].name : catalog.cards[id].library;
  const ids=lenses ? Object.keys(catalog.lenses) :
    Object.keys(catalog.cards).filter(id=>catalog.guide[id] || design.solvers.includes(id));
  for (const id of ids.sort((a,b)=>nameOf(a).localeCompare(nameOf(b)))) {
    const name=nameOf(id), standing=lenses ? catalog.lenses[id].standing : null;
    const about=lenses ? [catalog.lenses[id].question] : [catalog.cards[id].asks,...catalog.guide[id]||[]];
    if (!(id+" "+name+" "+about.join(" ")+" "+(standing?.grade||"")).toLowerCase().includes(query)) continue;
    const item=add(list,"label","item");
    const box=add(item,"input");
    box.type="checkbox";
    box.checked=design[section].includes(id);
    box.onchange=()=>{
      if (box.checked) design[section].push(id);
      else design[section]=design[section].filter(v=>v!==id);
      countSetup();
      setupNote();
      capLenses();
    };
    const copy=add(item,"div","",name);
    if (ran.includes(id)) add(copy,"span","ran-in","Ran in turn "+(index+1));
    if (standing) {
      const grade=add(item,"small","",standing.grade);
      // A check mark for the great ones leaves the others readable.
      if (standing.grade==="great") grade.replaceChildren(icon("check"));
    }
    const lines=[...about,...standing?.lines||[]];
    box.setAttribute("aria-description",lines.join(" "));
    item.onpointerenter=()=>showItemTip(item,lines);
    item.onpointerleave=box.onblur=ev=>{
      if (tipTarget===item && ev.pointerType!=="touch") hideItemTip();
    };
    item.ontouchend=ev=>{
      if (tipTarget===item && !itemTip.hidden) ev.preventDefault();
      hideItemTip();
    };
    item.onpointercancel=hideItemTip;
    // Tab may scroll the row into view before the next frame.
    box.onfocus=()=>requestAnimationFrame(()=>{
      if (box.matches(":focus-visible")) showItemTip(item,lines);
    });
  }
  if (!list.childElementCount) add(list,"p","muted","No matches");
  capLenses();
}
function countSetup() {
  for (const b of document.querySelectorAll("[data-section]")) {
    const key=b.dataset.section, value=design[key];
    b.textContent=setupName(key)+(value.length ? key==="rubric"?" ✓":" "+value.length : "");
  }
}
$("filter").oninput=options;
$("rubric").oninput=()=>{ design.rubric=$("rubric").value; countSetup(); };
$("clear").onclick=()=>{
  const key=state.layout.setup;
  design[key]=key==="rubric"?"":[];
  countSetup();
  options();
};
$("save").onclick=()=>send("configure",{design,layout:{right:false}});

let reader, replyMode="", decisionKey;
// The notebook of how a turn formed: shown while a turn runs, kept until its answer is
// opened, and reopened for any turn from How this formed.
let formedFor=null, formed=null, formedKey="", formedAt=null, formedSteps=[], shownForming=false;
// An interrupted question the reader is rewording: its turn's key while the reply shows it.
let rewordFor=null;
function revealReply(mode) {
  replyMode=mode;
  const open=mode==="manual" || mode==="end";
  const toggle=$("write-reply");
  $("composer").classList.toggle("expanded",open);
  $("reply").inert=!!toggle && !open;
  if (toggle) {
    toggle.ariaExpanded=String(open);
    toggle.ariaLabel=open?"Hide reply":$("input").value?"Edit reply":"Write a reply";
    toggle.querySelector("span").textContent=toggle.ariaLabel;
  }
  if (open) resizeInput();
}
function atEnd() {
  if (!$("composer").hidden && !replyMode) revealReply("end");
}
function leaveEnd() {
  // A document has no toggle for the reply, so one opened by a choice folds away too once emptied.
  const folds=replyMode==="end" || replyMode==="manual" && !!document.querySelector("#page.doc");
  if (replyMode==="dismissed" || folds && !$("input").value &&
      !$("reply").contains(document.activeElement)) revealReply("");
}
function decision(answer) {
  const box=$("decision"), input=$("input"), form=$("composer");
  const key=answer ? state.thread.id+":"+state.thread.turns.length : "";
  if (decisionKey!==key) {
    decisionKey=key;
    box.replaceChildren();
    if (answer) {
      const row=add(box,"div","decision-heading");
      add(row,"div","",answer.question || "Where do you want to go next?");
      const toggle=button(row,"",()=>{
        if (form.classList.contains("expanded")) revealReply("dismissed");
        else { revealReply("manual"); input.focus({preventScroll:true}); }
      },"write-reply");
      toggle.id="write-reply";
      toggle.setAttribute("aria-controls","reply");
      toggle.append(icon("write"));
      add(toggle,"span");
      toggle.append(icon("down"));
      if (answer.choices.length) {
        const choices=add(box,"div","choices");
        choices.style.setProperty("--choices",Math.min(answer.choices.length,4));
        answer.choices.forEach((value,i)=>{
          const b=button(choices,"",()=>{
            if (input.readOnly) return;
            const {text}=reply();
            const draft=text.trim()?value+"\n"+text:value;
            if (draft.length>input.maxLength) return notice("Shorten your reply before adding this choice.");
            choice=i;
            input.value=draft;
            revealReply("manual");
            input.focus({preventScroll:true});
            input.setSelectionRange(value.length,value.length);
            input.scrollTop=0;
          });
          b.dataset.choice=i;
          b.ariaPressed="false";
          if (answer.reasons?.[i]) hint(b,answer.reasons[i]);
          else b.title=value;
          add(b,"span","choice-key",i<26?String.fromCharCode(65+i):String(i+1));
          add(b,"span","choice-label",value);
          b.append(icon("arrow"));
        });
      }
    }
    input.rows=answer?1:2;
    revealReply(answer && (!answer.choices.length || input.value)?"manual":"");
  }
  input.placeholder=answer?"Reply or take this in a different direction…":"Ask a question…";
  for(const b of document.querySelectorAll("[data-setup]")) {
    const k=b.dataset.setup, value=state.thread.design[k];
    b.replaceChildren(icon(b.dataset.icon),setupName(k));
    if (value.length) add(b,"span","count",k==="rubric"?"✓":value.length);
    else b.append(icon("down"));
  }
  resizeInput();
}
// A rerun the reader wants to discuss goes into the reply, ready to edit or send.
function draftAbout(text, from) {
  const input=$("input");
  const draft=input.value.trim()?input.value.trimEnd()+"\n\n"+text:text;
  if (draft.length>input.maxLength) return notice("Shorten your reply before adding this rerun.");
  // The reply opens over the bottom of the page. The figure asked about comes back into view once it has.
  const source=(from??document.activeElement)?.closest("figure");
  input.value=draft;
  revealReply("manual");
  input.focus({preventScroll:true});
  input.setSelectionRange(draft.length,draft.length);
  if (source) setTimeout(()=>source.scrollIntoView({block:"nearest",behavior:motionOK()?"smooth":"auto"}),460);
}
const motionOK=()=>!matchMedia("(prefers-reduced-motion: reduce)").matches && document.documentElement.dataset.motion!=="reduced";
const nameOf=({id,kind})=>(kind==="lens" ? catalog.lenses[id]?.name : solverNames[id])||id;
const whatRan=(parent,turn)=>account(parent,turn,{add,icon,nameOf});
function details(parent, name) {
  const node=add(parent,"details");
  add(node,"summary","",name);
  return node;
}
function files(parent,answer,index) {
  const items=answer.files?.length?answer.files:state.artifacts?.[index];
  if (!items?.length) return;
  const block=add(parent,"section","files");
  label(block,plural(items.length,"file"));
  for (const {path,content} of items) {
    const row=add(block,"div","file");
    const preview=details(row,path);
    preview.ontoggle=()=>{
      if (preview.open && !preview.querySelector("pre")) add(preview,"pre","",content);
    };
    const save=button(row,"",()=>downloadBlob(path.split("/").pop(),new Blob([content],{type:"text/plain;charset=utf-8"})));
    save.ariaLabel=save.title="Download "+path;
    save.append(icon("download"));
  }
}
function runLabel(turn) {
  // The account of what ran gives the reason, where the turn had any lens or solver to run.
  if (!turn.checks.length) return "No calculation"+(counts(used(turn)) ? "" : " · "+(turn.no_run?.reason||"None recorded"));
  const count=turn.checks.filter(c=>c.response.ok && c.request.operation==="experiment").length;
  return (count?plural(count,"experiment"):plural(turn.checks.length,"check"))+
    (turn.replayed?" · Replay matched checks":turn.replayed===false?" · Incomplete solver check":"")+
    (turn.answer?.derivations?.length?" · Outside work":"");
}
function executionLog(parent, index) {
  const thread=state.thread.id, log=details(parent,"Recent events on this desk");
  log.ontoggle=async()=>{
    if (!log.open) return;
    const text=add(log,"pre","","Loading…");
    log.ontoggle=null;
    try {
      const response=await request(api+"/events");
      if (!response.ok) throw new Error();
      const {events}=await response.json();
      const rows=events.filter(e=>e.thread===thread && e.turn===index+1);
      text.textContent=rows.length?JSON.stringify(rows,null,2):"No local events retained for this turn.";
    } catch {
      text.textContent="Could not read the event log.";
    }
  };
}
const verdicts={supported:"supports it", counterexample:"found a counterexample", inconclusive:"could not decide",
  unavailable:"was not available", error:"could not run", skipped:"skipped it"};
function verdict(check) {
  const who=solverNames[check.solver]||check.solver;
  if (check.details?.says) return who+" · "+check.details.says;
  const at=check.counterexample?.assignments;
  return who+" "+(verdicts[check.status]||check.status)+
    (at?": "+Object.entries(at).map(([k,v])=>k+" = "+v).join(", "):"")+
    (check.counterexample?.value!=null?" gives "+check.counterexample.value:"")+".";
}
// A claim whose solvers each say what they found. Say once what they were asked, with what it rests on and its ranges,
// if it has any, then what each one found. A claim with neither leaves its second line empty.
function told({claim,evidence}) {
  if (!evidence.some(check=>check.details?.says)) return null;
  const {statement,assumptions,domain,units}=claim;
  const spans=Object.entries(domain).map(([key,{low,high,choice}])=>key.replaceAll("_"," ")+" "+number(low)+
    (high>low?" to "+number(high):"")+(ownOf(units,key)?" "+units[key]:"")+(choice?" (a choice)":""));
  return ["“"+statement+".”",[...assumptions.map(line=>line.replace(/[\s.]+$/,"")+"."),
    ...(spans.length?["Ranges: "+spans.join(", ")+"."]:[])].join(" "),
    ...evidence.map(verdict)];
}
// The same lines, each beside the code that a solver ran for it, if an agent wrote any, and the check a line says.
// Each claim's lines, with the context its forms and its thread draw from. source is the turn's check that asked it.
function findings({request,response},source) {
  const asked=(request.document||request).claims||[];
  return claimed(response).map(item=>{
    const spec=asked.find(({id})=>id===item.claim.id)?.parameters;
    const code=spec?.fuller||{};
    const context={claim:item.claim,checks:item.evidence,model:spec?.model??null,source};
    return told(item)?.map((line,i)=>({line,code:code[item.evidence[i-2]?.solver]?.code,check:item.evidence[i-2],context}));
  }).filter(Boolean);
}
// A target is a statement about every setting swept. Say it, then where it holds and where it first fails.
function targetLines(receipt) {
  const {plan:{manifest,displays},result:{targets,surfaces,rows}}=receipt;
  // A miss names the settings that vary. Inputs held at one value are the same everywhere.
  const moving=varied(rows);
  const wants=Object.entries(manifest.targets).flatMap(([display,sides])=>Object.entries(sides)
    .filter(([,v])=>v!=null).map(([side,v])=>display.replaceAll("_"," ")+" "+(side==="min"?"at least ":"at most ")+v+" "+(ownOf(displays,display)||"")));
  const names=manifest.hypotheses && Object.keys(targets.cases).length>1;
  return Object.entries(targets.cases).map(([key,check])=>{
    const surface=surfaces[key];
    const head=(names?key+" · ":"")+"Target "+wants.join(" and ").trim()+": ";
    if (check.status==="supported") return head+"met at all "+surface.count+" settings.";
    if (check.status==="inconclusive") return head+"met at every sampled setting, not proven for the rest.";
    const miss=check.witness, where=Object.entries(miss.controls).filter(([k])=>!moving.length || moving.includes(k))
      .map(([k,v])=>k+" "+number(v)).join(", ");
    return head+"met at "+surface.hits+" of "+surface.count+" settings. Missed at "+where+", where "+
      check.display.replaceAll("_"," ")+" is "+number(miss.value)+" "+(ownOf(displays,check.display)||"")+".";
  });
}
function evidence(parent, turn, index) {
  const {checks,formulation}=turn;
  const record=state.execution[index];
  const block=add(parent,"section","evidence");
  label(block,runLabel(turn));
  if (formulation && formulation.basis!==checks[0]?.purpose) add(block,"p","",formulation.basis);
  if (turn.follow_up) {
    const report=turn.follow_up, prior=state.thread.turns[report.turn-1];
    add(block,"h3","","Reported outcome · Test from turn "+report.turn);
    add(block,"p","",report.quote);
    if (report.check===null) {
      const hypotheses=prior.answer.contrast;
      add(block,"p","",hypotheses.test);
      add(block,"p","",report.outcome==="inconclusive" ? "Neither explanation clearly favored." :
        "Favors the earlier hypothesis · "+hypotheses[report.outcome]);
    } else {
      const before=prior.checks[report.check].response.result.result.worlds;
      const after=checks[0].response.result.result.worlds;
      const {trials}=report, result=trials ? trials.successes+" of "+trials.total+" succeeded" : report.outcome;
      add(block,"p","",report.test.split(":")[1].replaceAll("_"," ")+" · "+before.outcome+" · "+result);
      add(block,"p","","Highest expected success · "+before.decision.best_expected.join(", ")+" → "+
        (after.decision?.best_expected?.join(", ") || "unresolved"));
    }
  }
  const contrast=turn.answer.contrast;
  if (contrast) {
    add(block,"h3","","Competing explanations · Hypotheses");
    add(block,"p","",contrast.explanation);
    add(block,"p","",contrast.alternative);
    add(block,"h3","","How to tell them apart");
    add(block,"p","",contrast.test);
    if (contrast.predictions) {
      add(block,"h3","","Predictions before the test");
      for (const [i,side] of ["explanation","alternative"].entries())
        add(block,"p","","Hypothesis "+(i+1)+" · "+contrast.predictions[side]);
    }
  }
  const outside=turn.answer.derivations;
  if (checks.length) {
    if (!outside?.length) add(block,"p","",outside?"Agent reports no outside calculations.":"Outside calculations were not disclosed.");
    else {
      label(block,"Agent-reported work · Outside replay");
      for (const [index,item] of outside.entries()) {
        const plan=turn.justifications?.[index];
        const refs=item.checks.map(i=>i+1).join(", ");
        const row=add(block,"div","result");
        add(row,"h3","",(item.kind==="comparison"?"Comparison":"External calculation")+(refs?" · Checks "+refs:""));
        if (plan) {
          add(row,"p","","Milfoil option · "+plan.alternative);
          add(row,"p","","Evidence · "+plan.evidence);
          add(row,"p","","Reason · "+plan.reason);
        }
        add(row,"p","",item.method);
        add(row,"p","",item.result);
      }
    }
  }
  for (const [i,{purpose,response,request}] of checks.entries()) {
    const row=add(block,"div","result");
    add(row,"h3","",(i+1)+" · "+purpose);
    const result=response.result, values=result?.result;
    if(!response.ok) add(row,"p","",response.message || "Check did not run");
    else if (values?.rows) {
      const {profile,manifest}=result.plan;
      const models=[manifest.model,...manifest.steps.map(step=>step.model)];
      add(row,"p","",models.map(id=>catalog.lenses[id]?.name||id).join(" → "));
      add(row,"p","",profile.coverage+" coverage · "+values.covered_points+" of "+profile.logical_points+
        " settings · "+plural(values.model_calls,"model call")+" · "+plural(values.rows.length,"retained row"));
      if (values.crossing) {
        const {control,estimate,status,probes}=values.crossing;
        const finding=status==="unreached"?"Target unreached":
          (status==="met_at_start"?"Met at start":"Estimated crossing")+" · "+control+" "+estimate;
        add(row,"p","",finding+" · "+plural(probes,"extra model call"));
      }
      if (values.comparison?.common_hits!=null)
        add(row,"p","",values.comparison.common_hits+" settings met all targets under every hypothesis");
      causalEvidence(result.plan,values,(type,text)=>add(row,type,"",text),
        (title,value)=>add(details(row,title),"pre","",JSON.stringify(value,null,2)));
      const study=values.design;
      if (study && study.decision_basis!=="value_per_cost" && !(values.worlds && study.conflict)) {
        const test=study.next_test, rank=study.ranking.find(r=>r.test===test);
        if (rank) {
          const probe=study.tests[test];
          const rule=probe.law==="bernoulli"?"Bernoulli observation":
            probe.thresholds?"Thresholds "+probe.thresholds.join(", "):"Threshold "+probe.threshold;
          add(row,"p","","Next measurement · "+test+" · "+rule+" · "+rank.expected_bits.toPrecision(4)+
            " expected bits for "+rank.cost+" "+study.cost_unit);
          const again=repeated(study,id=>id);
          if (again) add(row,"p","",again);
          const tied=study.ranking.filter(r=>r.test!==test && r.bits_per_cost===rank.bits_per_cost);
          if (tied.length) add(row,"p","","Equal information per cost · "+
            tied.slice(0,5).map(r=>r.test).join(", ")+(tied.length>5?" …":""));
        } else {
          const zero=study.ranking.length && study.ranking.every(r=>r.expected_bits===0);
          add(row,"p","",study.conflict?"Conflicting observations":
            zero?"No measurement offers positive expected information gain.":"No measurement selected");
        }
      }
      if (!values.evidence) add(row,"p","","Simulation only · No independent solver check in this experiment");
    }
    // Each solver line says what was checked and what the solver found. The record repeats the reading's sentences, so a
    // form drawn here is a copy: it keeps its words to itself while the copy in the reading speaks them.
    for (const claim of claimed(response)) {
      const said=claim.claim?.statement?.replace(/[\s.]+$/,"");
      const shared=told(claim), first=shared?2:0, context={claim:claim.claim,checks:claim.evidence,copy:true};
      const lines=shared||claim.evidence.map(check=>(said?"“"+said+".” ":"")+verdict(check));
      lines.forEach((line,i)=>{
        if (!line) return;
        const sentence=add(row,"p","",line);
        if (i>=first) forms.attach(sentence,claim.evidence[i-first],context);
      });
    }
    const summary=record.checks[i];
    if (summary.source_receipt_ids?.length) {
      const refs=summary.source_receipt_ids.map(id=>1+checks.findIndex(c=>c.receipt_id===id));
      add(row,"p","","Inputs from checks · "+refs.join(", "));
    }
    if (values?.targets) for (const line of targetLines(result)) add(row,"p","",line);
    if (summary.near_targets || summary.near_cutoffs)
      add(row,"p","","Rounding may affect target or cutoff counts. Inspect the numerical boundaries.");
    if (summary.analyses) {
      const analyses=details(row,"Analysis coverage");
      for (const [key,status] of Object.entries(summary.analyses))
        add(analyses,"p","",(key+" · "+status).replaceAll("_"," "));
    }
    const proof=details(row,"Inspect inputs and results");
    add(proof,"pre","",JSON.stringify({request,response},null,2));
  }
  const trace=details(block,"Execution record and receipt IDs");
  add(trace,"pre","",JSON.stringify(record,null,2));
}
function forkButton(parent,index) {
  const fork=button(parent,"Fork here",()=>send("fork",index==null?{}:{layout:{focus:index}}),"link fork");
  const number=(index??state.layout.focus??state.thread.turns.length-1)+1;
  fork.title="Continue in a separate inquiry from turn "+number;
  fork.prepend(icon("fork"));
  fork.disabled=pending();
  return fork;
}
function canvas(parent,turn,index,anchor) {
  const {thread,layout,drawings,sections}=state, answer=turn.answer;
  const past=layout.focus!==null;
  const tools=$("story-tools");
  tools.hidden=false;
  const origin=add(tools,"div","story-origin");
  label(origin,"Turn "+(index+1));
  const nav=add(tools,"div","section-nav");
  nav.role="navigation";
  nav.ariaLabel="Answer sections";
  const actions=add(tools,"div","story-actions");
  button(actions,"How this formed",()=>{ formedFor=thread.id+":"+index; render(state); },"link").append(icon("formed"));
  if (past) button(actions,"Latest",()=>show(null),"link").append(icon("arrow"));
  else button(actions,"View thread",()=>$("path").click(),"link").append(icon("path"));
  forkButton(actions).id="fork";
  const applied=same(answer.proposal,thread.design);
  // A claim's thread is the what-if of its small model. It is pulled, kept, reset and asked about as a figure's rerun is,
  // and a pull settles into the canvas view the same way.
  function pulls(holder,context) {
    const {claim,source}=context, id=claim.id;
    const ours=k=>k.check===source && k.claim===id;
    const at=fixed=>({inspect:{check:source,claim:id,fixed}});
    const shelve=action=>fixed=>send(action,{kept:{turn:index,check:source,claim:id,fixed},layout:at(fixed)});
    // Back at the claim's own world, the thread empties the canvas view if that holds its pull, or will once the views
    // in flight and waiting have gone.
    const settle=fixed=>{
      if (!fixed && !ours(settling.will(state.layout.inspect))) return null;
      return settleView(fixed?at(fixed).inspect:{},drawn);
    };
    const drawn=drawThread({holder,context,forms,add,button,icon,key:"claim-"+index+"-"+source+"-"+String(id).replace(/[^\w-]/g,"_"),
      saved:ours(layout.inspect)?layout.inspect.fixed:null, settle,
      kept:(thread.kept??[]).filter(k=>k.turn===index && ours(k)).map(k=>k.fixed),
      keep:shelve("keep"),unkeep:shelve("unkeep"),
      ask:$("composer").hidden?null:draftAbout});
    if (drawn) claimThreads.push({ours,thread:drawn});
    return drawn;
  }
  function setup(frame) {
    const plan=answer.proposal;
    const section=add(frame,"div","approach");
    for (const [title,values] of [
      ["Lenses",plan.lenses.map(id=>catalog.lenses[id].name)],
      ["Solvers",plan.solvers.map(id=>solverNames[id]||id)],
      ["Conditions",plan.rubric?[plan.rubric]:[]]]) {
      if (!values.length) continue;
      const row=add(section,"div");
      label(row,title);
      add(row,"p","",values.join(" · "));
    }
    const use=!past && !applied && thread.phase==="ready" && Object.values(plan).some(v=>v.length);
    suggestions(section,turn,thread,{add,button,icon,label,solverName:id=>solverNames[id]||id,
      configure:design=>send("configure",{design}),ready:!past && thread.phase==="ready",quiet:use});
    if (use) button(section,"Use this setup",()=>send("configure",{design:plan}),"primary").prepend(icon("check"));
  }

  function illustration(copy,frame,i) {
    const item=answer.elements[i];
    const selected=layout.inspect.element===i?layout.inspect:{};
    const drawn={...drawings[i]};
    delete drawn.rerun;
    let scene=null;
    // A case or point chosen on an explored figure keeps its rerun and the reader's reading.
    const inspect=value=>scene?scene.commit(value):settleView({element:i,...value});
    const make=(extra={})=>{
      const node=figure({...item,...drawn,...extra},turn,selected,inspect,catalog.visuals);
      node.dataset.element=i;
      node.querySelector("figcaption").classList.add("story-alt");
      return node;
    };
    const givens=state.givens?.[i];
    const check=item.kind==="plot" && !drawn.error ? turn.checks[item.check] : null;
    const saved=check?.response.result;
    const several=saved && Object.keys(saved.result.surfaces).length>1;
    if (saved && (givens || several)) {
      const settle=explored=>({inspect:{element:i,index:drawn.index,case:drawn.case,...explored}});
      // Keeping a rerun also keeps the view, so the figure still shows it once the shelf redraws.
      const shelve=action=>fixed=>send(action,{kept:{turn:index,element:i,fixed},layout:settle(scene.explored())});
      scene=stage(frame,make,{saved:{...(selected.fixed && {fixed:selected.fixed}),...(selected.reading && {reading:selected.reading})},
        keep:explored=>settleView(settle(explored).inspect),notes:[drawings[i].figure?.note,...drawings[i].notes??[]]});
      if (givens) {
        rerun({key:thread.id+":"+index+":"+i,stage:scene,givens,drawing:drawings[i],saved,purpose:check.purpose,title:item.title,
          kept:(thread.kept??[]).filter(k=>k.turn===index && k.element===i).map(k=>k.fixed),
          keep:shelve("keep"),unkeep:shelve("unkeep"),
          add,button,icon,ask:$("composer").hidden?null:draftAbout,
          post:async asked=>{
            const res=await request(api+"/rerun",{method:"POST",headers:{"Content-Type":"application/json"},
              body:JSON.stringify({thread:thread.id,turn:index,element:i,...asked})});
            const body=await res.json();
            return res.ok?body:{ok:false,message:body.error};
          }});
      }
      if (several) futures({key:thread.id+":"+index+":"+i,stage:scene,drawing:drawings[i],saved,reading:selected.reading??null,
        compare:sections.some(section=>section.element===i && section.sees),ask:$("composer").hidden?null:draftAbout,add,button,icon});
      scene.paint();
      steady(scene.node());
      return;
    }
    const drawing=make();
    const note=drawing.querySelector(".mf-visual-note");
    if (note) {
      note.dataset.element=i;
      copy.append(note);
    }
    frame.append(drawing);
    steady(drawing);
    const controls=drawing.querySelector(".mf-controls");
    if (controls) {
      controls.dataset.element=i;
      copy.append(controls);
    }
  }
  const built=readAnswer(parent,{turn,answer,sections,add,button,details,runLabel,parts:{
    // The readings say what each lens showed. A turn from before them, or one with an idle solver, says what ran.
    used:holder=>(answer.through?.length || turn.broken?.length) && used(turn).solvers.every(row=>row.ran) ? null : whatRan(holder,turn),
    // A figure's notes and controls go above it.
    figure:(holder,i)=>{
      const copy=add(holder,"div","r-figure-copy");
      add(copy,"span");
      illustration(copy,add(holder,"div","r-figure"),i);
    },
    solvers:turn.checks.flatMap(findings),
    forms,
    thread:pulls,
    record:node=>{ evidence(node,turn,index); executionLog(node,index); },
    setup,
    files:frame=>files(frame,answer,index),
    review:frame=>{ if (past && $("composer").hidden) button(frame,"Return to latest",()=>show(null),"link").append(icon("arrow")); },
    choose:$("composer").hidden?null:k=>$("decision").querySelector(`[data-choice="${k}"]`)?.click(),
    picked:thread.turns[index+1]?.selected || null,
    replaces:past && !$("composer").hidden ? "Turn "+(index+2)+" was cut off before its answer. What you send from here takes its place." : "",
  }});
  reader=story({surface:$("surface"),page:parent,slides:built.slides,nav,sections:built.sections,icon,button,add,
    bottom:atEnd,away:leaveEnd,anchor,onIndex:built.onIndex});
  built.bind(reader);
  const leave=reader.dispose;
  reader.dispose=()=>{ leave(); built.dispose(); };
}

function formedPage(parent,turn,index) {
  const book=state.thread, tools=$("story-tools");
  tools.hidden=false;
  const origin=add(tools,"div","story-origin");
  label(origin,"Turn "+(index+1));
  add(origin,"span","nb-clock");
  add(tools,"div","section-nav");
  const actions=add(tools,"div","story-actions");
  const open=()=>{ formedFor=null; render(state); };
  button(actions,"Open the answer",open,"link nb-open").append(icon("arrow"));
  button(actions,"Cancel turn",()=>send("cancel"),"link nb-cancel").prepend(icon("close"));
  // A turn without its answer, running or cut off, keeps the way back to the last answer there is.
  const before=turn.answer?-1:book.turns.findLastIndex((t,i)=>i<index && t.answer);
  if (before>=0) button(actions,"Back to turn "+(before+1),()=>show(before),"link nb-back");
  // The cut-off question goes back into the reply, its choice still linked, to edit and ask again.
  const edit=()=>{
    const previous=book.turns[index-1]?.answer;
    const kept=previous?.choices.indexOf(turn.selected) ?? -1;
    choice=kept>=0?kept:null;
    $("input").value=[turn.selected,turn.input].filter(Boolean).join("\n");
    rewordFor=book.id+":"+index;
    render(state);
    revealReply("manual");
    $("input").focus({preventScroll:true});
  };
  formed=notebook(parent,{surface:$("surface"),add,button,icon,stages,onOpen:open,onRetry:()=>send("retry"),onEdit:edit,onAccept:()=>send("resume"),
    lensName:id=>catalog.lenses[id]?.name||id, solverName:id=>solverNames[id]||id});
  formedKey=book.id+":"+index;
  formedAt=turn.at;
  formedSteps=[];
  updateFormed(state.progress);
  if (turn.answer || !state.progress) loadSteps();
}
// A finished turn's step times come from this desk's event log, for as long as it keeps them.
async function loadSteps() {
  const key=formedKey, [id,index]=key.split(":");
  try {
    const response=await request(api+"/events");
    if (!response.ok) return;
    const steps=history((await response.json()).events,id,+index);
    if (formed && formedKey===key && steps.length) {
      formedSteps=steps;
      updateFormed(null);
    }
  } catch {}
}
function updateFormed(progress) {
  if (!formed || !state) return;
  const book=state.thread, index=state.layout.focus??book.turns.length-1, turn=book.turns[index];
  if (!turn || formedKey!==book.id+":"+index) return;
  if (progress?.steps) formedSteps=progress.steps;
  formed.update({turn,phase:book.phase,error:book.error,previews:state.previews,progress,steps:formedSteps});
  const tools=$("story-tools"), live=!turn.answer && progress;
  tools.querySelector(".nb-clock").textContent=live?" · "+Math.floor(progress.elapsed/60)+":"+
    String(progress.elapsed%60).padStart(2,"0"):"";
  tools.querySelector(".nb-open").hidden=!turn.answer;
  const cancel=tools.querySelector(".nb-cancel");
  cancel.hidden=!live;
  cancel.disabled=!!progress?.cancelling;
}

function forkLink(step,entry,text,focus) {
  const link=button(step,"",()=>openPath(entry,focus),"fork-link"), name=threadName(entry);
  link.append(icon("fork"));
  const info=add(link,"span");
  add(info,"small","",text);
  add(info,"span","",name);
  link.title=name;
  link.append(icon("arrow"));
  link.disabled=pending();
}

// Linked threads stay separate. Each branch points at its first new turn.
function thread(parent) {
  const {thread:book,library}=state, {origin,turns}=book;
  const source=isFork(book)&&library.find(entry=>entry.id===origin.thread);
  const forks=library.filter(entry=>isFork(entry)&&entry.origin.thread===book.id);
  const heading=add(parent,"div","overline");
  label(heading,plural(turns.length,"turn"));
  const jump=add(heading,"select");
  jump.ariaLabel="Jump to turn";
  jump.add(new Option("Jump to turn",""));
  turns.forEach((turn,i)=>jump.add(new Option((i+1)+" · "+(turn.answer?.title||phaseText[state.thread.phase]),i)));
  jump.onchange=()=>{
    if(jump.value) rail.children[+jump.value].scrollIntoView({block:"start"});
    jump.value="";
  };
  add(parent,"h1","","Thread");
  const rail=add(parent,"div","rail");
  turns.forEach((turn,i)=>{
    const step=add(rail,"article","step");
    const next=turns[i+1], answer=turn.answer;
    const curve=svg("svg",{class:"curve",viewBox:"0 0 90 200",preserveAspectRatio:"none","aria-hidden":true},step);
    const x=i%2 ? 56:26, y=82-x;
    if(next) {
      for (let k=0;k<8;k++) svg("path",{d:"M"+x+" 0C"+x+" "+(100+k*9)+" "+y+" "+(130-k*11)+" "+y+" 200"},curve);
    }
    const marker=svg("svg",{class:"marker",width:90,height:34,"aria-hidden":true},step);
    svg("circle",{cx:x,cy:17,r:next?8:14},marker);
    svg("circle",{cx:x,cy:17,r:3,fill:"currentColor"},marker);
    const time=new Date(turn.at*1000);
    const meta=add(step,"div","overline");
    label(meta,"Turn "+(i+1));
    add(meta,"time","",time.toLocaleString(undefined,{month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"}));
    if (answer) forkButton(meta,i);
    if (origin?.shared_by && i===origin.turn-1) {
      add(step,"div","reference","Shared by @"+origin.shared_by+" · Your fork starts here");
    }
    if (source && i===forkStart(origin,turns.length)) {
      forkLink(step,source,"Parent thread · Turn "+origin.turn,origin.turn-1);
    }
    if(turn.selected) add(step,"div","route",turn.selected).prepend(icon("check"));
    if(turn.inspected) {
      const ref=turn.inspected;
      const at=ref.form ? [ref.item?.label,...Object.entries(ref.settings).map(([k,v])=>k+" "+v),
        ref.progress<100?ref.progress+"%":""].filter(Boolean).join(" · ") :
        ref.node?.name ?? (ref.case!=null ? ref.case+" · "+(ref.rerun ? "rerun" : ref.value+" "+ref.unit)+
          (ref.reading ? " · your reading" : "") : ref.progress+"%");
      add(step,"div","reference",ref.title+" · "+at);
    }
    const shelved=(book.kept??[]).filter(k=>k.turn===i).length;
    if(shelved) add(step,"div","reference kept-count",plural(shelved,"kept rerun")).prepend(icon("keep"));
    if(turn.input) add(step,"p","input",turn.input);
    if(answer) {
      button(step,answer.title,()=>show(next?i:null),"finding").append(icon("arrow"));
      add(step,"p","",answer.insight);
      files(step,answer,i);
      const spec=turn.formulation||turn.design;
      if(spec.rubric||spec.lenses.length||spec.solvers.length||turn.checks.length||answer.contrast) {
        const d=details(step,[counts(used(turn)),runLabel(turn)].filter(Boolean).join(" · "));
        whatRan(d,turn);
        if (spec.rubric) add(d,"p","",spec.rubric);
        evidence(d,turn,i);
      } else add(step,"p","run-note",runLabel(turn));
      if(answer.question) add(step,"div","ask",answer.question);
      if(answer.choices.length) {
        const routes=add(step,"div","routes");
        for(const c of answer.choices) {
          const chosen=next?.selected===c, row=add(routes,"span",chosen?"chosen":"",c);
          row.prepend(icon(chosen?"check":"arrow"));
        }
      }
      for (const child of forks) {
        if (child.origin.turn===i+1) {
          forkLink(step,child,"Open fork · "+plural(child.turns,"turn"));
        }
      }
      if(!next) button(step,"Return to canvas",()=>show(null),"link").append(icon("arrow"));
    } else add(step,"p","muted",phaseText[state.thread.phase]);
    executionLog(step,i);
  });
}

// The board shows every saved inquiry. Its turns open, fork or go on from here.
const boardKey=s=>JSON.stringify([s.library,s.thread.id,s.thread.phase,s.thread.turns.length,s.thread.kept?.length??0]);
async function boardGet(path) {
  const res=await request(api+path);
  const body=await res.json();
  if (!res.ok) throw new Error(body.error);
  return body;
}
function boardPage(parent) {
  boardView=board(parent,{
    load:()=>boardGet("/board"),
    loadTurn:(thread,turn,asked)=>boardGet("/board/turn?"+new URLSearchParams(
      {thread,turn,...(asked.case!=null && {case:asked.case}),...(asked.index!=null && {index:asked.index})})),
    catalog,add,button,icon,
    act:{
      busy:pending,
      current:()=>state.thread.id,
      async open(thread,turn,last,control) {
        arrival=control?{thread,control}:null;
        const layout={page:"current",focus:last?null:turn};
        await (thread===state.thread.id?view(layout):send("open",{thread,layout}));
        arrival=null;
      },
      fork:(thread,turn,choice)=>send("fork",{thread,choice,layout:{focus:turn,inspect:{}}}),
      async carry(thread,choice) {
        if (!canAnswer()) return;
        if (thread!==state.thread.id) await send("open",{thread});
        if (thread===state.thread.id) send("turn",{choice});
      }
    }
  });
}
function journal(parent) {
  const {title,turns,id}=state.thread;
  const entries=[];
  turns.forEach(({answer},i)=>{
    if (answer?.journal) entries.push({i,...answer.journal});
  });
  const heading=add(parent,"div","overline");
  label(heading,plural(entries.length,"remark"));
  if (entries.length) button(heading,"Download memo",()=>{
    const notes=entries.map(({i,principle,remark})=>"Turn "+(i+1)+" · "+principle+"\n"+remark);
    const memo=[title,...notes].join("\n\n")+"\n";
    downloadBlob("milfoil-journal-"+id.slice(0,8)+".txt",new Blob([memo],{type:"text/plain;charset=utf-8"}));
  },"link").prepend(icon("download"));
  add(parent,"h1","","Journal");
  for (const {i,principle,remark} of entries) {
    const entry=add(parent,"article");
    entry.dataset.turn=i;
    const row=add(entry,"div");
    add(row,"h2","",principle);
    const link=button(row,"Turn "+(i+1),()=>show(i===turns.length-1?null:i),"link");
    link.title="Open turn "+(i+1)+" on Canvas";
    link.append(icon("arrow"));
    add(entry,"p","",remark);
  }
  if (!turns.at(-1).answer) add(parent,"p","muted",phaseText[state.thread.phase]);
  else if (!entries.length) add(parent,"p","muted","No remarks were recorded for these turns. New answers will add technical notes here.");
}

let repositoryTimer;
function showRepository(repo) {
  if (state) state.repository=repo;
  repositoryStatus(repo);
}
function repositoryStatus(repo) {
  clearTimeout(repositoryTimer);
  $("repository").hidden=!repo;
  if (!repo) return;
  const link=$("repo-link"), failed=repo.status==="error";
  const status={synced:"Synced",syncing:"Syncing…",error:"Sync failed"}[repo.status];
  if (repo.url?.startsWith("https://github.com/")) link.href=repo.url;
  else link.removeAttribute("href");
  link.title=[repo.name,status,repo.error].filter(Boolean).join(" · ");
  $("repo-name").textContent=repo.name;
  $("repo-status").textContent=status;
  $("retry-sync").hidden=!failed;
  $("retry-sync").title=repo.error||"Retry sync";
  repositoryTimer=setTimeout(refreshRepository,repo.status==="syncing"?3000:15000);
}
async function refreshRepository() {
  const current=state;
  if (!current?.repository || document.hidden) return;
  try {
    const res=await request(api+"/repository");
    if (!res.ok) throw new Error();
    const repo=await res.json();
    // The state keeps what was read, so a later local redraw cannot bring back an older status.
    if (state===current) showRepository(repo);
  } catch {
    if (state===current) repositoryTimer=setTimeout(refreshRepository,15000);
  }
}

const stages={
  turn:"Starting",retry:"Retrying",connecting:"Checking connection",starting:"Starting the model",
  verified:"Model confirmed",working:"Working",reasoning:"Reasoning",searching:"Searching the web",
  fetching:"Reading sources",prepared:"Setup recorded",checking:"Running checks",executed:"Check completed",
  replaying:"Replaying results",replayed:"Results compared",checks_saved:"Checks saved",writing:"Writing the answer",
  received:"Receiving the answer",validating:"Checking the answer",reply_rejected:"Correcting the answer",
  provider_warning:"Provider reported an issue",cancelling:"Cancelling"
};
// The phase line is read out whenever it changes, so it is written only when it says something new: not again after
// every write the page sends, such as each pull that settles.
function phaseLine(text) {
  if ($("phase").textContent!==text) $("phase").textContent=text;
}
function showProgress(progress) {
  if (progress) phaseLine(progress.cancelling?"Cancelling":stages[progress.status]||"Working");
}

function render(next) {
  const old=state;
  state=next;
  const {thread:book,layout:l}=next, {turns,phase}=book;
  const changed=old?.thread.id!==book.id;
  const fresh=changed || old.thread.turns.length!==turns.length;
  const pageChanged=fresh || old.layout.page!==l.page || old.layout.focus!==l.focus;
  const empty=!turns.length, latest=l.focus===null;
  const onBoard=l.page==="board" && next.library.length>0;
  const current=!onBoard && (empty||l.page==="current"), path=!empty&&l.page==="path";
  const index=l.focus??turns.length-1, turn=turns[index];
  const pendingTurn=!turn?.answer && !empty;
  const editable=phase==="ready"||phase==="empty";
  const key=book.id+":"+index;
  if (changed || !current || formedFor!==key) formedFor=null;
  if (current && latest && pendingTurn) formedFor=key;
  const forming=current && formedFor===key;
  const starting=current&&empty;
  const surface=$("surface"), page=$("page");
  document.documentElement.dataset.theme=homing && returned.view?.theme || l.theme;
  document.title=empty?"Milfoil":book.title.slice(0,66)+" · Milfoil";
  const active=next.library.find(entry=>entry.id===book.id);
  $("title").textContent=empty?"New inquiry":(book.origin?originLabel(book.origin)+" · ":"")+threadName(active||book);
  $("title").title=book.title;
  $("current").ariaPressed=current;
  for (const tab of ["path","journal"]) {
    $(tab).ariaPressed=!empty&&l.page===tab;
    $(tab).disabled=empty;
  }
  $("board").ariaPressed=onBoard;
  $("board").disabled=!next.library.length;
  $("new").disabled=pending();
  $("library").ariaExpanded=l.left;
  $("setup").ariaExpanded=l.right;
  $("theme").replaceChildren(icon(l.theme==="dark"?"sun":"moon"));
  $("status").ariaPressed=l.status;
  $("meta").hidden=!l.status;
  $("agent").textContent=next.agent;
  if (!next.progress) phaseLine(phaseText[openPause(turns.at(-1),phase)?"ready":phase]);
  showProgress(next.progress);
  repositoryStatus(next.repository);
  const selected=turn?.formulation||turn?.design||book.design;
  $("summary").textContent=setupSummary(turn,index);
  $("turns").textContent=plural(turns.length,"turn");
  $("open-file").disabled=pending();
  $("download").hidden=empty;
  $("download").href=api+"/file?revision="+encodeURIComponent(next.revision);
  $("download").download="milfoil-"+book.id.slice(0,8)+"-"+turns.length+".milfoil";
  $("finish").hidden=phase!=="finished" && phase!=="ready";
  $("finish").textContent=phase==="finished"?"Resume":"Finish";
  sharing?.update(next);
  if (!old || l.left && !old.layout.left) sharing?.refresh();
  $("left").hidden=!l.left;
  $("right").hidden=!l.right;
  if (!l.right) hideItemTip();
  if (l.left) {
    library();
    if (!old?.layout.left) $("questions").querySelector('[aria-pressed=true]')?.scrollIntoView({block:"nearest"});
  }
  if (l.right) {
    if (!old?.layout.right || changed || !same(old.thread.design,book.design)) design=structuredClone(book.design);
    if (old?.layout.setup!==l.setup || !old.layout.right) $("filter").value="";
    countSetup();
    options();
    for(const input of $("right").querySelectorAll('input[type="checkbox"],textarea,#save,#clear')) input.disabled=!editable;
  }

  if (fresh) {
    if (old && changed) drafts.set(draftKey(old.thread),{text:$("input").value,choice});
    const draft=changed?drafts.get(draftKey(book)):null;
    $("input").value=draft?.text??"";
    choice=draft?.choice??null;
  }
  $("start").hidden=!starting;
  document.querySelector("main").classList.toggle("opening",starting);
  page.hidden=starting;
  const rewording=phase==="interrupted" && pendingTurn && latest && current && rewordFor===key;
  // The last answer before a question cut off reads as the current one: a reply from it takes the cut-off question's place.
  const resumable=phase==="interrupted" && current && !latest && !!turn?.answer && index===turns.length-2 && !turns.at(-1).answer;
  // A paused turn takes a reply in words beside the solver it offers.
  const answering=current && latest && !!openPause(turn,phase);
  $("composer").hidden=!current||!(latest||resumable)||!(editable||rewording||resumable||answering)||forming&&!rewording&&!answering;
  if (!$("composer").hidden) decision(rewording?turns[index-1]?.answer:turn?.answer);
  if (answering) { $("input").placeholder="Or reply in your own words…"; atEnd(); }
  if (starting) {
    $("prompt").textContent="What do you want to find out?";
    $("activity").textContent=book.error;
    animate($("input").value||book.title,selected.lenses.length,false);
  }
  // A running notebook updates in place, so its scroll position and open details survive.
  // A question asked again in other words is a new turn in the same place, so its notebook starts over.
  const keep=forming && formed && formedKey===key && formedAt===turn?.at && !pageChanged;
  // The board stays where the reader left it and redraws its lanes only when the library changes.
  const stay=onBoard && boardView && old.layout.page==="board";
  if (stay && boardKey(old)!==boardKey(next)) boardView.refresh();
  // A claim's pull that this page settled itself is on show already, in its thread and in the claim's forms. Drawing the
  // page again would take what the reader did in every form, close the record and drop the focus, so the page stays.
  // A view still waiting to go belongs to what the page showed when it was asked. The desk clears what is inspected on
  // another inquiry, page or turn, so one asked before the page moved never goes.
  settling.shows([book.id,l.page,l.focus,turns.length].join("\n"));
  const own=!changed && settling.own(old?.layout.inspect,l.inspect);
  // A view of the page's own that the server did not save leaves the page showing it: the page is drawn from the view.
  const lost=settling.lost();
  const redraw=!stay && !keep && (pageChanged || forming!==shownForming || phase!==old.thread.phase || !same(old.layout.inspect,l.inspect) && !own
    || !same(old.thread.design,book.design) || !same(old.thread.kept,book.kept)
    || turn?.checks.length!==old.thread.turns[index]?.checks.length || lost);
  // The canvas view keeps one claim's pull. Another claim's thread that the view no longer keeps goes back to its world,
  // unless the reader has moved it since, or its own pull waits to go.
  if (own && !redraw) settling.others(claimThreads,l.inspect);
  if (keep) {
    updateFormed(next.progress);
    // Without live progress, such as with an attached agent, the log times each step as it lands.
    const was=old.thread.turns[index];
    if (turn.answer && !was?.answer || !next.progress && (!!turn.formulation!==!!was?.formulation
      || turn.checks.length!==was?.checks.length || turn.sources?.length!==was?.sources?.length)) loadSteps();
  }
  if (redraw) {
    // A thread the reader moved that has not settled yet settles now, so its view goes next and is not lost with the
    // thread. Not where the page moves to another inquiry, page or turn: the desk clears what is inspected there.
    if (!pageChanged) for (const {thread} of claimThreads) thread.flush();
    const top=surface.scrollTop;
    const reset=pageChanged || forming!==shownForming || old?.thread.phase!==phase;
    const anchor=!reset && reader ? reader.position() : null;
    reader?.dispose();
    reader=null;
    clearHints();
    boardView?.dispose();
    boardView=null;
    formed=null;
    formedKey="";
    $("story-tools").replaceChildren();
    $("story-tools").hidden=true;
    surface.classList.toggle("reading",current && !starting);
    surface.classList.toggle("boarding",onBoard);
    const control=document.activeElement.dataset.figureControl;
    const selected=document.activeElement.closest("[data-element]")?.dataset.element;
    // A control in a solver's form under a claim gets the focus back in the same form drawn again.
    const formFocus=keepFocus(page);
    // A figure on the full canvas stays there through the redraw.
    const whole=leaveFull();
    disposeFigures();
    claimThreads=[];
    settling.redrawn();
    page.replaceChildren();
    page.className=forming?"notebook":current?"answer":path?"timeline":onBoard?"board-page":"journal";
    if (path) thread(page);
    else if (onBoard) boardPage(page);
    else if (!current) journal(page);
    if (reset) surface.scrollTop=0;
    if (forming) formedPage(page,turn,index);
    else if (!starting && current) canvas(page,turn,index,anchor);
    else if (!reset) surface.scrollTop=top;
    if (!current && !onBoard && pageChanged && !latest) {
      const entry=path?page.querySelector(".rail").children[index]:page.querySelector('[data-turn="'+index+'"]');
      entry?.scrollIntoView({block:"start"});
    }
    // Arriving from the board at a rerun or at the futures puts the reader on its first control.
    if (arrival && current && arrival.thread===book.id) {
      const target=page.querySelector(arrival.control==="futures"?'[data-figure-control="future-next"]':'[data-figure-control^="given-"]');
      arrival=null;
      if (target) requestAnimationFrame(()=>{
        target.scrollIntoView({block:"center"});
        target.focus({preventScroll:true});
      });
    }
    const again=whole!==undefined && current ? page.querySelector('.mf-figure[data-element="'+whole+'"]') : null;
    if (again) enterFull(again,{instant:true});
    if (control && selected!==undefined) {
      const restore=()=>(document.querySelector(".mf-full")??page).querySelector('[data-element="'+selected+'"] [data-figure-control="'+control+'"]')?.focus({preventScroll:true});
      restore();
      requestAnimationFrame(()=>{if(document.activeElement===document.body) restore();});
    }
    formFocus();
  }
  shownForming=forming;
  if (!old || $("notice").textContent.endsWith("Retrying")) notice("");
  document.body.inert=false;
  if (homing) home(next);
}
const kept=["page","focus","left","right","theme"];
// A desk reloads itself for a new version only while nothing is running or being sent, and comes back
// to the same place with the reply as it was. A new server starts on the latest turn, so the view
// the reader had is asked for again before the page is shown.
watch({
  quiet:()=>!writer.busy() && !state?.progress && !["thinking","checking"].includes(state?.thread.phase) && !document.querySelector("dialog[open]"),
  save:()=>({place:reader ? reader.position() : {top:$("surface").scrollTop}, reply:replyMode,
    view:state && {thread:state.thread.id,...Object.fromEntries(kept.map(k=>[k,state.layout[k]]))},
    draft:state && $("input").value ? {key:draftKey(state.thread),text:$("input").value,choice} : null,
    focus:document.activeElement===$("input")})
});
let homing=!!returned, asked=false;
function home(next) {
  const want=returned.view, l=next.layout;
  if (!asked && want?.thread===next.thread.id && kept.some(k=>l[k]!==want[k])) {
    asked=true;
    const {thread,...layout}=want;
    return view(layout);
  }
  homing=false;
  comeBack();
}
async function comeBack() {
  const {place,reply,focus}=returned;
  await document.fonts?.ready;
  if (place?.index!=null) reader?.place(place);
  else if (place?.top!=null) $("surface").scrollTop=place.top;
  if (reply && reply!=="dismissed" && !$("composer").hidden) revealReply(reply);
  if (focus) $("input").focus({preventScroll:true});
  arrived();
}
document.addEventListener("visibilitychange",read);
document.addEventListener("visibilitychange",refreshRepository);
// While a turn runs the desk reads about once a second. At rest, every four seconds is enough,
// and a turn the reader starts is followed from the next tick.
let lastRead=0;
async function poll() {
  if (!state || pending() || state.progress || Date.now()-lastRead>=4000) {
    lastRead=Date.now();
    await read();
  }
  setTimeout(poll,950);
}
poll();
