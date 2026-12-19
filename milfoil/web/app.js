import {svg, caption, axis, name, number, draw, setting, varied} from "./plot.js";

const $ = id => document.getElementById(id);
const all = selector => document.querySelectorAll(selector);
const api = "/api/v1";
const icons = {
  ask:"M9 8a3 3 0 1 1 5 2l-2 2v1m0 3v.2M12 2a10 10 0 1 1 0 20 10 10 0 0 1 0-20",
  canvas:"M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6m4 0 4-6 3 4 3-3",
  data:"M3 4h18v16H3zM3 9h18M3 15h18M9 4v16",
  evidence:"M12 2l8 3v7q0 6-8 10-8-4-8-10V5zM8 12l3 3 5-6",
  open:"M2 19V5h7l3 3h7v3M2 19l3-8h17l-3 8z",
  save:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  theme:"M12 3a9 9 0 1 1 0 18 9 9 0 0 1 0-18M12 3v18m3-17v16m3-14v12",
  status:"M3 4h18v16H3zM3 15h18",
  replay:"M4 11a8 8 0 1 1 1 5M4 4v7h7",
  play:"M6 4l13 8-13 8z", pause:"M8 4v16m8-16v16",
  left:"M2 4h20v16H2zM9 4v16", right:"M2 4h20v16H2zM15 4v16",
  close:"M6 6l12 12M6 18 18 6", peak:"M3 19l6-14 5 11 3-7 4 10M6 5h6"
};
function icon(button,key) {
  button.querySelector("svg")?.remove();
  const node=svg("svg",{width:19,height:19,viewBox:"0 0 24 24","aria-hidden":true});
  svg("path",{d:icons[key]},node);
  button.prepend(node);
  button.title=button.getAttribute("aria-label")||button.textContent;
}
for(const button of all("[data-icon]")) icon(button,button.dataset.icon);
function add(parent,type,text,attrs={}) {
  const node=document.createElement(type);
  if(text!==undefined) node.textContent=text;
  Object.assign(node,attrs);
  parent.append(node);
  return node;
}
function options(id,values,current) {
  const field=$(id);
  field.replaceChildren(...values.map(v=>new Option(id==="display"?name(v):v,v)));
  field.value=current;
}
let sheet, catalog, plot, selected, editing, timer, busy=false, dragging=false;
function flash(text) {
  clearTimeout(timer);
  $("message").textContent=text;
  $("message").hidden=false;
  timer=setTimeout(()=>$("message").hidden=true,5000);
}
function report(error) {
  if(editing) $("editor-error").textContent=error.message;
  else flash(error.message);
}
async function change(data,revision=sheet?.revision) {
  if(!sheet || busy) return false;
  busy=true;
  $("connection").textContent="Updating";
  try {
    // Preserve numeric spelling in uploaded, hashed Python receipts.
    if(typeof data==="string") JSON.parse(data); // Verify exactly one JSON document.
    const body=typeof data==="string" ? '{"revision":'+JSON.stringify(revision)+',"document":'+data+'}' :
      JSON.stringify({...data,revision});
    const response=await fetch(api,{method:"POST",headers:{"Content-Type":"application/json"},body});
    const result=await response.json();
    if(!response.ok) throw new Error(result.error);
    render(result);
    return true;
  } catch(error) {
    report(error);
    if(sheet) render(sheet);
    return false;
  } finally { busy=false; }
}
const view = patch => change({view:patch});
async function sync() {
  if(busy || dragging) return;
  const revision=sheet?.revision;
  try {
    const response=await fetch(api,{headers:revision?{"If-None-Match":'"'+revision+'"'}:{}});
    if(response.status!==304) {
      if(!response.ok) throw new Error("Cannot read the workspace");
      const data=await response.json();
      if(!busy && !dragging && revision===sheet?.revision) render(data);
    }
    if(!busy) $("connection").textContent="Connected";
  } catch { $("connection").textContent="Disconnected"; }
}
function library() {
  const parent=$("lenses"), q=$("filter").value.trim().toLowerCase();
  parent.replaceChildren();
  const load=data=>change({...data,view:{left:false}});
  if(!q) {
    add(parent,"h3","Experiments");
    for(const [title,doc] of Object.entries(catalog.experiments)) {
      add(parent,"button",title).onclick=()=>load({document:doc});
    }
  }
  add(parent,"h3","Phenomena");
  const lenses=Object.entries(catalog.lenses).sort((a,b)=>a[1].number.localeCompare(b[1].number));
  for(const [id,lens] of lenses) {
    if(!(id+" "+lens.number+" "+lens.name).toLowerCase().includes(q)) continue;
    const button=add(parent,"button");
    add(button,"small",lens.number);
    add(button,"span",lens.name);
    button.title=lens.standing.join(" ");
    button.onclick=()=>load({lens:id});
  }
}
function select(index) {
  const {view,figure:{x,y},receipt:{plan,result}}=sheet;
  const row=result.rows[index];
  selected=index;
  plot?.select(index);
  $("value").textContent=number(row.predictions[view.case][y])+" "+plan.displays[y];
  $("position").textContent=x===null ? setting(row,varied(result.rows),plan) : name(x)+"  "+number(axis(row,x))+" "+(plan.inputs[x]||"");
  $("cursor").value=index;
}
function paint() {
  if(!sheet || sheet.view.page!=="canvas") return;
  plot=draw($("plot"),sheet);
  select(selected);
}
new ResizeObserver(paint).observe($("plot"));
function animate() {
  if(!sheet?.view.playing) return;
  if(!dragging) {
    const n=sheet.receipt.result.rows.length;
    const elapsed=Math.max(0,Date.now()/1000-sheet.started);
    const index=(sheet.view.index+Math.floor(elapsed*Math.min(30,n/8)))%n;
    if(index!==selected) select(index);
  }
  requestAnimationFrame(animate);
}
function setup(plan) {
  const doc=plan.manifest;
  $("edit-question").value=doc.question;
  for(const id of ["quick","inputs","controls","targets"]) $(id).replaceChildren();
  function field(parent,title,value,attrs) {
    return add(add($(parent),"label",title),"input",undefined,{...attrs,defaultValue:value});
  }
  Object.entries(doc.fixed).forEach(([key,v],i)=>{
    const title=name(key)+" · "+plan.inputs[key];
    field("inputs",title,v,{type:"number",step:"any",required:true,name:key});
    if(i<3) {
      const input=field("quick",name(key)+"  ",v,{type:"number",step:"any",required:true,title});
      input.after(" "+plan.inputs[key]);
      input.onchange=async()=>{
        if(!input.reportValidity() || !await change({fixed:{[key]:input.valueAsNumber}})) input.value=v;
      };
    }
  });
  for(const [key,values] of Object.entries(doc.controls)) {
    const title=name(key)+" · "+(plan.inputs[key]||"axis");
    if(Array.isArray(values)) {
      field("controls",title,values.join(", "),{name:key,required:true,title:"Comma-separated values"});
    } else {
      add($("controls"),"p",title);
      for(const part of ["start","step","count"]) {
        const input=field("controls",part,values[part],{name:key,required:true});
        input.dataset.part=part;
      }
    }
  }
  for(const key of doc.displays) {
    for(const side of ["min","max"]) {
      const input=field("targets",name(key)+" "+side+" · "+plan.displays[key],doc.targets[key]?.[side]??"",
        {type:"number",step:"any",placeholder:"None",name:key});
      input.dataset.side=side;
    }
  }
  $("solvers").replaceChildren();
  for(const [key,kind] of Object.entries(catalog.solvers)) {
    const native=["lean","calculix"].includes(key);
    add($("solvers"),"p",key+" · "+kind.replaceAll("_"," ")+(native?" · CLI only":""));
  }
  $("domain").textContent=plan.nodes.map(node=>node.domain).join(" ");
}
$("form").onsubmit=event=>{
  event.preventDefault();
  const doc=sheet.receipt.plan.manifest;
  const patch={question:$("edit-question").value, fixed:{}, controls:{}};
  const changed=field=>field.value!==field.defaultValue;
  for(const field of all("#inputs input")) {
    if(changed(field)) patch.fixed[field.name]=field.valueAsNumber;
  }
  for(const field of all("#controls input")) {
    if(!changed(field)) continue;
    const {name:key,value,dataset:{part}}=field;
    if(part) {
      const grid=patch.controls[key]??={...doc.controls[key]};
      grid[part]=part==="count"?Number(value):value.trim();
    } else patch.controls[key]=value.split(",").map(s=>s.trim());
  }
  if([...all("#targets input")].some(changed)) {
    patch.targets={};
    for(const field of all("#targets input")) {
      if(field.value!=="") (patch.targets[field.name]??={})[field.dataset.side]=field.valueAsNumber;
    }
  }
  change(patch);
};
function table(plan,result,view) {
  const parent=$("data");
  parent.replaceChildren();
  add(parent,"h2",plan.manifest.question);
  add(parent,"p",view.case+" · "+result.rows.length+" retained · "+result.omitted_rows+" omitted");
  const table=add(parent,"table"), head=add(add(table,"thead"),"tr");
  const keys=Object.keys(plan.manifest.controls);
  for(const text of ["Row",...keys.map(k=>k+" "+(plan.inputs[k]||"")), ...plan.manifest.displays.map(k=>k+" "+plan.displays[k]),"Weight"]) add(head,"th",text);
  const body=add(table,"tbody");
  for(const row of result.rows) {
    const tr=add(body,"tr");
    if(row.index===view.index) tr.setAttribute("aria-current","true");
    add(add(tr,"td"),"button",row.index+1,{title:"Inspect on canvas"}).onclick=()=>seek(row.index);
    for(const value of [...keys.map(k=>row.controls[k]),...plan.manifest.displays.map(k=>row.predictions[view.case][k]),row.multiplicity]) add(tr,"td",value);
  }
}
function evidence(plan,result,view) {
  const parent=$("evidence");
  parent.replaceChildren();
  add(parent,"h2",plan.manifest.question);
  add(parent,"h3","Scope");
  for(const node of plan.nodes) add(parent,"p",node.model+" · "+node.domain);
  add(parent,"p",plan.profile.coverage+" · "+result.covered_points+" of "+plan.profile.logical_points+" declared points · "+result.model_calls+" model calls");
  const detail=(label,value)=>{
    const item=add(parent,"details");
    add(item,"summary",label);
    add(item,"pre",JSON.stringify(value,null,2));
  };
  if(result.targets) {
    add(parent,"h3","Numerical targets");
    add(parent,"p",result.targets.scope);
    for(const [key,v] of Object.entries(result.targets.cases)) detail(key+" · "+v.status,v);
  }
  const choice=result.worlds?.decision;
  if(choice) {
    add(parent,"h3","Choosing an action · "+result.worlds.basis);
    add(parent,"p",result.worlds.outcome);
    const labels=actions=>actions.map(id=>id.replaceAll("_"," ")).join(", ");
    add(parent,"p",choice.robust.length ?
      "Best or tied in every remaining world · "+labels(choice.robust) :
      "Smallest worst-case regret · "+labels(choice.minimax_regret));
    if(choice.best_expected) {
      add(parent,"p","Highest expected chance of success · "+labels(choice.best_expected));
      add(parent,"p",choice.next_test ?
        "Most decision value per cost · "+labels([result.design.tests[choice.next_test].readout]) :
        "No remaining single test improves the expected choice.");
    }
    if(choice.sensitivity) {
      add(parent,"h3","What could change the choice?");
      const rate=t=>"success rate for "+labels([t.assumption])+" on other occasions "+
        (t.direction==="below"?"falls below ":"rises above ")+number(100*t.boundary)+"%";
      for(const [action,check] of Object.entries(choice.sensitivity)) {
        const first=check.robustness[0], average=check.expected?.[0];
        if(first) add(parent,"p",labels([action])+" loses to "+labels([first.rival])+
          (first.assumption ? " in one scenario if the "+rate(first)+"." : " in an existing world."));
        if(average) add(parent,"p",labels([average.rival])+" beats "+labels([action])+
          " on average if the mean "+rate(average)+", holding world weights fixed.");
      }
      const top=choice.assumption_values?.[0];
      if(top?.value>0) add(parent,"p","Most valuable rates to learn · "+
        labels(choice.assumption_values.filter(v=>v.value===top.value).map(v=>v.assumption))+
        " · "+number(100*top.value)+" percentage points each");
      else if(top) add(parent,"p","Learning any one rate exactly has zero decision value within these worlds.");
    }
    detail("Regret and value of information",choice);
  }
  if(result.design) detail("Measurement design · "+(result.design.next_test||"No test selected"),result.design);
  add(parent,"h3","Independent checks");
  add(parent,"p",result.evidence ?
    "Each solver checks the inputs in its own claim. Review the binding after changing the experiment." :
    "No solver claims in this experiment. Bind a claim in Setup to check it independently.");
  for(const group of Object.values(result.evidence?.profiles||{})) for(const claim of group) {
    add(parent,"p",claim.claim.statement);
    for(const entry of claim.evidence) detail(entry.solver+" · "+entry.status,entry);
  }
  detail("Response surface · "+view.case,result.surfaces[view.case]);
  detail("Compiled plan",plan);
  detail("Complete receipt",sheet.receipt);
}
function render(next) {
  document.body.inert=false;
  const previous=sheet;
  sheet=next;
  const {view:v,receipt:{plan,result,run_id}}=sheet;
  const lens=catalog.lenses[plan.nodes[0].model];
  const changed=previous?.receipt.run_id!==run_id;
  document.documentElement.dataset.theme=v.theme;
  $("connection").textContent="Connected";
  if(previous?.request!==next.request) {
    $("follow").hidden=!next.request;
    $("request").value=next.request;
    $("post").textContent=next.request?"Saved":"Save";
    $("post").disabled=!!next.request;
  }
  $("lens").textContent=lens.number+"  /  "+lens.name;
  for(const b of all("[data-page]")) {
    const active=b.dataset.page===v.page;
    b.setAttribute("aria-pressed",active);
    $(b.dataset.page).hidden=!active;
  }
  for(const b of all("[data-toggle]")) {
    const key=b.dataset.toggle;
    b.setAttribute(b.hasAttribute("aria-controls")?"aria-expanded":"aria-pressed",key==="theme"?v.theme==="light":v[key]);
  }
  $("left").hidden=!v.left;
  $("right").hidden=!v.right;
  document.querySelector("footer").hidden=!v.status;
  options("display",plan.manifest.displays,v.display);
  const cases=Object.keys(result.surfaces);
  $("cases").hidden=cases.length===1;
  options("case",cases,v.case);
  $("question").textContent=plan.manifest.question;
  $("note").textContent=sheet.figure.note;
  caption($("measure"),name(v.display));
  caption($("plate"),"Plate "+lens.number+" / "+plan.nodes[0].model);
  caption($("pens"),"SP1 - SP6");
  $("cursor").max=result.rows.length-1;
  const peak=result.surfaces[v.case].ranges[v.display].max.index;
  $("peak").disabled=peak>=result.rows.length;
  $("peak").onclick=()=>seek(peak);
  $("play").disabled=result.rows.length<2;
  $("play").setAttribute("aria-label",v.playing?"Pause sweep":"Play sweep");
  icon($("play"),v.playing?"pause":"play");
  selected=v.index;
  if(v.playing && !previous?.view.playing) requestAnimationFrame(animate);
  if(changed) setup(plan);
  if(v.page==="canvas") paint();
  if(v.page==="data") table(plan,result,v);
  if(v.page==="evidence") evidence(plan,result,v);
  $("coverage").textContent=plan.profile.coverage+" · "+result.covered_points.toLocaleString()+" settings";
  $("count").textContent=result.model_calls.toLocaleString()+" model calls · "+result.omitted_rows+" rows omitted";
  $("identity").textContent="run "+run_id.slice(7,19);
  $("identity").title=run_id;
  $("version").textContent="Milfoil "+catalog.version;
}
const seek=index=>view({index,playing:false,page:"canvas"});
$("cursor").oninput=()=>{ dragging=true; select($("cursor").valueAsNumber); };
$("cursor").onchange=()=>{ dragging=false; seek(selected); };
const pick=event=>select(plot.nearest(event.clientX-$("plot").getBoundingClientRect().left));
$("plot").onpointerdown=event=>{
  dragging=true;
  $("plot").setPointerCapture(event.pointerId);
  $("plot").pickedCase=event.target.dataset.case;
  pick(event);
};
$("plot").onpointermove=event=>{ if(dragging && $("plot").hasPointerCapture(event.pointerId)) pick(event); };
$("plot").onlostpointercapture=()=>{
  dragging=false;
  view({index:selected,playing:false,case:$("plot").pickedCase??sheet.view.case});
};
$("play").onclick=()=>view({index:selected,playing:!sheet.view.playing});
$("ask").onclick=()=>{
  $("follow").hidden=false;
  $("request").focus();
};
$("request").oninput=()=>{
  $("post").textContent="Save";
  $("post").disabled=false;
};
$("follow").onsubmit=event=>{
  event.preventDefault();
  change({request:$("request").value.trim()});
};
$("clear").onclick=async()=>{
  if(!sheet.request || await change({request:""})) {
    $("follow").hidden=true;
    $("request").value="";
  }
};
$("filter").oninput=library;
for(const b of all("[data-page]")) b.onclick=()=>view({page:b.dataset.page,playing:false,index:selected});
for(const b of all("[data-toggle]")) b.onclick=()=>{
  const key=b.dataset.toggle;
  const patch={[key]:key==="theme"?(sheet.view.theme==="dark"?"light":"dark"):!sheet.view[key]};
  if(matchMedia("(max-width:1000px)").matches && ["left","right"].includes(key)) patch[key==="left"?"right":"left"]=false;
  view(patch);
};
for(const key of ["case","display"]) $(key).onchange=()=>view({[key]:$(key).value});
$("replay").onclick=async()=>{ if(await change({replay:true})) flash("Replay verified · "+sheet.receipt.run_id.slice(7,19)); };
$("open").onclick=()=>$("file").click();
$("file").onchange=async()=>{
  const file=$("file").files[0];
  if(file) await change(await file.text());
  $("file").value="";
};
const dialog=document.querySelector("dialog");
dialog.querySelector("button").onclick=()=>dialog.close();
dialog.onclose=()=>{ editing=null; };
for(const key of ["manifest","scene"]) $(key).onclick=async()=>{
  try {
    const revision=sheet.revision;
    const source=key==="manifest" ? await fetch(api+"/manifest") : null;
    if(source && source.headers.get("ETag")!=='"'+revision+'"') throw new Error("Sheet changed. Open the editor again.");
    $("editor").value=source ? await source.text() : JSON.stringify(sheet.scene,null,2);
    editing={key,revision};
    $("source-name").textContent=key==="manifest"?"Experiment manifest":"Drawing and narrative";
    $("editor-error").textContent="";
    dialog.showModal();
  } catch(error) { report(error); }
};
$("source").onsubmit=async event=>{
  event.preventDefault();
  try {
    const data=$("editor").value;
    if(await change(editing.key==="manifest"?data:{scene:JSON.parse(data)},editing.revision)) dialog.close();
  } catch(error) { report(error); }
};
document.addEventListener("keydown",event=>{
  if(event.key==="Escape" && !editing && (sheet.view.left || sheet.view.right)) view({left:false,right:false});
});
document.body.inert=true;
try {
  catalog=await (await fetch(api+"/catalog")).json();
  library();
  await sync();
  setInterval(sync,650);
} catch(error) { report(error); }
