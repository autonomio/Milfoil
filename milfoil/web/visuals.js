import {svg} from "./plot.js";
import {number, reading} from "./visual-kit.js";
import {renderData} from "./visual-data.js";
import {renderDiagrams} from "./visual-diagrams.js";
import {controlLabel, controlRange, renderLab} from "./visual-lab.js";

const renderers={data:renderData,diagram:renderDiagrams,model:renderLab};
const basis={conceptual:"Conceptual diagram",illustrative:"Illustration",reported:"Reported data",derived:"Derived values"};

function add(parent,tag,cls="",text="") {
  const node=document.createElement(tag);
  node.className=cls;
  node.textContent=text;
  parent.append(node);
  return node;
}

// The SVG is a projection. Committed settings travel through the same view API
// as map selections, so a saved file, another tab and the next reply agree.
export function visual(root,element,selection,inspect,info) {
  const {items,form}=element;
  let selected=selection.selected??0, progress=selection.progress??100;
  const parameters=[...(selection.parameters??element.parameters)];
  const chart=svg("svg",{class:"mf-visual",role:"img","aria-label":element.title},root);
  // A stamped figure names its basis once, in the stamp. Elsewhere the note does.
  const note=add(root,"div","mf-visual-note");
  if (!root.dataset.basis) add(note,"span","",info.group==="model"?"Illustrative model":basis[element.basis]);
  note.append(element.description);
  let frame=0, stop=()=>{}, selector, data, detail, result, slider, position, locate=null, drawnWidth=0;
  const controls=[];
  const save=()=>inspect({selected,progress,parameters:[...parameters]});
  // Focus follows the selection into the redrawn figure before it is saved,
  // so a page that redraws on save finds the same control to return to.
  function select(index) {
    stop();
    const focused=chart.contains(document.activeElement);
    selected=index;
    paint();
    if (focused) chart.querySelector('[data-figure-control="item-'+index+'"]')?.focus({preventScroll:true});
    save();
  }
  function paint() {
    if (!root.isConnected || !root.clientWidth) return;
    const width=Math.max(260,Math.floor(root.clientWidth));
    // A redraw keeps the reader's place: the focused control is focused again.
    const control=chart.contains(document.activeElement)?document.activeElement.dataset?.figureControl:undefined;
    chart.replaceChildren();
    function height(h) {
      chart.setAttribute("viewBox","0 0 "+width+" "+h);
      chart.setAttribute("height",String(h));
    }
    const surface=root.closest("#surface.reading");
    // Reserve room for the legend, playback and caption before sizing the axes.
    const available=surface && surface.clientWidth>=920
      ? Math.floor(surface.clientHeight*.89)-root.offsetHeight+chart.clientHeight : undefined;
    const drawn=renderers[info.group]({chart,width,height,available,element,selected,select,progress,parameters});
    // A figure with items to inspect is a group of buttons, not one image.
    chart.setAttribute("role",chart.querySelector(".mf-item")?"group":"img");
    locate=drawn?.locate??null;
    drawnWidth=width;
    chart.style.touchAction=locate?"pan-y":"";
    if (control) chart.querySelector('[data-figure-control="'+control+'"]')?.focus({preventScroll:true});
    if (selector) selector.value=String(selected);
    if (data) {
      const row=items[selected];
      const column=form==="line"?Math.round(progress*(row.values.length-1)/100):undefined;
      data.textContent=drawn?.readout??reading(element,selected,column);
      detail.textContent=row.detail;
    }
    // A model reads out what it computes where other figures read an item.
    if (result) {
      result.name.textContent=drawn.name;
      result.value.textContent=drawn.value;
      chart.setAttribute("aria-label",element.title+". "+drawn.name+" "+drawn.value);
    }
    if (slider) {
      slider.value=progress;
      position.textContent=progress+"%";
    }
    controls.forEach(({input,output},i)=>{
      input.value=parameters[i];
      output.textContent=number(parameters[i]);
    });
  }
  // Pointing along a trace moves its cursor, the same setting playback moves.
  let pressed=null, dragged=false;
  function scrub(event) {
    const box=chart.getBoundingClientRect();
    if (!locate || !box.width) return;
    stop();
    const next=locate((event.clientX-box.left)*drawnWidth/box.width);
    if (next!==progress) {progress=next;paint();}
  }
  chart.addEventListener("pointerdown",event=>{
    if (locate && !event.button) {pressed=event.pointerId;dragged=false;}
  });
  chart.addEventListener("pointermove",event=>{
    if (pressed!==event.pointerId) return;
    dragged=true;
    scrub(event);
  });
  const lift=event=>{
    if (pressed!==event.pointerId) return;
    pressed=null;
    if (dragged) save();
  };
  chart.addEventListener("pointerup",lift);
  chart.addEventListener("pointercancel",lift);
  chart.addEventListener("click",event=>{
    if (!locate || dragged) return;
    scrub(event);
    save();
  });
  if (items.length) {
    const row=add(root,"div","mf-values");
    selector=add(row,"select");
    selector.setAttribute("aria-label","Inspect "+element.title);
    selector.dataset.figureControl="item";
    items.forEach((item,i)=>selector.add(new Option(item.label,i)));
    selector.onchange=()=>select(Number(selector.value));
    if (items.length===1) {
      selector.hidden=true;
      add(row,"span","",items[0].label);
    }
    data=add(row,"output");
    detail=add(root,"p","mf-detail-text");
  } else if (info.group==="model") {
    const row=add(root,"div","mf-values");
    result={name:add(row,"span"),value:add(row,"output")};
  }
  if (info.motion) {
    const row=add(root,"div","mf-timeline");
    const play=add(row,"button","","Play");
    play.dataset.figureControl="play";
    slider=add(row,"input");
    Object.assign(slider,{type:"range",min:0,max:100,step:1});
    slider.dataset.figureControl="frame";
    slider.setAttribute("aria-label","Inspect frame");
    position=add(row,"span");
    stop=()=>{
      cancelAnimationFrame(frame);
      frame=0;
      play.textContent="Play";
    };
    slider.oninput=()=>{stop();progress=slider.valueAsNumber;paint();};
    slider.onchange=save;
    play.onclick=()=>{
      if (frame) {stop();save();return;}
      if (progress>=100) progress=0;
      const start=performance.now()-progress*60;
      play.textContent="Pause";
      const tick=time=>{
        if (!root.isConnected) return;
        const next=Math.max(0,Math.min(100,Math.round((time-start)/60)));
        if (next!==progress) {progress=next;paint();}
        if (progress<100) frame=requestAnimationFrame(tick);
        else {stop();save();}
      };
      frame=requestAnimationFrame(tick);
    };
  }
  if (parameters.length) {
    const panel=add(root,"div","mf-controls");
    // Each slider is named in the answer's units and spans its neighbourhood.
    info.controls.forEach((control,i)=>{
      const row=add(panel,"label"), label=controlLabel(element,control.label);
      add(row,"span","",label);
      const input=add(row,"input");
      Object.assign(input,{type:"range",...controlRange(control,element.parameters[i],parameters[i])});
      input.dataset.figureControl="parameter-"+i;
      input.setAttribute("aria-label",label);
      const output=add(row,"output");
      input.oninput=()=>{stop();parameters[i]=input.valueAsNumber;paint();};
      input.onchange=save;
      controls.push({input,output});
    });
    const reset=add(panel,"button","link","Reset to answer");
    reset.dataset.figureControl="reset";
    reset.onclick=()=>{
      stop();
      progress=100;
      selected=0;
      parameters.splice(0,parameters.length,...element.parameters);
      paint();
      save();
    };
  }
  let lastWidth=0, lastHeight=0;
  const observer=new ResizeObserver(()=>{
    const height=root.closest("#surface.reading")?.clientHeight;
    if (lastWidth!==root.clientWidth || height!==lastHeight) {
      lastWidth=root.clientWidth;
      lastHeight=height;
      paint();
    }
  });
  observer.observe(root);
  document.fonts.ready.then(()=>{
    if (!root.isConnected) return;
    const surface=root.closest("#surface.reading");
    if (surface && info.group!=="diagram") observer.observe(surface);
    paint();
  });
  return {disconnect(){observer.disconnect();stop();}};
}
