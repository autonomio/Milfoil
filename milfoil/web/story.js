import {svg} from "./plot.js";

// Sections stay in the document flow. Scroll position drives the type, figure
// and background at different speeds, without taking over wheel or touch input.
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const motion = () => !reduced.matches && document.documentElement.dataset.motion!=="reduced";
const pad = n => String(n).padStart(2,"0");

// A quiet continuation of the opening canvas's orbital lines, below the copy.
function currents(slide,i) {
  const field=svg("svg",{viewBox:"0 0 680 168",preserveAspectRatio:"none",class:"story-lines","aria-hidden":true},slide);
  const bend=26*Math.cos(i*1.72);
  for (let j=0;j<23;j++) {
    const t=j/22;
    const d=`M-12 ${16+t*123} C138 ${280-t*260},287 ${-36+t*341+bend},690 ${186+t*64}`;
    svg("path",{d,opacity:j===9?.95:.33+.32*t},field);
  }
}

export function story({surface, page, nav, sections, icon, button, add, bottom, away, anchor, paged=true, onIndex}) {
  const slides = [...page.children].filter(node => node.classList.contains("story-section"));
  slides.forEach(currents);
  if (!anchor) slides[0].classList.add("arrive");
  const abort = new AbortController();
  const {signal} = abort;
  let index = 0, request = 0, height = 0, end = false, pointer = null;
  let tops = [];
  const previous = button(nav,"",()=>jump(index-1),"section-prev");
  previous.append(icon("up"));
  previous.ariaLabel="Previous section";
  const current = add(nav,"span","section-number");
  const track = add(nav,"div","section-track");
  const steps = sections.map((entry,i)=>{
    const step = button(track,"",()=>jump(i));
    step.ariaLabel=step.title=pad(i+1)+" · "+entry.title;
    step.setAttribute("aria-controls",slides[i].id);
    add(step,"span");
    return step;
  });
  add(nav,"span","section-count",pad(slides.length));
  const next = button(nav,"",()=>jump(index+1),"section-next");
  next.append(icon("up"));
  next.ariaLabel="Next section";
  nav.hidden=slides.length<2;

  function jump(i) {
    if (i<0 || i>=slides.length) return;
    surface.scrollTo({top:slides[i].offsetTop,behavior:motion()?"smooth":"instant"});
  }
  function restore(point) {
    if (!point) return;
    const slide=slides[point.index];
    if (slide) surface.scrollTop=slide.offsetTop+Math.min(point.offset,Math.max(0,slide.offsetHeight-1));
  }
  function position() {
    return {index,offset:surface.scrollTop-slides[index].offsetTop};
  }
  function update() {
    request=0;
    const y=surface.scrollTop, h=surface.clientHeight;
    if (!h || !tops.length) return;
    let active=0;
    for (let i=1;i<tops.length;i++) if (tops[i]<=y+h*.5) active=i;
    if (index!==active || !current.textContent) {
      index=active;
      current.textContent=pad(index+1);
      previous.disabled=index===0;
      next.disabled=index===slides.length-1;
      previous.title=sections[index-1]?.title || "";
      next.title=sections[index+1]?.title || "";
      steps.forEach((step,i)=>{
        if (i===index) step.setAttribute("aria-current","step");
        else step.removeAttribute("aria-current");
        step.classList.toggle("passed",i<index);
      });
      onIndex?.(index);
    }
    const animate=motion();
    for (let i=0;i<slides.length;i++) {
      const top=tops[i]-y, bottom=(tops[i+1]??page.offsetHeight)-y;
      if (top>h+4 || bottom< -4) continue;
      const distance=top>0 ? top : Math.min(0,bottom-h);
      const offset=animate ? Math.min(h,Math.max(-h,distance)) : 0;
      slides[i].style.setProperty("--drift",offset.toFixed(2)+"px");
      slides[i].style.setProperty("--clarity",String(1-.55*Math.pow(Math.abs(offset/h),2)));
    }
    // The editor can resize in one frame with reduced motion. Wait for measure()
    // to re-anchor the last section before interpreting that change as scrolling.
    if (h!==height) return;
    const remaining=surface.scrollHeight-y-h;
    if (remaining<=2 && y>2 && !end) {
      end=true;
      bottom();
    } else if (remaining>h*.55 && end) {
      end=false;
      away();
    }
  }
  function schedule() {
    if (!request) request=requestAnimationFrame(update);
  }
  function measure() {
    const y=surface.scrollTop;
    const offsets=slides.map(s=>s.offsetTop);
    if (height && height!==surface.clientHeight && end) {
      surface.scrollTop=surface.scrollHeight;
    } else if (height && tops[index]!==offsets[index]) {
      surface.scrollTop=y+offsets[index]-tops[index];
    }
    height=surface.clientHeight;
    tops=offsets;
    schedule();
  }
  const observer=new ResizeObserver(measure);
  observer.observe(surface);
  for (const slide of slides) observer.observe(slide);
  const preference=new MutationObserver(schedule);
  preference.observe(document.documentElement,{attributes:true,attributeFilter:["data-motion"]});
  reduced.addEventListener("change",schedule,{signal});
  surface.addEventListener("scroll",schedule,{passive:true,signal});
  // A one-screen conclusion has no native scroll event. A deliberate gesture
  // past its end should still reveal the editor, without focusing the keyboard.
  function advance() {
    if (surface.scrollTop+surface.clientHeight>=surface.scrollHeight-2 && !end) {
      end=true;
      bottom();
    }
  }
  surface.addEventListener("wheel",e=>{
    if (e.deltaY>0 && !e.ctrlKey && !e.target.closest("pre,select")) advance();
  },{passive:true,signal});
  surface.addEventListener("touchstart",e=>{pointer=e.touches[0].clientY;},{passive:true,signal});
  surface.addEventListener("touchend",e=>{
    if (pointer!==null && pointer-e.changedTouches[0].clientY>30 && !e.target.closest("pre,input")) advance();
    pointer=null;
  },{passive:true,signal});
  document.addEventListener("keydown",e=>{
    if (!paged || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey ||
        document.querySelector("dialog[open]") || e.target.closest("form,aside,button,a,input,select,textarea,summary,pre,[contenteditable]")) return;
    if (e.key==="End") {
      surface.scrollTop=surface.scrollHeight;
      advance();
    } else if (e.key==="Home") jump(0);
    else if (["PageDown","ArrowDown","PageUp","ArrowUp"].includes(e.key)) {
      const step=e.key.endsWith("Down") ? 1 : -1;
      const h=surface.clientHeight;
      const top=slides[index].offsetTop-surface.scrollTop;
      if (step>0 && top+slides[index].offsetHeight>h+2 || step<0 && top< -2) {
        surface.scrollBy({top:step*h*.82,behavior:motion()?"smooth":"instant"});
      } else if (step>0 && index===slides.length-1) advance();
      else jump(index+step);
    } else return;
    e.preventDefault();
  },{signal});
  measure();
  restore(anchor);
  cancelAnimationFrame(request);
  update();
  return {jump,position,dispose(){
    observer.disconnect();
    preference.disconnect();
    abort.abort();
    cancelAnimationFrame(request);
  }};
}
