// Sections stay in the document flow. Scroll position marks the section being read,
// without taking over wheel or touch input.
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const motion = () => !reduced.matches && document.documentElement.dataset.motion!=="reduced";
const pad = n => String(n).padStart(2,"0");

export function story({surface, page, slides=[...page.children], nav, sections, icon, button, add, bottom, away, anchor,
  onIndex}) {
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
  measure();
  restore(anchor);
  cancelAnimationFrame(request);
  update();
  return {jump,position,place:restore,dispose(){
    observer.disconnect();
    abort.abort();
    cancelAnimationFrame(request);
  }};
}
