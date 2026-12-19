// The answer as a document to read. Each layout opens with the answer's own picture,
// reads every figure with the passages it belongs to and keeps the rest of the
// calculations under "How we know".
import {RATE} from "./visual-kit.js";

export const readings=[["guide","Guide"],["columns","Side by side"],["essay","Essay"]];

// A section title "Label · Title" carries its group in the label.
export function eyebrow(title) {
  const at=title.indexOf(" · ");
  return at>0 && at<32 ? [title.slice(0,at),title.slice(at+3)] : ["",title];
}
const fold=text=>text.toLowerCase().replace(/[–—]/g,"-").replace(/\s+/g," ").trim();
// "Next 1–4 weeks" and "1–4 weeks" name the same group.
const near=(a,b)=>!!a && !!b && (a.includes(b) || b.includes(a));
const group=title=>fold(eyebrow(title??"")[0]);
const motion=()=>!matchMedia("(prefers-reduced-motion: reduce)").matches && document.documentElement.dataset.motion!=="reduced";

// A pause over an option shows why it is offered. Half a second keeps a passing pointer quiet.
export function hint(target, text) {
  if (!text) return;
  target.setAttribute("aria-description",text);
  let timer=0;
  const show=()=>{
    clearHints();
    if (!target.isConnected) return;
    const tip=document.createElement("div");
    tip.className="r-hint";
    tip.role="tooltip";
    tip.textContent=text;
    document.body.append(tip);
    // Beside the option where there is room, so it covers no other option, otherwise under or over it.
    const box=target.getBoundingClientRect(), width=Math.min(360,innerWidth-24);
    tip.style.width=width+"px";
    const high=tip.offsetHeight;
    if (box.right+16+width<=innerWidth-12) {
      tip.style.left=box.right+16+"px";
      tip.style.top=Math.max(8,Math.min(innerHeight-high-8,box.top+box.height/2-high/2))+"px";
      return;
    }
    tip.style.left=Math.max(12,Math.min(box.left,innerWidth-width-12))+"px";
    const below=box.bottom+10+high<=innerHeight-8;
    tip.style.top=(below?box.bottom+10:Math.max(8,box.top-10-high))+"px";
  };
  const wait=()=>{ clearTimeout(timer); timer=setTimeout(show,500); };
  const hide=()=>{ clearTimeout(timer); clearHints(); };
  target.addEventListener("pointerenter",e=>{ if (e.pointerType==="mouse") wait(); });
  target.addEventListener("pointerleave",hide);
  target.addEventListener("focus",()=>{ if (target.matches(":focus-visible")) wait(); });
  target.addEventListener("blur",hide);
  target.addEventListener("click",hide);
}
export function clearHints() {
  for (const tip of document.querySelectorAll(".r-hint")) tip.remove();
}
addEventListener("scroll",clearHints,{capture:true,passive:true});

// A figure plays its entrance as the reader reaches it, and one that moves plays once.
function enliven(page) {
  if (!motion()) return null;
  const watch=new IntersectionObserver(entries=>{
    for (const entry of entries) if (entry.isIntersecting) {
      watch.unobserve(entry.target);
      play(entry.target);
    }
  },{threshold:.55});
  for (const figure of page.querySelectorAll(".r-figure .mf-figure")) watch.observe(figure);
  return watch;
}
function play(figure) {
  const ink=figure.querySelector("g.mf-enter");
  if (ink) {
    ink.classList.remove("mf-enter");
    ink.getBoundingClientRect();
    ink.classList.add("mf-enter");
  }
  const slider=figure.querySelector(".mf-timeline input[type=range]");
  if (!slider || slider.valueAsNumber!==0) return;
  // The reader's own hand on the timeline ends the playing.
  let held=false;
  const hold=()=>{ held=true; };
  slider.parentElement.addEventListener("pointerdown",hold,{once:true});
  slider.parentElement.addEventListener("keydown",hold,{once:true});
  const start=performance.now()+(ink?420:0);
  const step=now=>{
    if (held || !slider.isConnected) return;
    const at=Math.max(0,Math.min(100,Math.floor((now-start)/1000*RATE)));
    if (at!==slider.valueAsNumber) {
      slider.value=at;
      slider.dispatchEvent(new Event("input"));
    }
    if (at<100) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// The picture the agent drew of its answer: a goal, the branches under it and the options under each.
function picture(answer) {
  const at=answer.elements.findIndex(e=>e.kind==="visual" && e.form==="tree" && e.items?.length>2);
  if (at<0) return null;
  const items=answer.elements[at].items;
  const root=items.findIndex(item=>!item.links?.length);
  if (root<0) return null;
  const under=i=>items.flatMap((item,j)=>item.links?.includes(i)?[j]:[]);
  const branches=under(root).map(j=>({label:items[j].label,detail:items[j].detail,options:under(j).map(k=>{
    const [tag,name]=eyebrow(items[k].label);
    return {tag,name,detail:items[k].detail};
  })}));
  if (!branches.length) return null;
  return {element:at,description:answer.elements[at].description,goal:items[root],branches};
}

// Text sections keep their order. A label starts a chapter, and the sections after it belong to it.
// A figure titled with a chapter's label is read in that chapter wherever the agent put it: before
// its passages it opens the chapter, after them it closes it. Any other figure stays among the text.
function chapters(order, labels) {
  const list=[], later=[];
  let current=null;
  order.forEach((section,i)=>{
    if (i===0 || section.kind!=="text" && section.element==null) return;
    const told=section.kind==="text", key=group(section.title);
    if (!told && labels.some(label=>near(label,key))) { later.push([i,key]); return; }
    if (!current || told && key && key!==fold(current.label)) list.push(current={label:told?eyebrow(section.title)[0]:"",sections:[]});
    current.sections.push(i);
  });
  for (const [i,key] of later) {
    const home=list.find(chapter=>near(fold(chapter.label),key));
    if (!home) continue;
    const at=home.sections.findIndex(j=>j>i);
    home.sections.splice(at<0?home.sections.length:at,0,i);
  }
  return list;
}

// The lead carries the answer's picture. A calculation titled with a chapter's label is part of that
// chapter's story. The others move to the evidence, where they support a finding.
function arrange(sections, answer, hero, labels) {
  const order=[], plots=[];
  const place=i=>{
    const item=answer.elements[i];
    if (i===hero) return;
    if (item.kind==="plot" && !labels.some(label=>near(label,group(item.title)))) plots.push(i);
    else order.push({kind:item.kind,title:item.title,element:i});
  };
  for (const section of sections) {
    if (section.kind==="lead") {
      order.push({...section,element:null});
      if (section.element!=null) place(section.element);
    } else if (section.element!=null) place(section.element);
    else order.push(section.kind==="evidence"?{...section,plots}:section);
  }
  return order;
}

const sources=/\s*(.*?)[\s,.;:]*(https?:\/\/\S+?)[.)]?(?=\s|$)/gs;
// A paragraph made only of "Reference. URL" entries is the sources of the paragraph before it.
function citations(para) {
  if (para.length>900 || !/https?:\/\/\S+[.)]?$/.test(para)) return null;
  const found=[...para.matchAll(sources)];
  if (!found.length || found.map(m=>m[0]).join("").trim()!==para || found.some(m=>m[1].length>220)) return null;
  return found.map(([,label,url])=>({label,url}));
}
const shortUrl=url=>url.replace(/^https?:\/\/(www\.)?/,"").replace(/^(.{44}).+$/,"$1…");

export function reading(page, {mode, turn, answer, sections, add, button, details, runLabel, parts}) {
  page.classList.add("doc");
  const pic=picture(answer);
  const labels=[...new Set(answer.elements.filter(e=>e.kind==="text").map(e=>group(e.title)).filter(Boolean))];
  const order=arrange(sections, answer, pic?.element, labels);
  // On slides the latest answer's decision is in the composer. A document always carries it at its end.
  if (!order.some(s=>s.kind==="review") && (answer.question || answer.choices.length)) {
    order.push({kind:"review",title:"Your next step"});
  }
  const parts_=chapters(order, labels);
  for (const chapter of parts_) {
    const key=fold(chapter.label);
    chapter.branch=key && pic?.branches.find(b=>{
      const name=fold(b.label);
      return name.includes(key) || key.includes(name);
    }) || null;
    if (chapter.branch) chapter.branch.chapter=chapter;
  }
  // Without a drawn picture, the chapters themselves are the branches.
  const branches=pic?.branches ?? (parts_.filter(c=>c.label).length>1 ?
    parts_.filter(c=>c.label).map(c=>(c.branch={label:c.label,detail:"",options:[],chapter:c})) : []);
  const at=kind=>order.findIndex(s=>s.kind===kind);
  const proof=at("evidence"), next=at("review");
  const slides=[];
  let reader=null;
  const jump=i=>reader?.jump(i);
  let note=0;

  function section(holder, i) {
    const {kind}=order[i];
    const slide=add(holder,"section","story-section");
    slide.id="section-"+(i+1);
    slide.dataset.kind=kind;
    slides[i]=slide;
    return slide;
  }
  function moves(parent, branch, cls) {
    if (!branch.options.length) return;
    const list=add(parent,"dl",cls);
    branch.options.forEach((option,k)=>{
      const row=add(list,"div","r-move"+(k===0?" first":""));
      add(row,"dt","",option.tag);
      const what=add(row,"dd");
      add(what,"strong","",option.name);
      if (option.detail) add(what,"span","",option.detail);
    });
  }
  // What to do first opens each chapter, before the reasons for it.
  function opener(parent, chapter) {
    const branch=chapter.branch;
    const head=add(parent,"div","r-chapter");
    add(head,"h2","r-chapter-title",branch?.label || chapter.label);
    if (branch?.detail) add(head,"p","r-lede",branch.detail);
    if (branch) moves(head,branch,"r-moves");
  }
  // Numbered marks in the text, the notes where the layout keeps them.
  function prose(parent, text, notes) {
    const body=add(parent,"div","r-prose");
    let last=null;
    for (const para of text.split(/\n\s*\n/).map(p=>p.trim()).filter(Boolean)) {
      const found=citations(para);
      if (!found) { last=add(body,"p","",para); continue; }
      const host=last ?? add(body,"p");
      for (const {label,url} of found) {
        const n=++note;
        if (mode!=="columns") add(host,"sup","r-mark",String(n));
        const item=add(notes,"li");
        item.value=n;
        add(item,"span","",label);
        const link=add(item,"a","",shortUrl(url));
        link.href=url;
        link.target="_blank";
        link.rel="noopener";
      }
    }
    return body;
  }
  function text(slide, i, notes) {
    const {kind,title,element}=order[i];
    add(slide,"h3","r-head",eyebrow(title)[1]);
    if (kind==="text") prose(slide,answer.elements[element].text,notes);
    else parts.figure(slide,element);
  }

  function lead(holder) {
    const slide=section(holder,0);
    slide.classList.add("r-lead");
    const asked=[turn.selected,turn.input].filter(Boolean).join(" · ");
    if (asked) add(slide,"p","r-asked",asked);
    add(slide,"h1","r-title",answer.title);
    add(slide,"p","r-insight",answer.insight);
    const meta=add(slide,"p","r-meta");
    if (proof>=0) button(meta,runLabel(turn),()=>jump(proof),"link");
    else meta.textContent=runLabel(turn);
    return slide;
  }

  // Guide: the picture stays beside the reading and shows where the reader is in it.
  function panel() {
    const box=add(page,"div","r-panel");
    box.role="navigation";
    box.ariaLabel="The answer at a glance";
    if (pic) {
      add(box,"p","r-goal",pic.goal.label);
      if (pic.goal.detail) add(box,"p","r-goal-detail",pic.goal.detail);
    }
    const list=add(box,"ol","r-branches");
    for (const branch of branches) {
      const row=add(list,"li","r-branch");
      branch.row=row;
      const head=button(row,"",()=>branch.chapter && jump(branch.chapter.sections[0]),"r-branch-head");
      head.disabled=!branch.chapter;
      add(head,"span","r-when",branch.label);
      if (branch.detail) add(head,"span","r-branch-detail",branch.detail);
      if (branch.options.length) {
        const options=add(row,"ul","r-options");
        branch.options.forEach((option,k)=>{
          const item=add(options,"li","r-option"+(k===0?" first":""));
          add(item,"span","r-tag",option.tag);
          add(item,"span","r-name",option.name);
        });
      }
      if (branch.chapter) {
        const ticks=add(row,"div","r-ticks");
        branch.ticks=branch.chapter.sections.map(i=>{
          const tick=button(ticks,"",()=>jump(i),"r-tick");
          tick.title=tick.ariaLabel=eyebrow(order[i].title)[1];
          return [i,tick];
        });
      }
    }
    const more=add(box,"p","r-panel-more");
    if (proof>=0) button(more,"How we know",()=>jump(proof),"link");
    if (next>=0) button(more,"Your next step",()=>jump(next),"link");
    return box;
  }

  // Essay: the picture drawn once, as a figure the reader can enter at any branch.
  function diagram(parent) {
    const figure=add(parent,"figure","r-diagram");
    const tree=add(figure,"div","r-tree");
    if (pic) add(tree,"p","r-tree-goal",pic.goal.label);
    const list=add(tree,"ol","r-tree-branches");
    for (const branch of branches) {
      const row=add(list,"li");
      const head=button(row,branch.label,()=>branch.chapter && jump(branch.chapter.sections[0]),"r-tree-branch");
      head.disabled=!branch.chapter;
      if (!branch.options.length) continue;
      const options=add(row,"ul","r-tree-options");
      branch.options.forEach((option,k)=>{
        const item=add(options,"li",k===0?"first":"");
        add(item,"span","r-tag",option.tag);
        add(item,"span","r-name",option.name);
      });
    }
    if (pic?.description) add(figure,"figcaption","",pic.description);
  }

  function rest(holder, i) {
    const {kind}=order[i];
    const slide=section(holder,i);
    if (kind==="evidence") {
      add(slide,"h2","r-part","How we know");
      add(slide,"p","r-lede",runLabel(turn));
      const list=add(slide,"ol","r-findings");
      const shown=new Set();
      for (const finding of answer.findings) {
        const item=add(list,"li");
        add(item,"p","",finding.statement);
        const plot=order[i].plots.find(p=>answer.elements[p].check===finding.check);
        if (plot==null) continue;
        shown.add(plot);
        calculation(item,plot);
      }
      for (const plot of order[i].plots.filter(p=>!shown.has(p))) calculation(add(list,"li"),plot);
      parts.record(details(slide,"The full record"));
    } else if (kind==="setup") {
      add(slide,"h2","r-part","Research setup");
      parts.setup(slide);
    } else if (kind==="review") {
      add(slide,"p","r-part","Your next step");
      if (answer.question) add(slide,"h2","r-ask",answer.question);
      if (answer.choices.length) {
        const choices=add(slide,"div","r-choices");
        // A later turn already took one of them. The others stay as what was offered.
        answer.choices.forEach((choice,k)=>{
          const option=parts.choose ? button(choices,choice,()=>parts.choose(k),"r-choice")
            : add(choices,"p","r-choice"+(choice===parts.picked?" picked":""),choice);
          hint(option,answer.reasons?.[k]);
        });
        if (parts.replaces) add(slide,"p","r-picked",parts.replaces);
        else if (parts.picked) add(slide,"p","r-picked","The next turn took “"+parts.picked+"”.");
      }
      parts.review(slide);
    } else if (kind==="files") {
      add(slide,"h2","r-part","Files");
      parts.files(slide);
    }
  }
  // A calculation opens under its finding. It draws only once opened, at the width it then has.
  function calculation(parent, plot) {
    const box=details(parent,"Show the calculation");
    box.classList.add("r-calc");
    box.ontoggle=()=>{
      if (box.open && !box.dataset.drawn) {
        box.dataset.drawn="1";
        parts.figure(box,plot);
      }
    };
  }

  const read=new Set(parts_.flatMap(c=>c.sections));
  const after=order.map((_,i)=>i).filter(i=>i>0 && !read.has(i));
  const notesList=parent=>{
    const list=add(parent,"ol","r-notes");
    list.ariaLabel="Sources";
    return list;
  };
  // Sources follow the text they support.
  const textThenNotes=(slide,i)=>{
    const notes=document.createElement("ol");
    text(slide,i,notes);
    notes.className="r-notes";
    notes.ariaLabel="Sources";
    if (notes.childElementCount) slide.append(notes);
  };

  if (mode==="guide") {
    panel();
    const column=add(page,"div","r-read");
    lead(column);
    parts_.forEach(chapter=>chapter.sections.forEach((i,k)=>{
      const slide=section(column,i);
      if (k===0 && chapter.label) opener(slide,chapter);
      // A figure takes the margin's width too. Its sources are in its stamp.
      const told=order[i].kind==="text";
      const body=add(slide,"div","r-section"+(told?"":" r-wide"));
      const words=add(body,"div","r-words");
      text(words,i,told?notesList(add(body,"div","r-margin")):document.createElement("ol"));
    }));
    for (const i of after) rest(column,i);
  } else if (mode==="columns") {
    lead(page);
    const intro=parts_.filter(c=>!c.branch);
    const sided=parts_.filter(c=>c.branch);
    for (const chapter of intro) chapter.sections.forEach(i=>textThenNotes(section(page,i),i));
    if (sided.length) {
      const grid=add(page,"div","r-columns");
      grid.style.setProperty("--columns",sided.length);
      for (const chapter of sided) {
        const column=add(grid,"div","r-column");
        const head=add(column,"div","r-column-head");
        add(head,"h2","r-chapter-title",chapter.branch.label);
        if (chapter.branch.detail) add(head,"p","r-lede",chapter.branch.detail);
        moves(head,chapter.branch,"r-moves");
        add(column,"p","r-why","Why");
        const body=add(column,"div","r-column-body");
        chapter.sections.forEach(i=>textThenNotes(section(body,i),i));
      }
    }
    for (const i of after) rest(page,i);
  } else {
    const column=add(page,"div","r-read");
    const top=lead(column);
    if (branches.length) diagram(top);
    parts_.forEach(chapter=>{
      let notes=null;
      chapter.sections.forEach((i,k)=>{
        const slide=section(column,i);
        if (k===0 && chapter.label) opener(slide,chapter);
        notes??=document.createElement("ol");
        text(slide,i,notes);
        if (k===chapter.sections.length-1 && notes.childElementCount) {
          notes.className="r-notes";
          notes.ariaLabel="Sources";
          slide.append(notes);
        }
      });
    });
    for (const i of after) rest(column,i);
  }

  // Slides keep the order the reader meets them in.
  const placed=[...page.querySelectorAll(".story-section")];
  const shown=placed.map(node=>order[slides.indexOf(node)]);
  function onIndex(index) {
    const i=slides.indexOf(placed[index]);
    for (const branch of branches) {
      const active=branch.chapter?.sections.includes(i) ?? false;
      branch.row?.classList.toggle("active",active);
      for (const [j,tick] of branch.ticks ?? []) tick.ariaCurrent=j===i?"location":null;
    }
    page.querySelector(".r-panel")?.classList.toggle("focused",branches.some(b=>b.chapter?.sections.includes(i)));
  }
  const watch=enliven(page);
  return {slides:placed,sections:shown,onIndex,bind(r){ reader={jump:i=>r.jump(placed.indexOf(slides[i]))}; },
    dispose(){ watch?.disconnect(); clearHints(); }};
}
