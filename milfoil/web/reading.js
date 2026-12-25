// The answer as a document to read: the answer's own picture stays beside it, every figure
// sits with the passages it belongs to, and the rest of the calculations are under "How we know".
import {RATE} from "./visual-kit.js";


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

// What the topic looks like through each lens, and through all of them at once.
const LOOKS=new Set(["lens","broken","together"]);

// Text sections keep their order. A label starts a chapter, and the sections after it belong to it.
// A figure titled with a chapter's label is read in that chapter wherever the agent put it: before
// its passages it opens the chapter, after them it closes it. Any other figure stays among the text.
function chapters(order, labels) {
  const list=[], later=[];
  let current=null;
  order.forEach((section,i)=>{
    if (i===0 || LOOKS.has(section.kind) || section.kind!=="text" && section.element==null) return;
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
    } else if (LOOKS.has(section.kind)) order.push(section);
    else if (section.element!=null) place(section.element);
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
// What a part says, in its own first sentence: a passage's, or a figure's description.
function gist(item) {
  const text=(item?.kind==="text" ? item.text : item?.description) || "";
  const para=text.split(/\n\s*\n/).map(p=>p.trim()).find(p=>p && !citations(p)) ?? "";
  return (para.match(/^[\s\S]+?[.!?](?=\s|$)/)?.[0] ?? para).replace(/\s+/g," ").trim();
}
const shortUrl=url=>url.replace(/^https?:\/\/(www\.)?/,"").replace(/^(.{44}).+$/,"$1…");

export function reading(page, {turn, answer, sections, add, button, details, runLabel, parts}) {
  page.classList.add("doc");
  const pic=picture(answer);
  const labels=[...new Set(answer.elements.filter(e=>e.kind==="text").map(e=>group(e.title)).filter(Boolean))];
  const order=arrange(sections, answer, pic?.element, labels);
  // The answer always ends with its decision, the latest one too, whose reply opens under it.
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
  // Without a drawn picture, the chapters themselves are the branches. Without chapters either,
  // the answer's own sections are its map, one row each. Either way each row says its part's point.
  const labelled=parts_.filter(c=>c.label);
  const said=i=>gist(answer.elements[order[i].element]);
  const branches=pic?.branches ?? (labelled.length>1 ?
    labelled.map(c=>(c.branch={label:c.label,detail:"",gist:said(c.sections.find(i=>order[i].kind==="text") ?? c.sections[0]),options:[],chapter:c})) :
    parts_.flatMap(c=>c.sections).map(i=>({label:eyebrow(order[i].title)[1],detail:"",gist:said(i),options:[],chapter:{sections:[i]},plain:true})));
  // The lenses open the answer as a chapter of their own, ahead of what is made of them.
  const looks=order.flatMap((s,i)=>LOOKS.has(s.kind)?[i]:[]);
  if (looks.length) {
    const chapter={label:"Through the lenses",sections:looks,looks:true};
    parts_.unshift(chapter);
    branches.unshift({label:chapter.label,detail:"",gist:looks.map(i=>order[i].title).join(" · "),options:[],chapter});
  }
  const at=kind=>order.findIndex(s=>s.kind===kind);
  const proof=at("evidence"), next=at("review");
  const slides=[], threads=[];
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
        add(host,"sup","r-mark",String(n));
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

  // One lens at a time and then all of them: what we see, what stands for what, and the figure of that run.
  function look(slide, i) {
    const {kind,title,element,sees,blind,stands,joins,fault,url,number}=order[i];
    const body=add(slide,"div","r-section"), words=add(body,"div","r-words"), margin=add(body,"div","r-margin");
    add(words,"h3","r-head",title);
    if (kind==="broken") {
      add(words,"p","r-lede","This lens is broken, so this turn could not look through it. It fails on its own worked example.");
      add(words,"p","r-fault",fault);
      const link=add(words,"a","r-ticket",number ? "Ticket "+number+" on GitHub" : "Post its ticket on GitHub. It is filled in");
      link.href=url;
      link.target="_blank";
      link.rel="noopener";
      return;
    }
    prose(words,sees,notesList(margin));
    if (blind) add(words,"p","r-blind",blind);
    if (element!=null) parts.figure(add(add(slide,"div","r-section r-wide"),"div","r-words"),element);
    const box=details(add(add(slide,"div","r-section"),"div","r-words"),stands ? "What stands for what" : "How one lens feeds the next");
    box.classList.add("r-calc");
    const list=add(box,"dl",stands ? "r-stands" : "r-stands r-joins");
    for (const [term,meaning] of stands ? stands.map(({quantity,means,unit})=>[quantity,means+(unit?" ("+unit+")":"")]) :
        joins.map(({from,to,reason})=>[from+" → "+to,reason || "The same quantity in both"])) {
      const row=add(list,"div");
      add(row,"dt","",term);
      add(row,"dd","",meaning);
    }
  }

  function lead(holder) {
    const slide=section(holder,0);
    slide.classList.add("r-lead");
    const asked=[turn.selected,turn.input].filter(Boolean).join(" · ");
    if (asked) add(slide,"p","r-asked",asked);
    add(slide,"h1","r-title",answer.title);
    add(slide,"p","r-insight",answer.insight);
    const accounted=parts.used(slide), meta=add(slide,"p","r-meta");
    const says=accounted && !turn.checks.length ? "How we know" : runLabel(turn);
    if (proof>=0) button(meta,says,()=>jump(proof),"link");
    else if (!accounted || turn.checks.length) meta.textContent=says;
    return slide;
  }

  // The picture stays beside the reading and shows where the reader is in it.
  function panel() {
    const box=add(page,"div","r-panel");
    box.role="navigation";
    box.ariaLabel="The answer at a glance";
    if (pic) {
      add(box,"p","r-goal",pic.goal.label);
      if (pic.goal.detail) add(box,"p","r-goal-detail",pic.goal.detail);
    } else if (branches[0]?.plain) add(box,"p","r-goal","In this answer");
    const list=add(box,"ol","r-branches");
    for (const branch of branches) {
      const row=add(list,"li","r-branch"+(branch.plain?" r-plain":""));
      branch.row=row;
      const head=button(row,"",()=>branch.chapter && jump(branch.chapter.sections[0]),"r-branch-head");
      head.disabled=!branch.chapter;
      add(head,"span","r-when",branch.label);
      if (branch.detail) add(head,"span","r-branch-detail",branch.detail);
      else if (branch.gist) add(head,"span","r-branch-detail r-gist",branch.gist).title=branch.gist;
      if (branch.options.length) {
        const options=add(row,"ul","r-options");
        branch.options.forEach((option,k)=>{
          const item=add(options,"li","r-option"+(k===0?" first":""));
          add(item,"span","r-tag",option.tag);
          add(item,"span","r-name",option.name);
        });
      }
      // A row that is one section marks it itself.
      if (branch.chapter && !branch.plain) {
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

  function rest(holder, i) {
    const {kind}=order[i];
    const slide=section(holder,i);
    if (kind==="evidence") {
      add(slide,"h2","r-part","How we know");
      add(slide,"p","r-lede",runLabel(turn));
      const list=add(slide,"ol","r-findings");
      const shown=new Set();
      for (const finding of answer.findings||[]) {
        const item=add(list,"li");
        add(item,"p","",finding.statement);
        const plot=order[i].plots.find(p=>answer.elements[p].check===finding.check);
        if (plot==null) continue;
        shown.add(plot);
        calculation(item,plot);
      }
      for (const plot of order[i].plots.filter(p=>!shown.has(p))) calculation(add(list,"li"),plot);
      for (const lines of parts.solvers) {
        const item=add(list,"li");
        let figure=null;
        const arriving=[];
        for (const {line,code,check,context} of lines) {
          if (!line) continue;
          // The claim's thread stands over its solvers' sentences.
          if (check && figure===null) figure=parts.thread?.(item,context) ?? false;
          const sentence=add(item,"p","",line);
          // A solver with a living form draws it beside its own sentence.
          if (check) arriving.push(parts.forms?.attach(sentence,check,context));
          if (!code) continue;
          const box=details(item,"Show the code");
          box.classList.add("r-calc");
          add(box,"pre","",code);
        }
        // Forms arrive one by one. Once they are in, the thread draws their marks and passes them the world on show.
        if (figure) {
          threads.push(figure);
          Promise.all(arriving).then(()=>figure.refresh(),()=>figure.refresh());
        }
      }
      parts.record(details(slide,answer.contrast?"Competing explanations and how to test them":"The full record"));
    } else if (kind==="setup") {
      add(slide,"h2","r-part","Setup for the next turn");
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
  panel();
  const column=add(page,"div","r-read");
  lead(column);
  parts_.forEach(chapter=>chapter.sections.forEach((i,k)=>{
    const slide=section(column,i);
    if (k===0 && chapter.label) opener(slide,chapter);
    if (chapter.looks) return look(slide,i);
    // A figure takes the margin's width too. Its sources are in its stamp.
    const told=order[i].kind==="text";
    const body=add(slide,"div","r-section"+(told?"":" r-wide"));
    const words=add(body,"div","r-words");
    text(words,i,told?notesList(add(body,"div","r-margin")):document.createElement("ol"));
  }));
  for (const i of after) rest(column,i);

  // Sections are counted in the order the reader meets them.
  const placed=[...page.querySelectorAll(".story-section")];
  const shown=placed.map(node=>order[slides.indexOf(node)]);
  function onIndex(index) {
    const i=slides.indexOf(placed[index]);
    for (const branch of branches) {
      const active=branch.chapter?.sections.includes(i) ?? false;
      branch.row?.classList.toggle("active",active);
      for (const [j,tick] of branch.ticks ?? []) tick.ariaCurrent=j===i?"location":null;
    }
    const box=page.querySelector(".r-panel"), row=branches.find(b=>b.chapter?.sections.includes(i))?.row;
    box?.classList.toggle("focused",!!row);
    // A panel taller than the screen scrolls itself, not the page, to keep the reader's place in view.
    if (row && box.scrollHeight>box.clientHeight) {
      const top=row.offsetTop, bottom=top+row.offsetHeight;
      if (top<box.scrollTop || bottom>box.scrollTop+box.clientHeight) box.scrollTo({top:top-box.clientHeight/3,behavior:motion()?"smooth":"instant"});
    }
  }
  const watch=enliven(page);
  return {slides:placed,sections:shown,onIndex,bind(r){ reader={jump:i=>r.jump(placed.indexOf(slides[i]))}; },
    dispose(){ watch?.disconnect(); clearHints(); for (const figure of threads) figure.dispose(); }};
}
