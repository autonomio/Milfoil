// OpenSpiel's living form: where a game settles once every side has answered the others.
//
//   The page may turn, look up, count, weigh and replay what a solver returned.
//   It may never search, prove, draw anything new or invent.
//
// Everything drawn here the solver worked out and returned in details.shows: each way to settle that counting found,
// what the others do back to each move of yours, and the turns in which the moves answer each other one at a time. Your
// move is yours to set; the others answer it from what was worked out in advance. Pulled to a number it was not solved at,
// the form says so and draws nothing new.

const STEP=900, REST=1600;
// A line starts with a capital, as a sentence does, though it starts with a side's own name: "Rival changes to 2.4."
const upper=text=>text ? text[0].toUpperCase()+text.slice(1) : text;
const still=()=>!!globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches ||
  document.documentElement.dataset.motion==="reduced";

// Numbers and shares written as the solver's sentence writes them, as Python writes them: four significant digits, a tie
// going to the even digit, then twelve at most, in the exponent form below 0.0001 and from a million millions up.
export function number(x) {
  const v=four(Number(x))+0;
  if (!v) return "0";
  const [mantissa,power]=v.toExponential(11).split("e"), exponent=Number(power);
  if (exponent<-4 || exponent>=12)
    return mantissa.replace(/\.?0+$/,"")+"e"+(exponent<0?"-":"+")+String(Math.abs(exponent)).padStart(2,"0");
  const [whole,part]=Math.abs(v).toFixed(11-exponent).split(".");
  const tail=(part||"").replace(/0+$/,"");
  return (v<0?"-":"")+whole.replace(/\B(?=(\d{3})+(?!\d))/g,",")+(tail?"."+tail:"");
}
// To four significant digits. JavaScript takes a tie away from 0; Python, to the even digit. A tie is a number whose fifth
// digit is 5 and whose digits after it are all 0, written out exactly.
function four(v) {
  if (!Number.isFinite(v) || !v) return v;
  const [mantissa,power]=Math.abs(v).toExponential(30).split("e"), digits=mantissa.replace(".","");
  if (digits[4]==="5" && /^0*$/.test(digits.slice(5)) && Number(digits[3])%2===0)
    return Number((v<0?"-":"")+digits[0]+"."+digits.slice(1,4)+"e"+power);
  return Number(v.toPrecision(4));
}
export function percent(share) {
  if (share>0 && share<.005) return "under 1%";
  if (share>.995 && share<1) return "over 99%";
  // Python rounds a half to the even whole number.
  const hundred=100*share, whole=Math.round(hundred);
  return (whole-hundred===.5 && whole%2 ? whole-1 : whole)+"%";
}
// Always only when it is always: against a move made one time in a thousand, the others may answer otherwise.
function rare(shares) {
  return shares.some(x=>x>0 && x<.005);
}
// Whether a world's value is the number the solver worked with.
function same(x, v) {
  return typeof x==="number" && Math.abs(x-v)<=1e-9*(1+Math.abs(v));
}
function listed(parts) {
  return parts.length<2 ? parts.join("") : parts.slice(0,-1).join(", ")+" and "+parts.at(-1);
}
// Where learning found no way to settle, why counting found none either, in the solver's own sentence.
const UNCOUNTED={plans:"the game has too many plans to go through them all",
  long:"its numbers are too long to count every combination of plans exactly",
  work:"working out what every combination of plans gives would take more work than counting may do"};
export function unfound(looked) {
  if (!looked.counted) return "Counting was not done, as "+UNCOUNTED[looked.why||(looked.long?"long":"plans")]+".";
  if (looked.cut) return "Counting stopped before it found one.";
  if (looked.open_ties) return "Where moves pay the same, counting could not check every mix.";
  if (looked.at_most_two) return "Counting found none in which at most two sides mix.";
  return "Counting found none either.";
}
function make(tag, cls, text) {
  const node=document.createElement(tag);
  if (cls) node.className=cls;
  if (text!=null) node.textContent=text;
  return node;
}

// What the solver returned, read once: who plays, where, and how to name a plan.
function reader(shows) {
  const {sides,me,sets,plans=[],unit,times}=shows;
  const who=side=>side===me ? "you" : sides[side];
  const several=sides.map((_,side)=>sets.filter(set=>set.side===side && set.moves.length>1).length>1);
  // Lanes: one for each place a side chooses at, yours first. A place with one move has no choice to draw.
  const lanes=sets.map((set,s)=>({...set,s})).filter(set=>set.moves.length>1)
    .sort((a,b)=>(a.side!==me)-(b.side!==me) || a.side-b.side || a.s-b.s);
  const where=set=>several[set.side] || set.label!==sides[set.side] ? set.label : "";
  // A plan names the move at each of a side's places, as the sentence does: the move alone where the side chooses once, else
  // each move with its place after it. Plans come as {"set": move}.
  function plan(side, index) {
    const chosen=plans[side]?.[index];
    if (!chosen) return "";
    const parts=Object.entries(chosen).map(([s,m])=>[sets[+s],m]).filter(([set])=>set.moves.length>1);
    return parts.length===1 ? parts[0][0].moves[parts[0][1]] :
      parts.map(([set,m])=>set.moves[m]+" ("+set.label+")").join(", ");
  }
  // A pure cell of plans, one per side, as shares at every place.
  function cell(chosen) {
    const play=sets.map(set=>set.moves.map(()=>0));
    chosen.forEach((index,side)=>{
      for (const [s,m] of Object.entries(plans[side]?.[index]||{})) play[+s][m]=1;
    });
    return play.map((row,s)=>row.some(Boolean)?row:null);
  }
  // How one side plays in a way to settle, place by place, in the sentence's words: only where play comes at least as often as
  // floor. A place is named where the side has more than one, or where play does not always come to it, and its name is not
  // the side's own; past the most places play comes to most often, the rest are only counted.
  const placed=sides.map((_,side)=>sets.filter(set=>set.side===side).length>1);
  const often=x=>times?"on "+percent(x)+" of "+times:percent(x)+" of the time";
  function plays(play, side, reach, floor=1e-4, most=6) {
    const parts=[];
    for (const set of lanes) {
      if (set.side!==side || !play[set.s] || reach && (reach[set.s]<floor || !reach[set.s])) continue;
      const sometimes=!!reach && reach[set.s]<.999;
      const used=set.moves.map((move,m)=>[move,play[set.s][m]]).filter(([,x])=>x>=.005);
      const said=used.length===1 ? (rare(play[set.s])?"almost always ":"")+used[0][0] :
        used.slice(0,-1).map(([move,x])=>move+" "+(sometimes?percent(x)+" of those times":often(x))).join(", ")+", otherwise "+used.at(-1)[0];
      const named=(placed[side] || sometimes) && set.label && set.label!==sides[side];
      parts.push([reach?reach[set.s]:1,set.s,named?"("+set.label+") "+said:said]);
    }
    const kept=[...parts].sort((a,b)=>b[0]-a[0] || a[1]-b[1]).slice(0,most).sort((a,b)=>a[1]-b[1]), rest=parts.length-kept.length;
    return kept.map(part=>part[2]).join("; ")+(rest?"; and at "+rest+" more "+(rest===1?"place":"places"):"");
  }
  // The shares at one place, as the sentence says them.
  // A place not always reached says how often of the times it comes to it.
  function share(set, shares, sometimes=false) {
    const used=set.moves.map((move,m)=>[move,shares[m]]).filter(([,x])=>x>=.005);
    if (used.length===1) return (rare(shares)?"almost always ":sometimes?"":"always ")+used[0][0];
    return used.slice(0,-1).map(([move,x])=>move+" "+(sometimes?percent(x)+" of those times":often(x))).join(", ")+", otherwise "+used.at(-1)[0];
  }
  const amount=x=>number(x)+(unit?" "+unit:"");
  return {who,lanes,where,plan,cell,plays,share,amount,unit,times,me,sides};
}

// One way to settle per group: ways that differ only in moves nobody gets to make are one. They come in the order the
// sentence numbers them, what you get first.
function ways(places, me) {
  const first=new Map();
  places.forEach((place,i)=>{ const g=place.group??i; if (!first.has(g)) first.set(g,{place,i,also:0}); else first.get(g).also++; });
  return [...first.values()].sort((a,b)=>b.place.gets[me]-a.place.gets[me]);
}

export function glyph(sentence, check) {
  const shows=check?.details?.shows, place=shows?.places && ways(shows.places,shows.me)[0]?.place;
  if (!place || !shows.sets) return;
  const read=reader(shows), lane=read.lanes.find(set=>set.side===shows.me);
  const mark=make("button","openspiel-glyph");
  mark.type="button";
  mark.setAttribute("aria-label","Where you settle: "+(lane ? read.plays(place.play,shows.me) : "no choice")+
    ". Press to see the moves answer each other again.");
  const bar=make("span","openspiel-glyph-bar");
  (lane ? place.play[lane.s] : [1]).forEach((x,m)=>{
    if (x<.005) return;
    const part=make("span","openspiel-glyph-part");
    part.style.flexGrow=x;
    part.dataset.move=m%4;
    bar.append(part);
  });
  mark.append(bar);
  mark.addEventListener("click",()=>{
    const form=sentence.nextElementSibling;
    if (form?.dataset.solver==="openspiel") form.dispatchEvent(new CustomEvent("openspiel-move"));
  });
  // Under the number the sentence gives for you, if it says one; else at the end. The words stay as they are.
  const said=number(place.gets[shows.me]);
  for (const lead of ["You get ","get "]) {
    const walker=document.createTreeWalker(sentence,NodeFilter.SHOW_TEXT);
    for (let node=walker.nextNode(); node; node=walker.nextNode()) {
      const at=node.data.search(new RegExp("(?<="+lead+")"+said.replace(/[.,]/g,"\\$&")+"(?![\\d,.]*\\d)"));
      if (at<0) continue;
      const rest=node.splitText(at), after=rest.splitText(said.length);
      const holder=make("span","openspiel-number");
      holder.append(rest,mark);
      after.before(holder);
      return;
    }
  }
  sentence.append(" ",mark);
}

export function show(place, check, context) {
  const shows=check?.details?.shows;
  if (!shows?.sets || !Array.isArray(shows.places) || shows.large) return null;
  const read=reader(shows), {me,sides}=shows, settled=ways(shows.places,shows.me);
  const answers=shows.answers||[], turns=shows.turns||[], numbers=shows.numbers||[], room=shows.room||[];
  const mine=answers.map(row=>row.plan);
  const root=make("div","os");
  root.setAttribute("role","group");
  root.setAttribute("aria-label","OpenSpiel: where it settles once the others answer");
  // Your move: where it settles, or one of your plans for the others to answer.
  const head=make("div","os-head");
  const choose=make("div","os-moves");
  choose.setAttribute("role","radiogroup");
  choose.setAttribute("aria-label","Your move");
  head.append(make("span","os-title",mine.length?"Your move":"Where it settles"),choose);
  const options=[{plan:null,label:"where it settles"},...mine.map(plan=>({plan,label:read.plan(me,plan)}))];
  // A few short plans are buttons; many or long ones, as when you move at several places, a list to pick from.
  const long=options.length>7 || options.some(option=>option.label.length>28);
  const radios=long ? [] : options.map((option,i)=>{
    const radio=make("button","os-move",option.label);
    radio.type="button";
    radio.setAttribute("role","radio");
    radio.dataset.index=i;
    radio.addEventListener("click",()=>pick(i));
    return radio;
  });
  const list=long ? make("select","os-list") : null;
  if (list) {
    list.setAttribute("aria-label","Your move");
    options.forEach((option,i)=>{ const item=make("option","",option.label); item.value=String(i); list.append(item); });
    list.addEventListener("change",()=>pick(Number(list.value)));
    choose.removeAttribute("role");
  }
  if (!mine.length) choose.hidden=true; else if (list) choose.append(list); else choose.append(...radios);
  choose.addEventListener("keydown",event=>{
    const step={ArrowRight:1,ArrowDown:1,ArrowLeft:-1,ArrowUp:-1}[event.key];
    const at=radios.indexOf(document.activeElement);
    if (at<0) return;
    let to=event.key==="Home"?0:event.key==="End"?radios.length-1:step?(at+step+radios.length)%radios.length:null;
    if (to==null) return;
    event.preventDefault();
    pick(to);
    radios[to].focus();
  });
  const say=make("p","os-say");
  say.setAttribute("aria-live","polite");
  // The line speaks only where the reader works: in the reading while the reader works in the claim's item, and in a copy
  // the page draws a second time, as the record does, while the reader works in that copy. A claim the page puts back for
  // another claim's pull says nothing, and a drag on the thread is read out once, when it lets go. Without the page's
  // voice, the words go in as they are.
  const speak=context?.voice?.(say,()=>context.copy ? root : root.closest("li") ?? root) ??
    (text=>{ say.setAttribute("aria-live","polite"); say.textContent=text; });
  const key=make("p","os-key","Each bar is how often a side makes each move at one place; your bars come first. A dashed one is a "+
    "place play never comes to.");
  const lanes=make("div","os-lanes");
  const rows=read.lanes.map(set=>{
    const row=make("div","os-lane");
    row.dataset.side=set.side;
    if (set.side===me) row.dataset.me="";
    const name=make("span","os-who");
    name.append(make("span","os-name",read.who(set.side)));
    if (read.where(set)) name.append(make("span","os-where",read.where(set)));
    const bar=make("span","os-bar");
    bar.setAttribute("role","img");
    const parts=set.moves.map((move,m)=>{
      const part=make("span","os-part");
      part.dataset.move=m%4;
      part.append(make("span","os-label"));
      bar.append(part);
      return part;
    });
    const words=make("span","os-words"), note=make("span","os-note");
    row.append(name,bar,words,note);
    lanes.append(row);
    return {set,row,bar,parts,words,note};
  });
  const gets=make("p","os-gets"), left=make("p","os-left");
  const turnsBox=make("div","os-turns");
  const turnsHead=make("p","os-turns-head"), steps=make("ol","os-steps");
  turnsBox.append(turnsHead,steps);
  const foot=make("div","os-foot");
  const back=make("button","os-turn","‹"), forth=make("button","os-turn","›"), count=make("span","os-count");
  back.type=forth.type="button";
  back.setAttribute("aria-label","The way before");
  forth.setAttribute("aria-label","The next way");
  const turner=make("span","os-turner");
  turner.append(back,count,forth);
  const replay=make("button","os-replay","Replay the turns");
  replay.type="button";
  foot.append(turner,replay);
  const risk=make("p","os-risk",shows.risk||"");
  root.append(head,say,key,lanes,gets,left,turnsBox,foot,risk);
  place.append(root);

  // The view is what the reader set inside the form; the world is what the claim's thread pulled: null for the one that was
  // returned, {end} for a number moved alone to an end of its range, {moved} for one that was not worked out.
  let view={mode:"settled",way:0}, timer=null, world=null, chosen=0;
  const home=()=>world?.end ? {mode:"end",row:world.end,way:0} : {mode:"settled",way:0};
  const stop=()=>{ clearTimeout(timer); timer=null; root.classList.remove("os-playing"); };

  // Draw shares at every place: a lane of yours that you set is pinned, a lane that changed lights up.
  function draw(play, {reach=null, pinned=false, changed=null, threats=[]}={}) {
    for (const {set,row,bar,parts,words,note} of rows) {
      // A place play never or rarely comes to is a thin dash, unless a way to settle rests on a threat made there. Never only
      // where it comes with a chance of 0: the solver writes no chance above 0 as 0.
      const shares=play?.[set.s], threat=threats.find(t=>t.set===set.s), unreached=!!reach && reach[set.s]<1e-4;
      const gone=!shares || unreached && !threat, rarely=!!shares && unreached && reach[set.s]>0;
      row.classList.toggle("os-gone",gone);
      row.classList.toggle("os-threat",!!threat);
      row.classList.toggle("os-pinned",pinned && set.side===me);
      row.classList.toggle("os-changed",changed===set.side);
      // A part names its move where there is room; the words under the bar give every share.
      parts.forEach((part,m)=>{
        const x=gone?0:shares[m];
        part.style.flexGrow=x;
        part.hidden=x<.005;
        part.firstChild.textContent=x>=.12?set.moves[m]:"";
        part.title=set.moves[m]+" "+percent(x);
      });
      bar.setAttribute("aria-label",read.who(set.side)+(read.where(set)?" ("+read.where(set)+")":"")+": "+
        (gone?(rarely?"comes to this rarely":"never comes to this"):
          set.moves.map((move,m)=>shares[m]>=.005?move+" "+percent(shares[m]):"").filter(Boolean).join(", ")));
      words.textContent=gone?"":read.share(set,shares,!unreached && !!reach && reach[set.s]<.999);
      note.textContent=gone ? "" : threat ? "A threat it would not carry out: "+set.moves[threat.better]+" pays it "+number(threat.gain)+
        " more"+(rarely?". Play comes to this rarely.":unreached?". Play never comes to this.":".") :
        reach && reach[set.s]<.999 ? "comes to this "+percent(reach[set.s])+(read.times?" of "+read.times:" of the time") : "";
    }
  }
  // What each side gets, and how much it could still gain by changing alone, where the solver worked that out. you is what
  // you get as the sentence says it, where the solver wrote it out: over ways alike but for rare moves, from least to most.
  function tell(row, gains, you) {
    gets.replaceChildren();
    left.replaceChildren();
    if (!row.length) return;
    gets.append(make("span","os-lead","You get "),make("span","os-mine",you!=null ? you+(read.unit?" "+read.unit:"") : read.amount(row[me])));
    const others=row.map((x,side)=>side===me?"":read.who(side)+" "+number(x)).filter(Boolean);
    if (others.length) gets.append("; "+others.join("; "));
    gets.append(".");
    left.hidden=!gains;
    if (!gains) return;
    const more=gains.map((x,side)=>x>0?[side,x]:null).filter(Boolean);
    left.append("Still to gain by changing alone: ");
    if (!more.length) left.append("nothing, for anyone.");
    more.forEach(([side,x],i)=>{
      left.append(make("span","os-more",read.who(side)+" "+number(x)),i<more.length-1?", ":".");
    });
  }
  function strip(t, at=null) {
    turnsBox.hidden=!t;
    if (!t) return;
    turnsHead.textContent=(shows.start ? "From today, with your move, one at a time:" :
      "From that answer, one at a time:")+" "+read.who(me)+" "+(t.gets?"get "+read.amount(t.gets[me]):"start")+".";
    steps.replaceChildren(...t.steps.map((step,i)=>{
      const item=make("li","os-step",upper(read.who(step.side))+" → "+read.plan(step.side,step.to)+", gaining "+number(step.gained));
      if (i===at) item.setAttribute("aria-current","step");
      item.classList.toggle("os-done",at!=null && i<at);
      return item;
    }));
    const end=make("li","os-step os-end",t.settles ? "Nobody gains by changing: it comes to rest." :
      t.settles===false ? "The same moves come round again: it never comes to rest." : "Stopped counting turns.");
    if (at!=null && at<t.steps.length) end.classList.add("os-later");
    steps.append(end);
  }
  function turning(label, index, total, on) {
    turner.hidden=total<2;
    count.textContent=label+" "+(index+1)+" of "+total;
    back.onclick=()=>on((index+total-1)%total);
    forth.onclick=()=>on((index+1)%total);
  }
  function checked(i) {
    radios.forEach((radio,k)=>{ radio.setAttribute("aria-checked",String(k===i)); radio.tabIndex=k===i?0:-1; });
    if (list) list.value=String(i);
  }

  function render() {
    const other=world?.moved ? unworked(world.moved) : world?.end && view.mode!=="end" ? unanswered(world.end) : "";
    let spoken="";
    root.classList.toggle("os-stale",!!other);
    if (view.mode==="settled") {
      checked(0);
      const way=settled[view.way];
      if (!way) {
        const learned=shows.learned||{};
        draw(learned.play);
        tell(learned.gets||[],learned.gains);
        spoken="No way to settle was found: "+sides.map((_,k)=>learned.gains?.[k]>0?read.who(k)+" could still gain "+
          number(learned.gains[k]):"").filter(Boolean).join(", ")+". "+unfound(shows.looked||{})+
          " There is no answer to show; the bars are where learning stopped.";
        turning("Way",0,1,()=>{});
      } else {
        const {place:at,also}=way;
        draw(at.play,{reach:at.reach,threats:at.threats||[]});
        tell(at.gets,at.gains,at.you);
        spoken=(settled.length>1 ? "It can settle in "+settled.length+" ways, and these numbers alone do not say which. Way "+
          (view.way+1)+": " : "Where it settles: ")+"nobody gains by changing alone"+(at.exact?", counted exactly":", as learning found it")+
          "."+(also?" "+also+" more like it "+(also>1?"differ":"differs")+" only in moves "+
            (at.apart==null?"nobody gets to make.":"made rarely."):"")+
          ((at.threats||[]).length?" It rests on a threat that would not be carried out.":"");
        turning("Way",view.way,settled.length,i=>{ stop(); view={mode:"settled",way:i}; render(); });
      }
      strip(view.replayed!=null?turns.find(row=>row.plan===view.replayed):null);
      replay.hidden=!turns.length;
      replay.textContent="Replay the turns";
    } else if (view.mode==="answer" || view.mode==="turn") {
      const row=answers.find(r=>r.plan===view.plan), reply=row?.places[view.reply||0];
      const t=turns.find(r=>r.plan===view.plan);
      checked(1+mine.indexOf(view.plan));
      if (view.mode==="turn" && t) {
        const at=view.step, cellNow=at<0?t.start:t.steps[at].cell;
        draw(read.cell(cellNow),{pinned:at<0,changed:at<0?null:t.steps[at].side});
        tell(at<0?(t.gets||[]):t.steps[at].gets,at<0?t.left:t.steps[at].left);
        strip(t,at);
        spoken=at<0 ? "You play "+read.plan(me,view.plan)+(shows.start?"; the others are where they are today.":
          "; the others answer it.") : (t.steps[at].side===me?"You change":upper(read.who(t.steps[at].side))+" changes")+" to "+
          read.plan(t.steps[at].side,t.steps[at].to)+".";
      } else if (!reply) {
        // As the sentence says it, and where counting stopped before it found one, that it did.
        const others=sides.map((_,k)=>k).filter(k=>k!==me);
        draw(null);
        tell([]);
        spoken="If "+listed(others.map(read.who))+(others.length>1?" see":" sees")+" your move before answering: to "+
          read.plan(me,view.plan)+" no answer was found in which they settle"+(row?.cut?" (counting stopped early)":"")+".";
        strip(t);
      } else {
        draw(reply.play,{pinned:true,reach:reply.reach});
        tell(reply.gets);
        const others=sides.map((_,k)=>k).filter(k=>k!==me);
        const many=row.places.length;
        // As the sentence says it, answer by answer: a side is named where play comes to a place of its often enough, and left
        // out where it does not. Where none is named, either play never gives them a choice, or it does rarely, or often
        // enough at places that are each rare, which are then named after all.
        const words=place=>{
          const named=others.some(k=>read.plays(place.play,k,place.reach)), chooses=place.chooses??null;
          const floor=!named && chooses!==null && chooses>=-4 ? 0 : 1e-4;
          const said=others.map(k=>[k,read.plays(place.play,k,place.reach,floor)]).filter(([,text])=>text);
          if (!said.length) return chooses!==null ? "only rarely" :
            others.length>1 ? "nothing, as they never get to move" : "nothing, as it never gets to move";
          return others.length>1 ? said.map(([k,text])=>read.who(k)+" "+text).join(" and ") : said[0][1];
        };
        // Answers that read the same are one; what you get is said over them all, from the least to the most.
        const told=[...new Set(row.places.map(words))];
        const joined=told.length===1 ? told[0] : told.length===2 ? told[0]+", or equally "+told[1] : "in any of "+told.length+" ways";
        // What you get over the answers, as the sentence writes it: where four digits write both ends alike, with the digits
        // it takes to tell them apart.
        const got=row.places.map(place=>place.gets[me]), low=Math.min(...got), high=Math.max(...got);
        const span=row.you!=null ? row.you+(read.unit?" "+read.unit:"") :
          high-low<=1e-9*(1+Math.abs(high)) ? read.amount(low) : number(low)+" to "+read.amount(high);
        // The sentence's words, and where it stopped early or left ties open, the sentence's words for that; then how many
        // answers there are, which only the form says.
        spoken="If "+listed(others.map(read.who))+(others.length>1?" see":" sees")+" your move before answering: to "+
          read.plan(me,view.plan)+(others.length>1?" they answer ":" it answers ")+joined+(row.cut?" (counting stopped early)":"")+
          ", and you get "+span+"."+(row.open_ties && !row.cut?" Where their moves pay them the same, there may be more answers.":"")+
          (many<2?"":others.length===1?" "+many+" answers pay "+read.who(others[0])+" the same.":" After it they can settle in "+many+" ways.");
        strip(t);
      }
      turning("Answer",view.reply||0,row?.places.length||1,i=>{ stop(); view={mode:"answer",plan:view.plan,reply:i}; render(); });
      replay.hidden=!t || !t.steps.length;
      replay.textContent="Replay the turns from "+read.plan(me,view.plan);
    } else if (view.mode==="end") {
      checked(0);
      const way=view.row.ways[view.way||0];
      draw(way.play,{reach:way.reach});
      tell(way.gets,way.gains);
      spoken="With "+view.row.name.replaceAll("_"," ")+" at "+number(view.row.value)+(view.row.ways.length>1?
        ", it can settle in "+view.row.gets.length+" ways; way "+((view.way||0)+1)+" shown":", where it settles")+": you get "+
        read.amount(way.gets[me])+".";
      turning("Way",view.way||0,view.row.ways.length,i=>{ view={...view,way:i}; render(); });
      strip(null);
      replay.hidden=true;
    }
    // A replay's turns change the line quietly. Where it ends is said as any other change is, once it has stopped.
    if (root.classList.contains("os-playing")) {
      say.setAttribute("aria-live","off");
      say.textContent=other||spoken;
    } else speak(other||spoken);
  }
  // What the form says over a world it has nothing for: where it was worked out, and that what it draws is not that world.
  function unworked(moved) {
    const known=moved.length===1 && numbers.find(n=>n.name===moved[0][0]);
    const value=x=>typeof x==="number" ? number(x) : String(x);
    if (known) return "Worked out only at "+known.name.replaceAll("_"," ")+" "+
      listed((known.low<known.high ? [known.low,known.value,known.high] : [known.value]).map(number))+", not at "+value(moved[0][1])+
      ": what is drawn is at "+number(known.value)+". Ask again to see it there.";
    return "Not worked out with "+listed(moved.map(([name,x])=>name.replaceAll("_"," ")+" at "+value(x)))+
      ": what is drawn is as it was asked. Ask again to see it there.";
  }
  // At an end of a range only where it settles was worked out, not what the others do back to each move of yours.
  function unanswered(row) {
    const known=numbers.find(n=>n.name===row.name), name=row.name.replaceAll("_"," ");
    return "What the others do back to your moves was worked out only at "+name+" "+number(known.value)+", not at "+
      number(row.value)+": what is drawn is at "+number(known.value)+". Ask again to see it there.";
  }
  function pick(i) {
    stop();
    chosen=i;
    view=i===0?home():{mode:"answer",plan:mine[i-1],reply:0};
    render();
  }
  // The turns replayed one at a time from the start, then the answer it settles at, or the mix it settles in.
  function play(plan, then) {
    stop();
    const t=turns.find(row=>row.plan===plan);
    if (!t) return;
    // Where a replay ends is what the reader sees picked, so that is what a world going back returns to.
    const rest=()=>{ view={...then,replayed:plan}; chosen=then.mode==="answer"?1+mine.indexOf(then.plan):0; render(); };
    if (still()) { rest(); return; }
    root.classList.add("os-playing");
    let at=-1;
    const next=()=>{
      view={mode:"turn",plan,step:at};
      render();
      if (at<t.steps.length-1) { at++; timer=setTimeout(next,STEP); return; }
      timer=setTimeout(()=>{ stop(); rest(); },REST);
    };
    next();
  }
  replay.addEventListener("click",()=>{
    if (view.mode==="answer") play(view.plan,{mode:"answer",plan:view.plan,reply:0});
    else play(shows.move??firstPlan(),home());
  });
  place.addEventListener("openspiel-move",()=>move());
  function move() {
    if (!turns.length) return;
    play(shows.move??firstPlan(),home());
  }
  // Without a move named in the question, the plan you are likeliest to play where it settles.
  function firstPlan() {
    const at=settled[0]?.place, lane=read.lanes.find(set=>set.side===me);
    if (!at || !lane || !at.play[lane.s]) return mine[0];
    const best=at.play[lane.s].indexOf(Math.max(...at.play[lane.s]));
    return mine.find(plan=>(shows.plans?.[me]?.[plan]||{})[lane.s]===best)??mine[0];
  }
  render();
  return {
    move,
    // The claim's thread: {name: value}, only what the reader moved, and null goes back to what was returned, with the
    // reader's own pick. One number moved alone to an end of its range is looked up. Any other world was not worked out:
    // the form says so, and marks what it draws, whatever the reader then picks, until the world goes back.
    pull(next) {
      stop();
      world=null;
      if (next && typeof next==="object") {
        const moved=Object.entries(next).filter(([name,value])=>{
          const known=numbers.find(n=>n.name===name);
          return !(known && same(value,known.value));
        });
        const end=moved.length===1 && room.find(row=>row.name===moved[0][0] && same(moved[0][1],row.value) && row.ways?.length);
        if (end) world={end};
        else if (moved.length) world={moved};
      }
      view=!world && chosen ? {mode:"answer",plan:mine[chosen-1],reply:0} : home();
      render();
    },
  };
}
