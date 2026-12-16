import {svg} from "./plot.js";
import {number} from "./visual-kit.js";

// Each plate is a pure view of the current controls. No simulation clock, random
// state or executable expressions arrive from the agent. A plate's plotted
// output takes the certainty pen (class mf-mark, dashed: every model is an
// illustration). Pictures, reference lines, probes and hatching stay solid.
const ink="var(--ink)", given="var(--blue)", decision="var(--pink)", paper="var(--paper)",
  quiet="var(--muted)", hair="var(--line)", danger="var(--danger)";
const tau=2*Math.PI;
const pct=n=>number(100*n)+"%";
const clamp=n=>Math.min(1,Math.max(0,n));
// Hold the scale still across neighbouring slider settings.
function ceiling(n) {
  const decade=10**Math.floor(Math.log10(Math.max(.01,n)));
  return [1,2,3,5,8,10].find(k=>k*decade>=n)*decade;
}
const scale=(a,b,c,d)=>v=>c+(v-a)/(b-a||1)*(d-c);
const point=(x,y)=>x.toFixed(2)+" "+y.toFixed(2);
const samples=(n,fn)=>Array.from({length:n+1},(_,i)=>fn(i/n));
const curve=(x,y,n=128)=>"M"+samples(n,u=>point(x(u),y(u))).join("L");
const content=node=>(node.classList.add("mf-mark"),node);
let measure;

function plate({width:w,chart,element:e,height},h) {
  height(h);
  const font=w<365?12.5:14;
  const path=(d,stroke=ink,weight=1,dash="",fill="none")=>
    svg("path",{d,stroke,fill,"stroke-width":weight,"stroke-dasharray":dash||"none"},chart);
  const circle=(cx,cy,r,stroke=ink,fill=paper,weight=1)=>
    svg("circle",{cx,cy,r,fill,stroke,"stroke-width":weight},chart);
  function label(x,y,value,anchor="start",fill=ink,space=w-12,size=font) {
    measure??=document.createElement("canvas").getContext("2d");
    measure.font=size+"px Finlandica,sans-serif";
    const text=String(value);
    let shown=text;
    if (measure.measureText(text).width>space) {
      let count=Math.min(text.length,Math.floor(space/3));
      while (count>0 && measure.measureText(text.slice(0,count)+"…").width>space) count--;
      shown=text.slice(0,count)+"…";
    }
    const node=svg("text",{x,y,"font-size":size,fill,stroke:paper,"stroke-width":4,
      "paint-order":"stroke","text-anchor":anchor},chart,shown);
    if (shown!==text) svg("title",{},node,text);
    return node;
  }
  function result(name,value) {
    label(5,23,name,"start",quiet,w*.47);
    label(w-5,23,value,"end",ink,w*.48,w<365?18:22);
    chart.setAttribute("aria-label",e.title+". "+name+" "+value);
  }
  function ruler(left,right,bottom,start,end,title) {
    path(`M${left} ${bottom}v5m0 -5H${right}v5`,quiet,.7);
    label(left,bottom+22,start,"start",quiet,(right-left)*.26);
    label(right,bottom+22,end,"end",quiet,(right-left)*.26);
    label((left+right)/2,bottom+22,title,"middle",quiet,(right-left)*.46);
  }
  function probe(x,y,bottom) {
    path(`M${x} ${bottom}V${y}`,decision,1.4);
    circle(x,y,4.5,decision,paper,2);
  }
  return {w,h,path,circle,label,result,ruler,probe,unit:v=>number(v)+(e.unit?" "+e.unit:"")};
}

function balance(ctx, p, parameters) {
  const [initial, inlet, outlet, duration] = parameters;
  const {w,path,circle,label,result,unit}=plate(ctx,260);
  const volume=t=>Math.max(0,initial+(inlet-outlet)*t);
  const t=p*duration, now=volume(t), delivered=now?outlet:Math.min(inlet,outlet);
  const half=Math.min(134,w*.257), l=w/2-half, r=w/2+half, floor=208;
  const level=scale(0,ceiling(Math.max(initial,volume(duration))),floor,78);
  const y=level(now), x=l+half*.45;
  result("Stored at "+number(t)+" s",unit(now));
  // Horizontal level lines stay fixed to the vessel while the meniscus moves.
  for (let b=floor-6;b>y+3;b-=6) path(`M${l+4} ${b}H${r-4}`,hair,.7);
  path(`M${l} 65V${floor}H${r}V65`,ink,1.4);
  path(`M${l} ${level(initial)}H${r}`,quiet,.7);
  path(`M${l} ${y}H${r}m0 0h8`,decision,2);
  circle(r,y,3.8,decision,paper,1.7);
  for (let i=0;i<11;i++) path(`M${l-1} ${floor-13*i}h${i%5?-4:-9}`,quiet,.7);
  const end=w-8;
  path(`M8 40H${x+4}v24m-8 0V48H8M${r} 190H${end}m0 8H${r}`,ink,1);
  if (inlet) {
    const span=y-64;
    path(`M${x} 64v${span}`,given,.7);
    for(let d=(t*inlet*7)%16;d<span;d+=16) circle(x,64+d,1.9,given,given);
  }
  if (delivered) {
    for(let d=(t*delivered*7)%14;d<end-r;d+=14) circle(r+d,194,1.9,given,given);
  }
  label(8,72,"In","start",quiet,l-12);
  label(8,90,number(inlet)+"/s","start",given,l-12);
  label(r,58,"Start "+unit(initial),"end",quiet,r-x-10);
  label(end,160,"Out","end",quiet,w-r-10);
  label(end,178,number(delivered)+"/s","end",given,w-r-10);
  label(w/2,240,delivered<outlet?"Empty · outflow limited by supply":
    "Net flow  "+(inlet>outlet?"+":"")+unit(inlet-outlet)+"/s","middle",quiet);
}

function queue(ctx,p,[arrival,service]) {
  const {w,path,label,result,probe,ruler}=plate(ctx,252);
  const load=arrival/service, stable=load<1, base=1000/service;
  const delay=stable?1000/(service-arrival):Infinity;
  result("Time in system",stable?number(delay)+" ms":"Unstable");
  const x=scale(0,1.3,9,w-9), cap=Math.max(15*base,stable?delay*1.1:0);
  const y=scale(0,cap,203,50), edge=x(1);
  path(`M${edge} 43H${w-9}V203H${edge}Z`,"none",0,"",danger);
  path(`M${edge} 43V203`,quiet,.7);
  // Trace the inverse response to approach the asymptote without sampling it.
  const wait=u=>base+(cap-base)*u*u;
  content(path(curve(u=>x(1-base/wait(u)),u=>y(wait(u))),ink,1.4));
  if (stable) probe(x(load),y(delay),203);
  else {
    const marker=x(Math.min(load,1.3));
    path(`M${marker} 43V203`,decision,2);
    if (load>1.3) path(`M${marker-7} 190l7 6 -7 6`,decision,2);
  }
  label(9,58,"Load  "+pct(load),"start",given,edge-21);
  label(9,80,"Service  "+number(service)+"/s","start",quiet,edge-21);
  label(edge+7,111,"No steady","start",ink,w-edge-9,12.5);
  label(edge+7,126,"state","start",ink,w-edge-9,12.5);
  ruler(9,w-9,203,"0%","130%","Utilization");
  label(edge-5,191,"100%","end");
}

function oscillator(ctx,p,[amplitude,frequency,damping]) {
  const {w,path,circle,label,result,ruler,probe,unit}=plate(ctx,266);
  const envelope=t=>amplitude*Math.exp(-damping*t);
  const displacement=t=>envelope(t)*Math.cos(tau*frequency*t);
  const pivot=w<380?26:44, x=scale(0,4,2*pivot+9,w-10);
  const extent=ceiling(amplitude);
  const y=v=>136-v*67/extent, t=4*p, b=y(displacement(t));
  result(ctx.element.y_label||"Displacement",unit(displacement(t)));
  path(`M${pivot-18} 45h36`,ink,1.4);
  for (let i=-16;i<=16;i+=8) path(`M${pivot+i} 45l5 -6`,quiet,.7);
  const coil=scale(0,11,50,b-11);
  const turns=Array.from({length:10},(_,i)=>point(pivot+(i%2?10:-10),coil(i+1)));
  path(`M${pivot} 45V50L${turns.join("L")}L${pivot} ${b-11}V${b}`);
  path(`M${x(0)} 136H${x(4)}`,quiet,.7);
  for (const sign of [-1,1]) content(path(curve(u=>x(4*u),u=>y(sign*envelope(4*u))),given,.85));
  content(path(curve(u=>x(4*u),u=>y(displacement(4*u)),Math.max(160,Math.ceil(frequency*96))),ink,1.3));
  path(`M${pivot} ${b}H${x(t)}`,decision,.7);
  circle(pivot,b,8,ink,paper,1.5);
  circle(pivot,b,2.4,decision,decision);
  probe(x(t),b,224);
  label(x(0),47,"Envelope ±"+number(envelope(t)),"start",given,(x(4)-x(0))*.65);
  label(x(4),47,number(t)+" s","end",quiet,(x(4)-x(0))*.32);
  ruler(x(0),x(4),224,"0","4 s",ctx.element.x_label||"Time");
}

function cooling(ctx,p,[initial,ambient,rate]) {
  const {w,path,circle,label,result,ruler,probe,unit}=plate(ctx,267);
  const temperature=t=>ambient+(initial-ambient)*Math.exp(-rate*t);
  const t=p*10, value=temperature(t);
  const min=Math.min(initial,ambient), max=Math.max(initial,ambient);
  const x=scale(0,10,57,w-10), y=min===max?()=>134:scale(min,max,195,70);
  result("At "+number(t)+" s",unit(value));
  path("M19 190V60a5 5 0 0 1 10 0V190a11 11 0 1 1-10 0",ink,1.4);
  path(`M24 199V${y(value)}`,decision,2);
  circle(24,200,6,decision);
  for (let k=0;k<=10;k++) path(`M34 ${70+k*12.5}h${k%5?4:9}`,quiet,.7);
  path(`M${x(0)} ${y(ambient)}H${x(10)}`,quiet,.7);
  content(path(curve(u=>x(10*u),u=>y(temperature(10*u))),ink,1.4));
  path(`M24 ${y(value)}H${x(t)}`,decision,.7);
  probe(x(t),y(value),226);
  label(x(0),48,"Initial "+unit(initial),"start",quiet,(w-67)*.48);
  label(x(10),48,"Ambient "+unit(ambient),"end",given,(w-67)*.49);
  ruler(x(0),x(10),226,"0","10 s",ctx.element.x_label||"Time");
}

function sampling(ctx,p,[frequency,rate]) {
  const {w,path,circle,label,result,ruler}=plate(ctx,273);
  const alias=frequency-rate*Math.round(frequency/rate);
  // A sine starting at phase zero vanishes at every half-rate multiple.
  const nulls=frequency>0 && Number.isInteger(2*frequency/rate);
  const folded=nulls?0:alias, x=scale(0,1,9,w-9);
  result(number(rate)+" samples/s",nulls?"All read 0":frequency<rate/2?"Resolved":"Aliased");
  const wave=(f,t)=>30*Math.sin(tau*f*t);
  for (const [cy,f,text] of [[85,frequency,"Signal"],[179,folded,"Apparent"]]) {
    path(`M9 ${cy}H${w-9}`,quiet,.7);
    content(path(curve(x,u=>cy-wave(f,u),Math.max(120,Math.ceil(24*Math.abs(f)))),text==="Signal"?ink:given,1.2));
    for (let k=0;k<=rate;k++) {
      const t=k/rate;
      circle(x(t),cy-wave(frequency,t),rate>w/10?1.65:2.55,t<=p?ink:quiet,paper);
    }
    label(9,47+cy-85,text+"  "+number(Math.abs(f))+" Hz");
  }
  path(`M${x(p)} 53V215`,decision,1.25);
  for (const [cy,f] of [[85,frequency],[179,folded]]) circle(x(p),cy-wave(f,p),3.7,decision,paper,1.7);
  label(w-9,47,number(p)+" s","end",quiet);
  ruler(9,w-9,231,"0","1 s",ctx.element.x_label||"Time");
}

function growth(ctx,p,[initial,rate,capacity]) {
  const {w,path,circle,label,result,ruler,probe,unit}=plate(ctx,264);
  const population=t=>initial*capacity/(initial+(capacity-initial)*Math.exp(-rate*t));
  const t=p*10, value=population(t), max=Math.max(initial,capacity);
  result(ctx.element.y_label||"Population",unit(value));
  const radius=Math.min(70,w*.154), cx=radius+7, cy=137;
  const x=scale(0,10,2*cx+10,w-10), y=scale(0,max,220,68);
  // Equal areas correspond to equal populations, including declines above capacity.
  const count=140, extent=radius*Math.sqrt(value/max);
  for(let i=0;i<count*value/max;i++) {
    const r=radius*Math.sqrt((i+.5)/count);
    if (r>extent) break;
    const theta=i*Math.PI*(3-Math.sqrt(5));
    circle(cx+r*Math.cos(theta),cy+r*Math.sin(theta),radius/42,given,given,.45);
  }
  circle(cx,cy,radius*Math.sqrt(capacity/max),quiet,"none",.7);
  circle(cx,cy,extent,decision,"none",1.4);
  path(`M${x(0)} ${y(capacity)}H${x(10)}`,quiet,.7);
  content(path(curve(u=>x(10*u),u=>y(population(10*u))),ink,1.4));
  probe(x(t),y(value),220);
  label(cx,45,pct(value/capacity),"middle",given,2*radius);
  label(x(0),45,"Capacity "+unit(capacity),"start",quiet,x(10)-x(0));
  ruler(x(0),x(10),220,"0","10",ctx.element.x_label||"Time");
}

function bayes(ctx,p,[prevalence,sensitivity,specificity]) {
  const {w,path,label,result}=plate(ctx,255);
  const tp=prevalence*sensitivity, fp=(1-prevalence)*(1-specificity), total=tp+fp;
  result("Given a positive",total?pct(tp/total):"Undefined");
  const left=8,right=w-8,mid=left+(right-left)*prevalence,top=69,bottom=162;
  // A unit-area mosaic partitions prior mass horizontally and test outcomes
  // vertically. Diagonal hatching marks positive outcomes in each population.
  label(left,52,"Condition  "+pct(prevalence),"start",given,w*.46);
  label(right,52,"Absent  "+pct(1-prevalence),"end",quiet,w*.46);
  for (const [a,b,f] of [[left,mid,sensitivity],[mid,right,1-specificity]]) {
    const y=top+f*(bottom-top);
    if (a===b) continue;
    let d="";
    for (let i=3;i<b-a+y-top;i+=3*Math.SQRT2) {
      const start=Math.max(0,i-(y-top)), end=Math.min(i,b-a);
      d+="M"+point(a+start,top+i-start)+"L"+point(a+end,top+i-end);
    }
    if (f>0) path(d,ink,.7);
    content(path(`M${a} ${y}H${b}`,ink));
  }
  path(`M${left} ${top}H${right}V${bottom}H${left}ZM${mid} ${top}V${bottom}`,quiet,.8);
  label(left,185,"True +  "+pct(tp),"start",given,w*.46);
  label(right,185,"False +  "+pct(fp),"end",quiet,w*.46);
  if (total) {
    const split=left+(right-left)*tp/total;
    path(`M${left} 203v6H${split}v-6`,decision,2);
    path(`M${split} 209H${right}v-6`,quiet,1);
    label(w/2,235,"True positives among all positives","middle");
  } else label(w/2,224,"No positive results are possible","middle",quiet);
}

function threshold(ctx,p,[intercept,slope,limit]) {
  const {w,path,label,result,ruler,probe,unit}=plate(ctx,275);
  const response=x=>intercept+slope*x;
  const t=10*p, value=response(t);
  const lo=Math.min(intercept,response(10),limit), hi=Math.max(intercept,response(10),limit);
  const x=scale(0,10,10,w-10), y=hi===lo?()=>142:scale(lo,hi,212,69);
  const hit=slope?(limit-intercept)/slope:NaN;
  result((ctx.element.x_label||"x")+" = "+number(t),unit(value));
  if (hi>limit) path(`M10 60H${w-10}V${y(limit)}H10Z`,"none",0,"",danger);
  path(`M10 ${y(limit)}H${w-10}`,quiet,.7);
  content(path(`M10 ${y(intercept)}L${x(10)} ${y(response(10))}`,ink,1.4));
  if (hit>=0 && hit<=10) path(`M${x(hit)} ${y(limit)}V232`,given,.7);
  probe(x(t),y(value),232);
  label(10,48,"Limit  "+unit(limit),"start",quiet,w*.46);
  const note=hit>=0 && hit<=10?"At x = "+number(hit):lo===hi?"On the limit":
    hi===limit?"Always below":"Always above";
  label(w-10,48,note,"end",given,w*.46);
  ruler(10,w-10,232,"0","10",value>limit?"Above limit":value<limit?"Below limit":"At limit");
}

let nextPattern=0;
const patterns=new WeakMap();
function diffusion(ctx,p,[diffusivity,elapsed]) {
  const {w,path,label,result,ruler,unit}=plate(ctx,265);
  const t=p*elapsed, sigma=Math.sqrt(2*diffusivity*t), final=Math.sqrt(2*diffusivity*elapsed);
  const half=ceiling(3.2*final);
  const x=scale(-half,half,10,w-10), bottom=218;
  result("Spread σ",unit(sigma));
  if (sigma>0) {
    // Sample in standard deviations so a narrow early peak cannot disappear.
    // Both density curves share a vertical scale fitted to the current peak.
    const gain=145*sigma/(1+.38*sigma/final);
    const y=(z,s)=>bottom-gain/s*Math.exp(-.5*(z/s)**2);
    const profile=(s,span=Math.min(half,5*s))=>
      curve(u=>x((2*u-1)*span),u=>y((2*u-1)*span,s),160);
    if (!patterns.has(ctx.chart)) patterns.set(ctx.chart,"mf-density-"+(++nextPattern));
    const id=patterns.get(ctx.chart);
    const hatch=svg("pattern",{id,patternUnits:"userSpaceOnUse",width:3,height:3,
      patternTransform:"rotate(45)"},svg("defs",{},ctx.chart));
    svg("path",{d:"M1 0V3",stroke:ink,"stroke-width":.7},hatch);
    path(profile(sigma,sigma)+"V"+bottom+"H"+x(-sigma)+"Z","none",0,"",`url(#${id})`);
    content(path(profile(final),given,.9));
    content(path(profile(sigma),ink,1.4));
    for (const z of [-sigma,sigma]) path(`M${x(z)} ${y(z,sigma)}V${bottom}`,decision,1.5);
    label(w/2,47,"68.27% within one σ","middle",quiet);
  } else {
    content(path(`M${w/2} ${bottom}V67m-5 7l5 -7 5 7`,ink,1.4));
    label(w/2,47,"Point source","middle",quiet);
  }
  ruler(10,w-10,bottom,number(-half),number(half),ctx.element.x_label||"Position");
}

function tradeoff(ctx,p,[weight]) {
  const {items}=ctx.element, step=Math.max(20,Math.min(32,240/items.length));
  const chartH=Math.max(156,step*items.length), y0=55, bottom=y0+chartH;
  const {w,path,circle,label,result}=plate(ctx,bottom+33);
  const score=item=>weight*item.values[0]+(1-weight)*item.values[1];
  const order=items.map((item,i)=>({i,item,v:score(item)})).sort((a,b)=>b.v-a.v);
  const x=scale(0,1,9,w*.43), y=scale(0,100,bottom-10,y0+10), offset=w*.56;
  result("Weight of A",pct(weight));
  label(x(0),45,"B","start",quiet);
  label(x(1),45,"A","end",quiet);
  label(w-5,45,"Score","end",quiet);
  for (const {item,i} of order) {
    content(path(`M${x(0)} ${y(item.values[1])}L${x(1)} ${y(item.values[0])}`,i===ctx.selected?given:quiet,i===ctx.selected?1.6:.8));
  }
  path(`M${x(weight)} ${y0}V${bottom}`,decision,1.4);
  order.forEach(({i,item,v},rank)=>{
    const row=y0+chartH*(rank+.5)/order.length;
    const pen=v===order[0].v?decision:i===ctx.selected?given:ink;
    const at=x(weight), b=y(v);
    path(`M${at} ${b}C${x(1)+7} ${b} ${x(1)+14} ${row} ${offset-6} ${row}`,pen,.7);
    circle(at,b,3.2,pen,paper,1.5);
    label(offset,row+4,item.label,"start",i===ctx.selected?given:ink,w-offset-56);
    label(w-5,row+4,number(v),"end",ink,43);
    const hit=svg("rect",{x:offset-5,y:row-step/2,width:w-offset+5,height:step,
      stroke:"none",fill:"transparent",cursor:"pointer"},ctx.chart);
    hit.onclick=()=>ctx.select(i);
    svg("title",{},hit,item.label+" · "+number(v));
  });
  label(9,bottom+20,"0","start",quiet);
  label(w-5,bottom+20,"Score = "+number(weight)+" A + "+number(1-weight)+" B","end",quiet,w-38);
}

const labs={balance,queue,oscillator,cooling,sampling,growth,bayes,threshold,diffusion,tradeoff};

export function renderLab(ctx) {
  labs[ctx.element.form](ctx,clamp(ctx.progress/100),ctx.parameters);
}
