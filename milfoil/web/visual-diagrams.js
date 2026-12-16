import {svg} from "./plot.js";
import {figures, number} from "./visual-kit.js";

// Relationships and quantities take the figure's certainty pen (--mark, class
// mf-mark). Nodes, arrows, guides, selection and hit areas never do.
const ink = "var(--ink)", blue = "var(--blue)", muted = "var(--muted)", paper = "var(--paper)";
const inked = "var(--mark,var(--ink))";
const content = node => (node.classList.add("mf-mark"), node);
const tau = 2 * Math.PI;
let ruler;

// Measure with the same face as the diagram. Shorten only the painted copy.
function lines(value, width, limit, size) {
  ruler ??= document.createElement("canvas").getContext("2d");
  ruler.font = size + "px Finlandica, sans-serif";
  const fits = s => ruler.measureText(s).width <= width - 3;
  const rows = [];
  let rest = value.trim().replace(/\s+/gu, " ");
  while (rest && rows.length < limit) {
    if (fits(rest)) return [...rows, rest];
    const last = rows.length + 1 === limit;
    const chars = Array.from(rest.slice(0, Math.ceil(width) + 1));
    let lo = 0, hi = chars.length;
    while (lo < hi) {
      const n = Math.ceil((lo + hi) / 2);
      if (fits(chars.slice(0, n).join("") + (last ? "…" : ""))) lo = n;
      else hi = n - 1;
    }
    const prefix = chars.slice(0, lo).join("");
    if (last || !prefix) return [...rows, prefix.trimEnd() + "…"];
    const end = prefix.lastIndexOf(" ");
    const row = end > 0 && rest[prefix.length] !== " " ? prefix.slice(0, end) : prefix;
    rows.push(row);
    rest = rest.slice(row.length).trim();
  }
  return rows;
}

function label(g, value, x, y, width, anchor = "start", color = ink, limit = 1, size = 14) {
  if (width < 12) return;
  const rows = lines(value, width, limit, size);
  rows.forEach((s, i) => svg("text", {
    x, y:y + .34 * size + (i - (rows.length-1)/2) * (size+4),
    "text-anchor":anchor, "font-size":size, fill:color, stroke:paper, "stroke-width":3, "paint-order":"stroke"
  }, g, s));
}

// Never ellipsize a magnitude. The inspector retains the full stored value.
function amount(g, value, x, y, width, anchor, color) {
  for (const s of [4, 3, 2, 1].map(digits => figures(value, digits))) {
    if (lines(s,width,1,14)[0] === s) {
      label(g,s,x,y,width,anchor,color);
      return;
    }
  }
}

function itemGroup(ctx, i) {
  const {chart, element, selected, select} = ctx, item = element.items[i];
  const title = [item.label, item.values.map(number).join(" "), item.detail].filter(Boolean).join(" · ");
  const g = svg("g", {role:"button", tabindex:0, "aria-label":title, "aria-pressed":i === selected,
    "data-figure-control":"diagram-" + i, cursor:"pointer"}, chart);
  svg("title", {}, g, title);
  g.onclick = () => select(i);
  g.onkeydown = e => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      select(i);
      chart.querySelector('[data-figure-control="diagram-' + i + '"]')?.focus({preventScroll:true});
    }
  };
  return g;
}

function hit(g, x, y, width, height) {
  svg("rect", {x,y,width,height,fill:"transparent",stroke:"none"}, g);
}
function path(g, d, stroke = ink, weight = 1) {
  return svg("path", {d,stroke,"stroke-width":weight,fill:"none"}, g);
}
function marker(g, cx, cy, active, r = 4) {
  const stroke = active ? blue : ink;
  const node = svg("circle", {cx,cy,r,stroke,fill:paper}, g);
  if (active) svg("circle", {cx,cy,r:r+3,stroke,"stroke-width":1.4}, g);
  return node;
}
function arrow(g, x, y, angle, stroke = ink) {
  svg("path", {d:"M-4 -3L1 0L-4 3",stroke,transform:`translate(${x} ${y}) rotate(${angle*360/tau})`}, g);
}

// The rail folds at the page edge, so the order never depends on reading columns.
function sequence(ctx) {
  const {chart, width, element:{items}, selected} = ctx;
  const n = items.length, cols = Math.min(n, Math.max(2, Math.floor(width / 105)));
  const rows = Math.ceil(n / cols), step = width / cols, single = rows === 1;
  ctx.height(single ? 192 : rows*82);
  const stations = items.map((item, i) => {
    const row = Math.floor(i / cols), col = row%2 ? cols-1-i%cols : i%cols;
    return {x:(col+.5)*step, y:single ? (i%2 ? 117 : 75) : row*82+22};
  });
  stations.forEach(({x, y}, i) => {
    if (!i) return;
    const {x:a,y:b} = stations[i-1];
    if (a === x) {
      const edge = x < width/2 ? 4 : width-4;
      content(path(chart, `M${a} ${b}H${edge}V${y}H${x}`, muted, .7));
      arrow(chart, edge, (b+y)/2, Math.PI/2);
    } else {
      const mid = (a+x)/2;
      content(path(chart, `M${a} ${b}C${mid} ${b} ${mid} ${y} ${x} ${y}`, muted, .7));
      arrow(chart, mid, (b+y)/2, Math.atan2(2*(y-b), x-a));
    }
  });
  stations.forEach(({x,y}, i) => {
    const g = itemGroup(ctx, i), active = i === selected, color = active ? blue : ink;
    const side = single && i%2 === 0 ? -1 : 1;
    hit(g, x-step/2, y+(side<0 ? -59 : -18), step, 77);
    marker(g, x,y,active,13);
    label(g, String(i+1),x,y,26,"middle",color);
    label(g,items[i].label,x,y+side*38,step-18,"middle",color,2);
  });
}

function cycle(ctx) {
  const {chart,width,element:{items},selected} = ctx;
  const half = Math.ceil(items.length/2), cy = Math.max(106, half*24+18), cx = width/2;
  const rx = Math.min(width*.175, cy-25), ry = cy-20;
  ctx.height(2*cy);
  content(svg("ellipse", {cx,cy,rx,ry,stroke:muted,"stroke-width":.7}, chart));
  // Equal spacing along y on each side keeps adjacent labels apart near the poles.
  const angles = items.map((item,i) => i < half ? Math.asin((2*i+1)/half-1)
    : Math.PI + Math.asin((2*(i-half)+1)/(items.length-half)-1));
  angles.forEach((angle,i) => {
    const t = (angle + (angles[i+1] ?? angles[0]+tau))/2;
    arrow(chart,cx+rx*Math.cos(t),cy+ry*Math.sin(t),Math.atan2(ry*Math.cos(t),-rx*Math.sin(t)));
    const g = itemGroup(ctx,i), right = i < half;
    const x = cx+rx*Math.cos(angle), y = cy+ry*Math.sin(angle);
    hit(g,right ? x-10 : 0,y-18,(right ? width-x : x)+10,36);
    marker(g,x,y,i===selected);
    label(g,items[i].label,x+(right ? 15 : -15),y,(right ? width-x : x)-18,
      right ? "start":"end",i===selected ? blue : ink,2);
  });
}

function tree(ctx) {
  const {chart,width,element:{items},selected} = ctx;
  const children = items.map(()=>[]), depth = [0], order = [], focus = new Set();
  for (let i=1;i<items.length;i++) {
    const parent = items[i].links[0];
    children[parent].push(i);
    depth.push(depth[parent]+1);
  }
  for (let i=selected;i!==undefined;i=items[i].links[0]) focus.add(i);
  const levels = Math.max(...depth)+1, column = width/levels;
  const indent = Math.min(42,(width-134)/levels), wide = column >= 106;
  const leaves = children.filter(kids=>!kids.length).length;
  const count = wide ? leaves : items.length;
  const h = Math.max(180,count*(wide ? 56 : 36));
  ctx.height(h);
  const positions = [];
  let leaf = 0;
  function place(i) {
    const row = order.length;
    order.push(i);
    const ys = children[i].map(place);
    const y = !wide ? (row+.5)*h/count : ys.length ? (ys[0]+ys.at(-1))/2 : (leaf++ + .5)*h/count;
    positions[i] = {x:wide ? (depth[i]+.5)*column : 14+depth[i]*indent,y};
    return y;
  }
  place(0);
  // Sibling elbows share part of their stem. Keep the inspected route on top.
  order.filter(i=>!focus.has(i)).concat([...focus]).forEach(i => {
    if (!i) return;
    const {x:a,y:b} = positions[items[i].links[0]], {x,y} = positions[i];
    const mid = (a+x)/2;
    content(path(chart, wide ? `M${a} ${b}C${mid} ${b} ${mid} ${y} ${x} ${y}`
      : `M${a} ${b}V${y-8}Q${a} ${y} ${a+8} ${y}H${x}`,focus.has(i)?blue:muted));
  });
  order.forEach(i => {
    const {x,y} = positions[i], g = itemGroup(ctx,i);
    if (wide) hit(g,x-column/2,y-25,column,44);
    else hit(g,x-10,y-17,width-x+10,34);
    marker(g,x,y,i===selected);
    label(g,items[i].label,wide?x:x+14,wide?y-17:y,wide?column-10:width-x-17,
      wide?"middle":"start",focus.has(i)?blue:ink,wide?1:2);
  });
}

// The point `back` px before the end of a cubic route, with the route's
// heading there, so an arrowhead sits on the curve without measuring the DOM.
function along(p0, p1, p2, p3, back) {
  const at = t => [0, 1].map(k => (1-t)**3*p0[k] + 3*(1-t)**2*t*p1[k] + 3*(1-t)*t*t*p2[k] + t**3*p3[k]);
  const points = Array.from({length:97}, (_, j) => at(j/96)), lengths = [0];
  for (let j = 1; j < points.length; j++)
    lengths.push(lengths[j-1] + Math.hypot(points[j][0]-points[j-1][0], points[j][1]-points[j-1][1]));
  const target = Math.max(0, lengths.at(-1) - back);
  const j = Math.max(1, lengths.findIndex(l => l >= target));
  const [a, b] = [points[j-1], points[j]], f = (target - lengths[j-1]) / ((lengths[j] - lengths[j-1]) || 1);
  return {x:a[0] + f*(b[0]-a[0]), y:a[1] + f*(b[1]-a[1]), angle:Math.atan2(b[1]-a[1], b[0]-a[0])};
}

function decision(ctx) {
  const {chart,width,element:{items},selected} = ctx;
  const x = Math.round(width*.34), room = width-x-20;
  const limit = items.length <= 4 ? 3 : 2;
  const pitch = Math.max(192/items.length, ...items.map(item => 18+20*lines(item.label,room,limit,16).length));
  const h = pitch*items.length, mid = h/2;
  ctx.height(h);
  items.forEach((item,i) => {
    const active = selected === i, y = (i+.5)*pitch, g = itemGroup(ctx,i);
    const d = `M14 ${mid} C${x*.57} ${mid} ${x*.5} ${y} ${x} ${y}`;
    hit(g,x-11,y-pitch/2,width-x+11,pitch);
    content(path(g,d,active ? blue : muted,active ? 1.4 : .7));
    const tip = along([14,mid],[x*.57,mid],[x*.5,y],[x,y],18);
    arrow(g,tip.x,tip.y,tip.angle,active?blue:ink);
    marker(g,x,y,active);
    label(g,item.label,x+16,y,room,"start",active?blue:ink,limit,16);
  });
  marker(chart,14,mid,false,6);
}

function timeline(ctx) {
  const {chart,width,element:{items,unit},selected} = ctx;
  const n = items.length, h = Math.max(200,n*38+8), left = 13, gutter = Math.min(98,width*.27);
  ctx.height(h);
  const positions = items.map((item,i)=>item.values[0] ?? i+1);
  const lo = positions[0], span = positions.at(-1)-lo;
  const ys = positions.map(v=>span ? 24 + (h-48)*((v-lo)/span) : h/2);
  const anchors = [...ys];
  // Move lettering, never the events themselves, to resolve close or simultaneous dates.
  for (let i=1;i<n;i++) anchors[i]=Math.max(anchors[i],anchors[i-1]+37);
  for (let i=n-1;i>=0;i--) anchors[i]=Math.min(anchors[i],i===n-1 ? h-22 : anchors[i+1]-37);
  path(chart,`M${left} 10V${h-10}`,ink);
  const x = width*.17;
  items.forEach((item,i) => {
    const g = itemGroup(ctx,i), y = anchors[i], active = i===selected;
    hit(g,x-4,y-18,width-x+4,36);
    path(g,`M${left} ${ys[i]}L${x-6} ${y}`,active?blue:muted,.7);
    const value = number(positions[i]);
    label(g,unit && item.values.length ? value+" "+unit : value,x,y,gutter-3,"start",active?blue:muted,2);
    label(g,item.label,x+gutter,y,width-x-gutter-4,"start",active?blue:ink,2);
    content(marker(g,left,ys[i],active,3));
  });
}

function venn(ctx) {
  const {chart,width,element:{items},selected} = ctx;
  const r = Math.min(143,(width-16)/3), cx = width/2, cy = r+14;
  ctx.height(2*cy);
  const dy = r*Math.sqrt(3)/2;
  // Each pair of arcs traces the actual hit region, including the shared lens.
  const region = (outer, sweep, back) =>
    `M${cx} ${cy-dy}a${r} ${r} 0 ${outer} ${sweep} 0 ${2*dy}a${r} ${r} 0 0 ${back} 0 ${-2*dy}Z`;
  const paths = [region(1,0,1),region(0,1,1),region(1,1,0)];
  for (const x of [cx-r/2,cx+r/2]) content(svg("circle",{cx:x,cy,r,stroke:inked},chart));
  items.forEach((item,i) => {
    const g = itemGroup(ctx,i), x = cx+(i-1)*r, active = selected===i;
    svg("path",{d:paths[i],fill:"transparent",stroke:active?blue:"none","stroke-width":1.4},g);
    label(g,item.label,x,cy,r-14,"middle",active?blue:ink,3);
    if (active) marker(g,x,cy-39,true,3);
  });
}

function dots(ctx) {
  const {chart,width,element:{items}} = ctx;
  const [yes,total] = items[0].values;
  const ideal = Math.sqrt(total*Math.min(width/280,2));
  const groups = 5*Math.ceil(ideal/5);
  const evenRows = total%groups && groups>10 && total%(groups-5)===0;
  const cols = total <= 10 ? total : evenRows ? groups-5 : groups;
  const rows = Math.ceil(total/cols);
  const slots = n => n + Math.floor((n-1)/5)*.4;
  const pitch = Math.min(34,(width-12)/slots(cols),246/slots(rows));
  const h = Math.max(180,slots(rows)*pitch+62), top = (h-slots(rows)*pitch)/2;
  ctx.height(h);
  const g = itemGroup(ctx,0);
  hit(g,0,0,width,h);
  const offset = i => (i+.5+Math.floor(i/5)*.4)*pitch;
  for (let i=0;i<total;i++) {
    const cx = (width-slots(cols)*pitch)/2 + offset(i%cols), cy = top + offset(Math.floor(i/cols));
    content(svg("circle",{cx,cy,r:pitch*.285,stroke:i<yes?blue:muted,fill:i<yes?blue:"none"},g));
  }
  label(g,`${yes} of ${total} · ${number(yes*100/total)}%`,width/2,h-15,width-8,"middle",blue,1,16);
}

function treemap(ctx) {
  const {chart,width,element:{items},selected} = ctx;
  const h = Math.min(308,Math.max(213,width*.65));
  ctx.height(h);
  const weight = i=>items[i].values[0];
  const order = items.map((_,i)=>i).sort((a,b)=>weight(b)-weight(a));
  const tiles = [];
  // Bisect along the long axis, keeping each tile's area proportional to its weight.
  function divide(list,x,y,w,h) {
    if (list.length===1) {
      tiles[list[0]] = {x,y,w,h};
      return;
    }
    const total = list.reduce((sum,i)=>sum+weight(i),0);
    let sum = weight(list[0]), k = 1;
    while (k<list.length-1 && 2*sum+weight(list[k])<=total) sum += weight(list[k++]);
    const split = sum/total;
    const dx = w>=h ? w*split : 0, dy = w>=h ? 0 : h*split;
    divide(list.slice(0,k),x,y,w>=h ? dx : w,w>=h ? h : dy);
    divide(list.slice(k),x+dx,y+dy,w-dx,h-dy);
  }
  divide(order,3,7,width-6,h-14);
  order.filter(i=>i!==selected).concat(selected).forEach(i => {
    const {x,y,w,h} = tiles[i], active = i===selected, color = active ? blue : ink;
    const g = itemGroup(ctx,i);
    content(svg("rect",{x,y,width:w,height:h,fill:"transparent",stroke:active?blue:inked,"stroke-width":active?1.4:.7},g));
    if (w<22 || h<20) return;
    const room = h>=46 && w>=46;
    if (w>=46) label(g,items[i].label,x+w/2,y+h/2-(room ? 10 : 0),w-10,"middle",color,h>=66?2:1);
    if (room || w<46) amount(g,weight(i),x+w/2,y+h/2+(room ? (h>=66 ? 19 : 10) : 0),w-6,"middle",muted);
  });
}

function funnel(ctx) {
  const {chart,width,element:{items},selected} = ctx;
  const n = items.length, h = Math.max(200,40*n), step = (h-26)/n;
  ctx.height(h);
  const max = items[0].values[0], half = width*.19, cx = width*.565;
  const radii = items.map(item=>half*item.values[0]/max);
  items.forEach((item,i) => {
    const g = itemGroup(ctx,i), y = 13+step*(i+.5), active = selected===i, r = radii[i];
    hit(g,0,y-step/2,width,step);
    if (i) {
      for (const side of [-1,1]) path(g,`M${cx+side*radii[i-1]} ${y-step}L${cx+side*r} ${y}`,muted,.7);
    }
    content(path(g,`M${cx-r} ${y}h${r*2}`,active?blue:inked,active?1.4:1));
    marker(g,cx+r,y,active,3);
    label(g,item.label,3,y,cx-half-12,"start",active?blue:ink,2);
    amount(g,item.values[0],width-3,y,width-cx-half-12,"end",active?blue:ink);
  });
}

function allocation(ctx) {
  const {chart,width,element:{items,unit},selected} = ctx;
  const total = items.reduce((sum,item)=>sum+item.values[0],0);
  const h = Math.max(210,36*items.length+50), top = 38, length = h-top-9;
  const bar = Math.min(65,width*.125), x = Math.min(138,width*.28);
  ctx.height(h);
  label(chart,"Total",3,16,width*.34,"start",muted);
  label(chart,number(total)+(unit?" "+unit:""),width-3,16,width*.64,"end",ink,1,16);
  let y = top;
  items.forEach((item,i) => {
    const g = itemGroup(ctx,i), active = selected===i, v = item.values[0];
    const span = length*v/total, baseline = top+(i+.5)*length/items.length;
    hit(g,x-4,baseline-17,width-x+4,34);
    content(svg("rect",{x:4,y,width:bar,height:span,fill:"transparent",stroke:active?blue:inked,"stroke-width":active?1.4:.7},g));
    path(g,`M${bar+4} ${y+span/2}L${x-9} ${baseline}`,active?blue:muted,.7);
    if (active) marker(g,bar+4,y+span/2,true,2.5);
    label(g,item.label,x,baseline,width*.73-x-3,"start",active?blue:ink,2);
    amount(g,v,width-3,baseline,width*.27-8,"end",active?blue:ink);
    y += span;
  });
}

const render = {sequence, cycle, tree, decision, timeline, venn, dots, treemap, funnel, allocation};

export function renderDiagrams(ctx) {
  render[ctx.element.form](ctx);
}
