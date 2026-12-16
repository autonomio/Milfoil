import {svg, number} from "./plot.js";

// Marks that carry data take the figure's certainty pen (--mark, class mf-mark).
// Guides, axes, hatching, selection and hit areas never do.
const ink = "var(--ink)", given = "var(--blue)", muted = "var(--muted)", paper = "var(--paper)";
const inked = "var(--mark,var(--ink))";
const content = node => (node.classList.add("mf-mark"), node);
const extent = values => [Math.min(...values), Math.max(...values)];
const scale = ([lo, hi], start, end) => v =>
  lo === hi ? (start + end) / 2 : start + (end - start) * ((v - lo) / (hi - lo));
const series = points => "M" + points.map(p => p.join(",")).join("L");
const signed = v => (v > 0 ? "+" : "") + number(v);
const percent = v => number(100 * v) + "%";

// Move lettering rather than data when adjacent endpoints are close.
function spread(ys, top, bottom) {
  const pos = [], order = ys.map((_, i) => i).sort((a,b) => ys[a] - ys[b]);
  const gap = Math.min(18, (bottom - top) / Math.max(1, ys.length - 1));
  let next = top;
  for (const [k,i] of order.entries()) {
    pos[i] = Math.min(bottom - (ys.length - k - 1) * gap, Math.max(next, ys[i]));
    next = pos[i] + gap;
  }
  return pos;
}

let hatchId = 0, ruler;

export function renderData({chart, width:w, element, selected, select, progress = 100, height, available=302}) {
  const {form, items, labels, x_label, y_label, unit} = element;
  const n = items.length, data = items.map(d => d.values), active = items[selected];
  const tight = w < 420, size = tight ? 12.5 : 14;
  const pen = i => i === selected ? given : ink;
  const markPen = i => i === selected ? given : inked;
  const path = (parent, d, stroke = ink, weight = 1, extra = {}) =>
    svg("path", {d, stroke, "stroke-width":weight, fill:"none", ...extra}, parent);
  const point = (parent, cx, cy, r, stroke, weight = 1) =>
    svg("circle", {cx, cy, r, stroke, "stroke-width":weight, fill:paper}, parent);
  const hit = (parent, x, y, width, height) =>
    svg("rect", {x, y, width, height, fill:"transparent", stroke:"none"}, parent);
  ruler ??= document.createElement("canvas").getContext("2d");
  ruler.font = size + "px Finlandica,sans-serif";
  // Canvas measures proportional digits. Finlandica's tabular figures are 0.7 em.
  const length = text => ruler.measureText(text.replace(/[0-9%]/g,"")).width
    + (text.match(/[0-9%]/g)?.length || 0) * size * .7;
  function fit(text, limit) {
    if (length(text) <= limit) return text;
    if (/^[+-]?[0-9.]+(?:e[+-]?\d+)?%?$/.test(text)) {
      for (let digits = 3; digits >= 0; digits--) {
        const label = (text.startsWith("+") ? "+" : "") + parseFloat(text).toExponential(digits)
          .replace("e+","e") + (text.endsWith("%") ? "%" : "");
        if (length(label) <= limit) return label;
      }
      return "";
    }
    const chars = Array.from(text);
    let lo = 0, hi = chars.length;
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2);
      if (length(chars.slice(0,mid).join("") + "…") <= limit) lo = mid;
      else hi = mid - 1;
    }
    return lo ? chars.slice(0,lo).join("") + "…" : "";
  }
  function text(parent, x, y, value, anchor = "start", fill = muted, limit = w) {
    const label = fit(String(value), limit);
    if (!label) return;
    svg("text", {x, y:y+size*.33, "text-anchor":anchor, fill,
      "font-size":size, "font-family":"Finlandica,sans-serif", "font-variant":"tabular-nums",
      stroke:paper, "stroke-width":4,
      "paint-order":"stroke", "pointer-events":"none"}, parent, label);
  }
  function item(i) {
    const g = svg("g", {cursor:"pointer"}, chart);
    svg("title", {}, g, items[i].label + " · " + data[i].map(number).join(", "));
    g.onclick = () => select(i);
    return g;
  }
  function ends(x0, x1, y, left, right) {
    if (left === right) {
      text(chart, (x0+x1)/2, y, left, "middle", muted, x1-x0);
      return;
    }
    const half = (x1 - x0) / 2 - 4;
    text(chart, x0, y, left, "start", muted, half);
    text(chart, x1, y, right, "end", muted, half);
  }
  function bracket(parent, a, b, y, stroke, weight = 1) {
    return path(parent, `M${a} ${y-5}v10M${a} ${y}H${b}M${b} ${y-5}v10`, stroke, weight);
  }

  if (["bars", "interval", "box", "waterfall"].includes(form)) {
    const cumulative = form === "waterfall", bars = form === "bars";
    const sums = [0];
    if (cumulative) for (const [delta] of data) sums.push(sums.at(-1) + delta);
    const domain = extent(cumulative ? sums : bars ? [0, ...data.flat()] : data.flat());
    const rows = n + Number(cumulative), step = Math.max(27, Math.min(47, 238 / rows));
    const top = 33, bottom = top + rows * step;
    const readouts = data.map(v => number(v[Math.floor(v.length/2)]));
    if (cumulative) readouts.push(number(sums.at(-1)));
    const left = Math.min(w * .3, Math.max(48, ...items.map(d => length(d.label) + 12)));
    const right = w - Math.min(w * .26, Math.max(44, ...readouts.map(v => length(v) + 16)));
    const x = scale(domain, left, right);
    height(bottom + 8);
    ends(left, right, 12, number(domain[0]), number(domain[1]));
    text(chart, w-2, 12, unit, "end", muted, w-right-6);
    path(chart, `M${left} ${top}v-5H${right}v5`, muted, .7);
    if (bars || cumulative) path(chart, `M${x(0)} ${top}V${bottom}`, muted, .7);
    for (let i=0; i<rows; i++) {
      const total = i === n, g = total ? chart : item(i), y = top + (i + .5) * step;
      const stroke = pen(i), weight = i === selected || total ? 1.8 : 1, drawn = markPen(i);
      const v = data[i], label = total ? "Net" : items[i].label;
      const result = cumulative && !total ? signed(v[0]) : readouts[i];
      text(g, 1, y, label, "start", stroke, left-12);
      text(g, w-2, y, result, "end", stroke, w-right-8);
      if (bars || cumulative) {
        const a = x(cumulative && !total ? sums[i] : 0);
        const b = x(total ? sums.at(-1) : cumulative ? sums[i+1] : v[0]);
        if (cumulative && !total && i+1<n) {
          path(g, `M${b} ${y+5}v${step-10}`, muted, .5);
        }
        if (a === b) content(point(g, a, y, 3, drawn, weight));
        else if (cumulative && !total) {
          const shoulder = b - Math.sign(b-a)*Math.min(5, Math.abs(b-a));
          content(path(g, `M${a} ${y-5}H${shoulder}L${b} ${y}L${shoulder} ${y+5}H${a}Z`, drawn, weight));
        } else content(path(g, `M${a} ${y-5}H${b}v10H${a}Z`, drawn, weight));
        if (total) path(g, `M1 ${y-step/2}H${w-2}`, muted, .7);
      } else {
        const limits = v.map(x);
        content(bracket(g, limits[0], limits.at(-1), y, drawn, weight));
        if (form === "box") {
          content(svg("rect", {x:limits[1], y:y-8, width:limits[3]-limits[1], height:16,
            fill:paper, stroke:drawn, "stroke-width":weight}, g));
          content(path(g, `M${limits[2]} ${y-8}v16`, drawn, 2));
        } else content(point(g, limits[1], y, 4, drawn, weight));
      }
      if (!total) hit(g, 0, y-step/2, w, step);
    }
    return;
  }

  if (form === "slope") {
    const left = w*.35, right = w*.72, bottom = Math.max(225, n*19 + 28);
    height(bottom + 16);
    ends(1, w-2, 12, labels[0] || x_label || "Before", labels[1] || y_label || "After");
    const y = scale(extent(data.flat()), bottom, 39);
    const a = spread(data.map(v=>y(v[0])), 39, bottom), b = spread(data.map(v=>y(v[1])), 39, bottom);
    for (const i of data.keys()) {
      if (i === selected) continue;
      slope(i);
    }
    slope(selected);
    function slope(i) {
      const g = item(i), [v0,v1] = data[i], stroke = pen(i);
      const l = y(v0), r = y(v1);
      const d = `M${left-11} ${a[i]}L${left} ${l}L${right} ${r}L${right+11} ${b[i]}`;
      path(g, d, "transparent", 12);
      content(path(g, d, i === selected ? given : muted, i === selected ? 2 : 1));
      content(point(g, left, l, 3, markPen(i)));
      content(point(g, right, r, 3, markPen(i)));
      const value = number(v0);
      text(g, 1, a[i], items[i].label, "start", stroke, left-22-length(value));
      text(g, left-15, a[i], value, "end", stroke, left-18);
      const change = " (" + signed(v1-v0) + ")";
      const end = number(v1);
      text(g, right+15, b[i], length(end+change) < w-right-17 ? end+change : end, "start", stroke, w-right-17);
      hit(g, 0, a[i]-8, left-10, 16);
      hit(g, right+10, b[i]-8, w-right-10, 16);
    }
    return;
  }

  if (form === "heatmap") {
    const left = Math.min(w*.28, Math.max(...items.map(d => length(d.label)+12)));
    const cols = data[0].length, dx = (w-left-3)/cols, dy = Math.max(22,Math.min(42,232/n));
    const [lo,hi] = extent(data.flat()), shade = scale([lo,hi], .14, 1);
    height(37+n*dy+26);
    const stride = Math.max(1, Math.ceil((labels.length ? 45 : 23) / dx));
    for (let j=0; j<cols; j+=stride) {
      const center = left + (j+.5)*dx;
      const space = Math.min(dx*stride, 2*(w-center));
      text(chart, center, 14, labels[j] || String(j+1), "middle", muted, space-3);
    }
    data.forEach((v,i) => {
      const g = item(i), y = 31 + (i+.5)*dy;
      text(g, 1, y, items[i].label, "start", pen(i), left-10);
      v.forEach((value,j) => {
        const x = left + j*dx, gap = Math.min(3,dx*.14);
        const pattern = [];
        for (let pos = gap; pos < dx-gap; pos+=3) pattern.push(`M${x+pos} ${y-dy/2+3}v${dy-6}`);
        path(g, pattern.join(""), markPen(i), 1.5, {opacity:shade(value)});
        const num = number(value);
        if (length(num)+12 < dx) text(g, x+dx/2, y, num, "middle", pen(i));
      });
      if (i===selected) path(g, `M${left-6} ${y-dy/2+3}v${dy-6}`, given, 2);
      hit(g, 0, y-dy/2, w, dy);
    });
    ends(left,w-2,46+n*dy,"Faint · "+number(lo),"Dense · "+number(hi));
    return;
  }

  // Point and trace diagrams share a ruler and direct labels at the data.
  const line = form === "line", band = form === "band", hist = form === "histogram";
  const pareto = form === "pareto", calibration = form === "calibration";
  const count = line ? data[0].length : n;
  const format = calibration ? percent : number;
  const caption = j => labels[j] || (band ? items[j].label : String(j+1));
  const step = hist ? data[0][1] - data[0][0] : 0;
  const unequal = hist && data.some(v => Math.abs(v[1]-v[0]-step)>Math.abs(step)*1e-8);
  const frequencies = hist ? data.map(([a,b,value]) => unequal ? value/(b-a) : value) : [];
  if (!frequencies.every(Number.isFinite)) {
    height(45);
    text(chart, 1, 21, "Bin density is out of range.");
    return;
  }
  const xs = calibration ? [0,1] : line || band ? [0,count-1] :
    extent(hist ? data.flatMap(v=>v.slice(0,2)) : data.map(v=>v[0]));
  const ys = calibration ? [0,1] : hist ? [0,Math.max(...frequencies) || 1] :
    extent(line || band ? data.flat() : data.map(v=>v[1]));
  const top = 42, bottom = tight ? 214 : Math.max(164,Math.min(394,available-52));
  const left = Math.min(w*.25, Math.max(32, ...ys.map(v => length(format(v))+12)));
  const right = w - (line && n>1 ? Math.min(w*.24,112) : 11);
  const x = scale(xs,left,right), y = scale(ys,bottom,top);
  height(bottom + 52);
  const yTitle = unequal ? "Count per unit" : y_label || (hist ? "Count" : calibration ? "Observed" : "");
  const axisTitle = [yTitle,hist || calibration ? "" : unit].filter(Boolean).join(" · ");
  const efficient = i => !data.some(([a,b]) =>
    a<=data[i][0] && b>=data[i][1] && (a<data[i][0] || b>data[i][1]));
  const status = pareto ? (efficient(selected) ? "On frontier" : "Dominated") : "";
  text(chart, 1, 12, axisTitle, "start", muted, w-length(status)-10);
  if (status) text(chart, w-2, 12, status, "end", given);
  path(chart, `M${left} ${top-5}V${bottom+6}H${right}`, muted, .8);
  for (const v of new Set(ys)) text(chart, left-7, y(v), format(v), "end", muted, left-8);
  if (ys[0]<0 && ys[1]>0) path(chart, `M${left} ${y(0)}H${right}`, muted, .5);
  ends(left,right,bottom+20,...xs.map(line || band ? caption : format));
  const xTitle = [x_label || (calibration ? "Predicted" : ""),hist ? unit : ""].filter(Boolean).join(" · ");
  text(chart, right, bottom+40, xTitle, "end", muted, right-2);

  const order = [...data.keys()].filter(i=>i!==selected).concat(selected);
  if (line) {
    const sample = Math.round(progress*(count-1)/100);
    const shown = n<=10 ? order : [selected];
    const endY = spread(shown.map(i => y(data[i].at(-1))), top, bottom);
    path(chart, `M${x(sample)} ${top-6}V${bottom+6}`, given, .7);
    for (const i of order) {
      const v = data[i], g = item(i), stroke = pen(i);
      const points = v.map((a,j) => [x(j),y(a)]);
      path(g, series(points), "transparent", 12);
      content(path(g, series(points), markPen(i), i === selected ? 2 : 1, {opacity:i === selected ? 1 : .65}));
      if (count < 13) for (const [cx,cy] of points) content(point(g,cx,cy,2.4,markPen(i)));
      point(g, x(sample), y(v[sample]), i === selected ? 4.5 : 3, stroke, 1.5);
      const k = shown.indexOf(i);
      if (k>=0 && n>1) {
        path(g, `M${right+2} ${points.at(-1)[1]}L${right+9} ${endY[k]}`, stroke,.7);
        text(g, right+12, endY[k], items[i].label, "start", stroke, w-right-14);
      }
    }
    const value = active.values[sample];
    const anchor = x(sample) > (left+right)/2 ? "end" : "start";
    text(chart, x(sample)+(anchor==="end"?-6:6), y(value)-12, caption(sample)+" · "+number(value),
      anchor, given, Math.max(right-x(sample),x(sample)-left)-8);
    return;
  }
  if (band) {
    const id = "mf-band-"+(++hatchId), defs = svg("defs", {}, chart);
    const pattern = svg("pattern", {id,width:8,height:8,patternUnits:"userSpaceOnUse",patternTransform:"rotate(-45)"},defs);
    path(pattern,"M1 0V8",inked,.7);
    const trace = j => data.map((v,i) => [x(i),y(v[j])]);
    content(path(chart,series([...trace(0),...trace(2).reverse()])+"Z",muted,.9,{fill:`url(#${id})`}));
    content(path(chart,series(trace(1)),inked,1.5));
    for (const i of order) {
      const g = item(i), [lo,mid,hi]=data[i].map(y), cx=x(i);
      if (i===selected) {
        path(g, `M${cx-5} ${lo}h10M${cx} ${lo}V${hi}m-5 0h10`, given, 1.6);
        const anchor = cx>(left+right)/2 ? "end" : "start";
        text(g, cx+(anchor==="end"?-6:6), mid-13,number(data[i][1]),anchor,given,(right-left)/2-8);
      }
      content(point(g,cx,mid,i===selected?4.5:2.5,markPen(i),1.5));
      const dx = n===1 ? right-left : (right-left)/(n-1);
      hit(g,Math.max(0,cx-dx/2),top,Math.min(w,cx+dx/2)-Math.max(0,cx-dx/2),bottom-top);
    }
    return;
  }
  if (hist) {
    for (const i of order) {
      const g = item(i), [a,b,count]=data[i], x0=x(a), x1=x(b), h=y(frequencies[i]);
      content(path(g, `M${x0} ${bottom}V${h}H${x1}V${bottom}Z`, markPen(i), i===selected?2:1));
      if (i===selected || length(number(count))+6<x1-x0)
        text(g, (x0+x1)/2, h-12, number(count), "middle", pen(i), x1-x0-2);
      hit(g,x0,top,x1-x0,bottom-top);
    }
    return;
  }
  if (pareto) {
    const front = order.filter(efficient).sort((a,b)=>data[a][0]-data[b][0]);
    const d = front.map((i,k) => (k ? "H" : "M")+x(data[i][0])+(k ? "V" : " ")+y(data[i][1])).join("");
    content(path(chart,d,given,1.4));
  }
  if (calibration) {
    path(chart,`M${left} ${bottom}L${right} ${top}`,muted,.7);
    for (const [a,b] of data) content(path(chart,`M${x(a)} ${y(a)}V${y(b)}`,muted,.7));
  }
  const points = data.map(([a,b])=>[x(a),y(b)]);
  order.forEach(i => {
    const [cx,cy]=points[i], g=item(i);
    const stroke = i===selected ? given : pareto && !efficient(i) ? muted : inked;
    if (i===selected) point(g,cx,cy,8,given);
    content(point(g,cx,cy,pareto && !efficient(i) ? 2.5 : 4,stroke,1.5));
    point(g,cx,cy,10,"transparent").setAttribute("fill","transparent");
  });
  const occupied = [];
  for (const i of order.reverse()) {
    const [cx,cy]=points[i];
    const label = fit(items[i].label, Math.min(156,(right-left)*.68));
    const width = length(label);
    for (const [x0,y0] of [[cx+12,cy],[cx-12-width,cy],[cx,cy-16],[cx-width,cy-16],[cx,cy+16],[cx-width,cy+16]]) {
      if (x0<left || x0+width>w-2 || y0<top-13 || y0>bottom-6) continue;
      if (occupied.some(([x,y,len]) => Math.abs(y-y0)<17 && x+len+4>x0 && x<x0+width+4)) continue;
      if (points.some(([x,y])=>Math.abs(y-y0)<14 && x>x0-10 && x<x0+width+10)) continue;
      text(chart,x0,y0,label,"start",pen(i));
      occupied.push([x0,y0,width]);
      break;
    }
  }
}
