// Four by six pen lettering. Each pair is an x,y position, spaces lift the pen.
const capitals = {
  A:"06204046 0444", B:"06003041423303 3344453606", C:"4130100105163645",
  D:"06003041453606", E:"40000646 0333", F:"060040 0333", G:"41301001051636454323",
  H:"0006 4046 0343", I:"1030 2026 1636", J:"4045361605", K:"0006 4004 1346",
  L:"000646", M:"0600234046", N:"06004640", O:"103041453616050110", P:"06003041423303",
  Q:"103041453616050110 2446", R:"06003041423303 2346", S:"413010010213334445361605",
  T:"0040 2026", U:"000516364540", V:"002640", W:"0006234640", X:"0046 4006",
  Y:"002340 2326", Z:"00400646", 0:"103041453616050110 0541", 1:"122026 1636",
  2:"01103041420646", 3:"004023334445361605", 4:"3036 300444", 5:"4000033344453606",
  6:"4030100105163645443303", 7:"004016", 8:"130201103041423313041636454433",
  9:"430301103041453606", "/":"0640", "-":"0343", ".":"2526", "·":"2323", "°":"1020211110",
  "'":"2021", "’":"2021", ",":"2617", "%":"0640 0010110100 3545463635", " ":""
};
import {axis as tickStyle, figures, group} from "./visual-kit.js";

const ns = "http://www.w3.org/2000/svg";
export function svg(type, attrs = {}, parent, text) {
  const node = document.createElementNS(ns, type);
  for (const [k,v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  parent?.append(node);
  return node;
}
function letters(parent, text, x, y, end = false) {
  const chars = [...text.toUpperCase()];
  if (chars.some(c => !Object.hasOwn(capitals,c))) {
    svg("text",{x,y,"text-anchor":end?"end":"start"},parent,text);
    return;
  }
  let d = "";
  chars.forEach((c,i) => {
    for (const stroke of capitals[c].split(" ")) {
      for (let j=0; j<stroke.length; j+=2) {
        d += (j ? "L":"M") + (6*i + +stroke[j]) + " " + stroke[j+1];
      }
    }
  });
  svg("path",{d, transform:"translate("+(x-(end?chars.length*10:0))+" "+(y-10)+") scale(1.66667)",
    "stroke-width":.6},parent);
}
// An axis says what it shows and its unit. A name too long for the pen is set in type, and cut with its full text at hand.
function title(plot, text, x, y, room, end = false) {
  if (text.length*10 <= room) return letters(plot,text,x,y,end);
  const most = Math.max(8,Math.floor(room/7.2)), cut = text.length > most;
  const node = svg("text",{x,y,"text-anchor":end?"end":"start"},plot,cut ? text.slice(0,most-1).trimEnd()+"…" : text);
  if (cut) svg("title",{},node,text);
}
// Pen lettering that scales with CSS height, for stamps and small labels.
export function lettering(parent, text, cls = "") {
  const node = svg("svg",{viewBox:"0 0 "+(text.length*10+2)+" 14",class:cls,"aria-hidden":true},parent);
  letters(node,text,1,12);
  return node;
}
export function caption(parent, text) {
  const node = svg("svg",{width:text.length*10,height:14,"aria-label":text,role:"img"});
  letters(node,text,1,12);
  parent.replaceChildren(node);
}
// Five significant figures, written as every figure writes numbers.
export const number = n => figures(n, 5);
// A display axis converts engine units for reading only: 294.15 K is shown as 21.0 °C.
export const toShown = (v, a) => a ? v*a.scale + a.offset : v;
export function shown(v, a, unit = true) {
  if (!a) return number(v);
  v = toShown(v, a);
  if (a.duration && unit) {
    const [whole, small] = a.unit === "h" ? ["h","min"] : ["min","s"];
    const total = Math.round(Math.abs(v)*60), major = Math.floor(total/60), minor = total % 60;
    return (v < 0 ? "−" : "") + (major && minor ? major+" "+whole+" "+minor+" "+small :
      minor ? minor+" "+small : major+" "+whole);
  }
  let text = v.toFixed(a.digits).replace(/\d+(\.\d+)?/, group);
  if (!/[1-9]/.test(text)) text = text.replace("-","");
  text = text.replace("-","−");
  return unit && a.unit ? text+" "+a.unit : text;
}
// What a quantity is called: by what it stands for in the topic where a reading says so, else by its own name.
export const name = (key, terms) => ownOf(terms, key)?.means ?? key.replace(/_(m_s|s|kg|m|K|N|W|rad|Hz)$/,"").replaceAll("_"," ");
// A table the data gives, looked up by a name the data gives: a control or a case named as every object's own members
// are, such as toString, finds nothing it does not hold.
const ownOf = (table, key) => table != null && Object.hasOwn(table, key) ? table[key] : undefined;
// A figure runs along a control, or along a model input that adds up several controls.
export const axis = (row, x) => x === null ? row.index+1 : ownOf(row.controls, x) ?? ownOf(row.inputs, x);
// Without one axis, each setting is named by the controls that change from setting to setting.
export const varied = rows => Object.keys(rows[0]?.controls ?? {})
  .filter(k => rows.some(r => ownOf(r.controls, k) !== rows[0].controls[k]));
export const setting = (row, keys, plan, terms) => keys.length ? keys.map(k => {
  const unit = ownOf(terms, k)?.unit ?? ownOf(plan.inputs, k);
  return name(k,terms)+" "+number(ownOf(row.controls, k))+(unit ? " "+unit : "");
}).join(" · ") : "Setting "+(row.index+1);

function ticks(lo,hi,n) {
  const width = (hi-lo)/n, power = 10**Math.floor(Math.log10(width));
  const step = power * [1,2,2.5,5,10].find(d => d*power >= width);
  const start = Math.ceil(lo/step);
  return Array.from({length:n+1},(_,i)=>(i+start)*step).filter(v=>v<=hi);
}
function range(values) {
  let lo=Infinity, hi=-Infinity;
  for (const v of values) { lo=Math.min(lo,v); hi=Math.max(hi,v); }
  if (lo === hi) { const slack=Math.abs(lo)*.05||1; return [lo-slack,hi+slack]; }
  return [lo,hi];
}

// A scene is data. The renderer knows no model IDs or experiment formulas.
export function draw(plot, state) {
  const {receipt:{plan,result}, figure, view} = state;
  const {rows, surfaces} = result, {x,y,marks} = figure;
  const sx = figure.display?.x, sy = figure.display?.y;
  const w = plot.clientWidth, h = plot.clientHeight;
  const small = w < 520;
  const left = figure.axes ? (small ? 39 : 65) : 10, right=w-(small?14:32);
  const top = 38, bottom=h-(figure.axes ? 54 : 12);
  const [xmin,xmax] = figure.frame?.slice(0,2) ?? range(rows.map(r=>axis(r,x)));
  const target = ownOf(plan.manifest.targets, y) || {};
  const [ymin,ymax] = figure.frame?.slice(2) ?? range([
    ...Object.values(surfaces).flatMap(s=>[ownOf(s.ranges, y).min.value,ownOf(s.ranges, y).max.value]),
    ...Object.values(target).filter(v=>v!==null), ...figure.reach ?? []
  ]);
  const X = v => left+(right-left)*(v-xmin)/(xmax-xmin);
  const Y = v => bottom-(bottom-top)*(v-ymin)/(ymax-ymin);
  plot.replaceChildren();
  plot.setAttribute("aria-label", plan.manifest.question+" "+figure.note);
  const defs = svg("defs",{},plot);
  for (const [id,pitch,angle] of [["band",8,-45],["proof",4,45],["probability",3,45]]) {
    const pattern = svg("pattern",{id,patternUnits:"userSpaceOnUse",width:pitch,height:pitch,
      patternTransform:"rotate("+angle+")"},defs);
    svg("path",{class:"p1",d:"M1 0V"+pitch},pattern);
  }
  for (const a of [6,w-6]) for (const b of [7,h-7]) {
    svg("path",{d:"M"+(a-5)+" "+b+"h10m-5 -5v10",class:"cross"},plot);
  }
  if (figure.axes) {
    for (const side of ["min","max"]) {
      if (target[side] == null) continue;
      const limit = Y(Math.max(ymin,Math.min(ymax,target[side])));
      svg("rect",{x:left,y:side==="min"?limit:top,width:right-left,
        height:side==="min"?bottom-limit:limit-top,fill:"var(--danger)",stroke:"none"},plot);
    }
    const path = (d,pen) => svg("path",{d,class:pen},plot);
    path("M"+left+" "+top+"V"+bottom+"H"+right,"p2");
    const {terms} = figure, measure = (key,unit) => name(key,terms)+(unit || !ownOf(terms, key) ? " / "+unit : "");
    title(plot,measure(y,sy?.unit ?? ownOf(plan.displays, y) ?? ""),left,14,w-left);
    title(plot,x===null?"SETTING":measure(x,sx?.unit ?? (ownOf(plan.inputs, x)||"1")),right,h-3,right,true);
    // Ticks fall on round values of the shown unit, then map back to engine units.
    const back = (v,a) => a ? (v-a.offset)/a.scale : v;
    // Tick numbers are written as on every figure, in one style per axis.
    const across = ticks(toShown(xmin,sx),toShown(xmax,sx),Math.max(2,Math.floor((right-left)/75)));
    const up = ticks(toShown(ymin,sy),toShown(ymax,sy),Math.max(2,Math.floor((bottom-top)/46)));
    const xTick = tickStyle(across), yTick = tickStyle(up);
    for(const v of up) {
      path("M"+left+" "+Y(back(v,sy))+"h-6","p1");
      svg("text",{x:left-11,y:Y(back(v,sy))+5,"text-anchor":"end",class:"muted"},plot,yTick(v));
    }
    for(const v of across) {
      path("M"+X(back(v,sx))+" "+bottom+"v6","p1");
      svg("text",{x:X(back(v,sx)),y:bottom+22,"text-anchor":"middle",class:"muted"},plot,xTick(v));
    }
    path("M"+left+" "+(bottom+30)+"v4H"+right+"v-4","p5");
  }
  const moving = svg("g");
  function paint(mark, parent, index) {
    const key = mark.case ?? view.case;
    const limits = ownOf(ownOf(surfaces, key).ranges, y);
    const i = mark.at==="low" ? limits.min.index : mark.at==="high" ? limits.max.index :
      mark.at==="cursor" ? index : mark.at;
    const source = mark.at==="series" ? rows : [rows[i]].filter(Boolean);
    const attrs = {class:"p"+mark.pen};
    if(mark.case!==null) attrs["data-case"]=mark.case;
    // A figure on the page may ask for its own pattern, such as the dotted trace of a saved curve.
    if (mark.dashed) attrs["stroke-dasharray"]=typeof mark.dashed==="string"?mark.dashed:"6 5";
    let d = "";
    for(const row of source) {
      const values = {x:axis(row,x),y:ownOf(ownOf(row.predictions, key), y)};
      const coordinate = (v,lo,hi) => typeof v==="number" ? v : v==="min" ? lo : v==="max" ? hi : ownOf(values, v);
      for(const [a,b] of mark.points) {
        const px=X(coordinate(a,xmin,xmax)), py=Y(coordinate(b,ymin,ymax));
        if(mark.kind==="points") {
          svg("circle",{...attrs,cx:px,cy:py,r:mark.at==="cursor"?5:3.3,fill:"var(--paper)"},parent);
        } else if (mark.kind==="label") {
          const label=mark.text.replaceAll("{x}",shown(values.x,sx,false)).replaceAll("{y}",shown(values.y,sy,false));
          const end=px>w*.72;
          svg("text",{x:px+(end?-10:10),y:py-10,"text-anchor":end?"end":"start"},parent,label);
        } else if (mark.kind==="witness") {
          svg("circle",{cx:px,cy:py,r:9,class:"p3","stroke-dasharray":"1 3"},parent);
          svg("path",{class:"p3",d:"M"+px+" "+py+"m-4 -4l8 8m-8 0l8 -8"},parent);
        } else d+=(d?"L":"M")+px.toFixed(2)+" "+py.toFixed(2);
      }
    }
    if (d) {
      // Where a page drops the hatching, a band is a plain tint.
      if (mark.kind!=="path") attrs.fill="url(#"+mark.kind+")"+(mark.kind==="band" ? " var(--line)" : "");
      svg("path",{...attrs,d},parent);
    }
  }
  for (const mark of marks) if(mark.at!=="cursor") paint(mark,plot);
  plot.append(moving);
  const dynamic = marks.filter(m=>m.at==="cursor");
  return {
    select(index) {
      moving.replaceChildren();
      for(const mark of dynamic) paint(mark,moving,index);
    },
    nearest(px) {
      let best=Infinity, idx=0;
      for(const row of rows) {
        const dist=Math.abs(X(axis(row,x))-px);
        if(dist<best) { best=dist; idx=row.index; }
      }
      return idx;
    }
  };
}
