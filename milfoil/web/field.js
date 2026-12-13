// A closed curve and its family of offsets, projected from three dimensions.
// The question fixes the geometry. Only the viewpoint changes with time.
export function field(canvas) {
  const ctx = canvas.getContext("2d");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const {sin, cos, PI} = Math, tau = 2 * PI;
  let frame, last = 0, phase = 0, layers = 0, active = false;
  function paint(time = 0) {
    cancelAnimationFrame(frame);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h || document.hidden) return;
    const reduced=motion.matches || document.documentElement.dataset.motion==="reduced";
    if (!reduced) frame = requestAnimationFrame(paint);
    if (time && time - last < 40) return;
    last = time;
    const dpr = Math.min(2, devicePixelRatio);
    const scale = Math.min(h / 360, w / 580);
    if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
      canvas.width = Math.round(w*dpr);
      canvas.height = Math.round(h*dpr);
    }
    const styles = getComputedStyle(canvas), ink = styles.getPropertyValue("--ink");
    const blue = styles.getPropertyValue("--blue"), line = styles.getPropertyValue("--line");
    const t = reduced ? 0 : (time || performance.now()) * (active ? .00055 : .00018);
    ctx.setTransform(dpr,0,0,dpr,w*dpr/2,h*dpr/2);
    ctx.clearRect(-w/2,-h/2,w,h);
    ctx.scale(scale,scale);
    function pen(color,width,alpha=1) {
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.globalAlpha = alpha;
      ctx.lineWidth = width;
    }
    function dot(x,y,r) {
      ctx.beginPath();
      ctx.arc(x,y,r,0,tau);
      ctx.fill();
    }
    const extent = Math.min(w/scale/2-22,510);
    pen(line,.8);
    ctx.beginPath();
    for(let i=-extent;i<=extent;i+=10) {
      const length = i===-extent || (i+extent)%50===0 ? 4 : 1;
      ctx.moveTo(i,-length); ctx.lineTo(i,length);
    }
    for (const x of [-extent,extent]) for(const y of [-96,96]) {
      ctx.moveTo(x-4,y); ctx.lineTo(x+4,y);
      ctx.moveTo(x,y-4); ctx.lineTo(x,y+4);
    }
    ctx.stroke();
    // A slowly precessing orbit with a pair of opposed projections.
    for(let j=0;j<3;j++) {
      const a = -.19 + .14*j + .055*sin(t+j);
      const rx = 348 - j*38, ry = 54 + 8*j;
      const u = (j===1 ? -1 : 1)*t*.55 + 2.45*j + phase;
      pen(blue,.7,.32);
      ctx.beginPath();
      ctx.ellipse(0,0,rx,ry,a,0,tau);
      ctx.stroke();
      const x = rx*cos(u)*cos(a)-ry*sin(u)*sin(a);
      const y = rx*cos(u)*sin(a)+ry*sin(u)*cos(a);
      pen(blue,1); dot(x,y,2.4);
      ctx.beginPath(); ctx.arc(x,y,5,0,tau); ctx.stroke();
    }
    const tilt = .32 + .22*sin(t), twist = .38*sin(t*.71+phase);
    const ct = cos(tilt), st = sin(tilt), cw = cos(twist), sw = sin(twist);
    const threads = 84 + Math.min(layers,12)*2, n = 264;
    for(let k=0;k<threads;k++) {
      const v = k/threads*tau, cv = cos(v), sv = sin(v);
      pen(k%13===0 ? ink : blue, k%13===0 ? .8 : 1, .45 + .28*cv);
      ctx.beginPath();
      for(let j=0;j<=n;j++) {
        const u = tau*j/n, a = 3*u + phase + .34*cos(t);
        const r = 129 + 42*cos(a) + 32*cv;
        const x = r*cos(2*u) - 18*sv*sin(a);
        const y = r*sin(2*u);
        const z = 78*sin(a) + 34*sv + 9*cv;
        const depth = y*ct-z*st;
        const p = 760 / (760 + depth*cw - x*sw);
        const px = (x*cw + depth*sw)*p*1.14, py = (y*st + z*ct)*p*.91;
        ctx.lineTo(px,py);
        if ((j*31+k*11)%47===0) ctx.fillRect(px-1,py-1,2,2);
      }
      ctx.stroke();
    }
    // A deterministic cloud of registration points, sparse beyond the orbits.
    for(let j=1;j<=710;j++) {
      const a = j*2.39996, b = 1+sin(28*j), r = 182 + 96*b;
      const x = r*cos(a+t*.055), y = (73+37*b)*sin(a+t*.055) + 18*sin(67*j) - x*.12;
      pen(j%7 ? blue : ink,1,.22+.52*(1-b*.5));
      dot(x,y,j%19 ? .8 : 1.65);
    }
  }
  new ResizeObserver(() => paint()).observe(canvas);
  document.addEventListener("visibilitychange", () => paint());
  new MutationObserver(() => paint()).observe(document.documentElement,{attributeFilter:["data-motion","data-theme"]});
  motion.addEventListener("change", () => paint());
  return (input, count, pending) => {
    phase = (input.length%160)*.028;
    layers = count;
    active = pending;
    paint();
  };
}
