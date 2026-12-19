// Runs before the first paint. A desk that reloaded itself for a new version arrives in the theme it
// left in, behind the same notice, with the mark where it was, so the reload never shows as a flash.
try {
  const renew=JSON.parse(sessionStorage.getItem("milfoil-renew") || "null");
  if (renew && Date.now()-renew.at < 20000) {
    const root=document.documentElement;
    root.dataset.theme=renew.theme;
    if (renew.motion) root.dataset.motion=renew.motion;
    root.style.setProperty("--renew-phase", -((renew.sweep+Date.now()-renew.at) % 2400)+"ms");
    root.dataset.renew="in";
  }
} catch {}
