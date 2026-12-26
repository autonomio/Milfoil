// Which of a turn's lenses and solvers ran. A selection is a request and never counts as use: each one is looked for in
// the turn's saved checks. One that did not run says so, with the reason the turn gave.
const IDLE=new Set(["unavailable","error","skipped"]);
export const claimed=({result})=>Object.values(result?.result?.evidence?.profiles || result?.profiles || {}).flat();
const models=({model,steps}={})=>[model,...(steps||[]).map(step=>step.model)].filter(Boolean);

export function used(turn) {
  const {checks=[],design,formulation,limits,broken,no_run,answer,pauses=[]}=turn||{};
  const spec=formulation||design||{};
  // A solver the researcher took in a paused one's place joins the turn's choice. The paused one says why it gave way.
  const taken=pauses.filter(pause=>pause.accepted);
  const solvers=[...new Set([...(spec.solvers||[]),...taken.map(pause=>pause.alternative).filter(Boolean)])];
  const ran=new Map(), tried=new Set();
  const note=(key,index)=>ran.set(key,[...new Set([...(ran.get(key)||[]),index])]);
  checks.forEach(({request,response},index)=>{
    const experiment=request.operation==="experiment";
    if (experiment) for (const id of models(request.document)) tried.add("lens "+id);
    if (!response.ok) return;
    if (experiment) for (const id of models(response.result?.plan?.manifest)) note("lens "+id,index);
    for (const {evidence} of claimed(response)) for (const {solver,status} of evidence) {
      if (IDLE.has(status)) tried.add("solver "+solver);
      else note("solver "+solver,index);
    }
  });
  const rows=(kind,ids=[])=>ids.map(id=>{
    const key=kind+" "+id, at=ran.get(key)||[];
    return {id, kind, ran:at.length>0,
      does:at.map(i=>({check:i+1, purpose:checks[i].purpose,
        found:(answer?.findings||[]).filter(finding=>finding.check===i).map(finding=>finding.statement)})),
      why:at.length ? "" : broken?.some(item=>item.lens===id) ? "It is broken: it fails on its own worked example." :
        limits?.find(limit=>limit.item===id)?.reason || taken.find(pause=>pause.solver===id)?.why ||
        (tried.has(key) ? "It was tried and did not finish." : "")};
  });
  // One reason may stand for every selection, as when nothing was calculated.
  return {lenses:rows("lens",spec.lenses), solvers:rows("solver",solvers), reason:no_run?.reason||"",
    yours:kind=>!!design?.[kind]?.length};
}

const many=(n,kind)=>kind+(n===1 ? "" : kind==="lens" ? "es" : "s");
// "None of your 6 lenses ran", "1 of your 4 lenses ran" or "Both lenses Milfoil chose ran".
export function tally(rows,yours) {
  const n=rows.length, k=rows.filter(row=>row.ran).length;
  if (!n) return "";
  const name=many(n,rows[0].kind)+(yours ? "" : " Milfoil chose"), whose=yours ? "your " : "the ";
  if (n===1) return (yours ? "Your " : "The ")+name+(k ? " ran" : " did not run");
  if (k===n) return (n===2 ? "Both " : "All "+n+" ")+(yours ? "of your " : "")+name+" ran";
  if (!k && n===2) return "Neither of "+whose+name+" ran";
  return (k||"None")+" of "+whose+n+" "+name+" ran";
}
// The short form, for a line of counts: "1 of 4 lenses · 0 of 2 solvers".
export const counts=({lenses,solvers})=>[lenses,solvers].filter(rows=>rows.length)
  .map(rows=>rows.filter(row=>row.ran).length+" of "+rows.length+" "+many(rows.length,rows[0].kind)).join(" · ");

// The account of a turn: what ran in one line, every selection by name, and what each one did or why it did not run.
export function account(parent,turn,{add,icon,nameOf}) {
  const all=used(turn), rows=[...all.lenses,...all.solvers].sort((a,b)=>b.ran-a.ran);
  if (!rows.length) return null;
  const box=add(parent,"div","used");
  const said=[tally(all.lenses,all.yours("lenses")),tally(all.solvers,all.yours("solvers"))];
  if (!turn.checks?.length) said.push("Nothing in this answer was calculated");
  add(box,"p","used-line",said.filter(Boolean).join(". ")+".");
  const list=add(box,"ul","used-list");
  for (const row of rows) {
    const chip=add(list,"li",row.ran ? "ran" : "");
    chip.append(icon(row.ran ? "check" : "close"));
    add(chip,"span","",nameOf(row));
    add(chip,"span","used-state",row.ran ? " ran" : " did not run");
  }
  const more=add(box,"details","used-more");
  add(more,"summary","",rows.some(row=>row.ran) ? "What each one did" : "Why not");
  if (all.reason) add(more,"p","",all.reason);
  const told=rows.filter(row=>row.ran || row.why || !all.reason);
  if (told.length) {
    const each=add(more,"dl");
    for (const row of told) {
      add(each,"dt","",nameOf(row)+(row.ran ? "" : " · Did not run"));
      for (const {check,purpose,found} of row.does) {
        add(each,"dd","","Check "+check+" · "+purpose);
        for (const statement of found) add(each,"dd","found",statement);
      }
      if (!row.ran) add(each,"dd","",row.why||"This turn recorded no reason.");
    }
  }
  return box;
}
