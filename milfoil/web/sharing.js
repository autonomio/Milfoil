import {certainty, stamp} from "./figures.js";
import {svg} from "./plot.js";
import {visual} from "./visuals.js";
import {used} from "./used.js";

const endpoint = "/api/v1/shares";
const count = n => n+" turn"+(n === 1 ? "" : "s");
const when = share => new Date(share.created * 1000).toLocaleString(undefined,
  {month:"short",day:"numeric",year:"numeric",hour:"2-digit",minute:"2-digit"});
const complete = book => book.turns.length && ["ready","finished"].includes(book.phase)
  && book.turns.every(turn => turn.answer);

function add(parent, tag, cls="", text="") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  parent.append(node);
  return node;
}
function button(parent, label, action, cls="") {
  const node = add(parent,"button",cls,label);
  node.type = "button";
  node.onclick = action;
  return node;
}
function icon(parent, title, path, action) {
  const node = button(parent,"",action);
  node.ariaLabel = node.title = title;
  const image = svg("svg",{viewBox:"0 0 24 24",width:19,height:19,"aria-hidden":true},node);
  svg("path",{d:path},image);
  return node;
}

export function mountSharing({request,getState,render,notice,visuals={},lenses={},solverNames={},told}) {
  const library = document.getElementById("library"), find = document.getElementById("find");
  const badge = add(library,"small","share-count");
  const share = icon(document.getElementById("bar"),"Share inquiry",
    "M8 11l8-5M8 13l8 5M8 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0M22 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0M22 19a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    openShare);
  share.id = "share";
  share.setAttribute("aria-haspopup","dialog");
  add(share,"span","","Share");
  document.getElementById("download").after(share);
  const inbox = add(document.getElementById("left"),"details","share-inbox");
  document.getElementById("questions").before(inbox);
  inbox.open = true;
  inbox.hidden = badge.hidden = share.hidden = true;
  const summary = add(inbox,"summary","","Shared with me");
  const received = add(inbox,"div");
  find.addEventListener("input",showInbox);

  const dialog = add(document.body,"dialog");
  dialog.id = "sharing";
  dialog.setAttribute("aria-labelledby","sharing-title");
  const header = add(dialog,"div","heading");
  const title = add(header,"h2");
  title.id = "sharing-title";
  icon(header,"Close sharing","M6 6l12 12M6 18 18 6",() => dialog.close());
  const body = add(dialog,"div","share-body");
  const note = add(dialog,"div","share-note");
  note.role = "status";
  let list, view, writing = false, generation = 0;
  const observers = [];
  function dispose() {
    for (const observer of observers.splice(0)) observer.disconnect();
  }
  function clear() {
    dispose();
    body.replaceChildren();
    note.replaceChildren();
    view = null;
  }
  dialog.onkeydown = event => event.stopPropagation();
  dialog.onclose = () => { if (!dialog.open) clear(); };
  function open(heading, context) {
    clear();
    view = context;
    title.textContent = heading;
    dialog.classList.toggle("share-preview",Boolean(view.id));
    if (!dialog.open) dialog.showModal();
  }
  function message(text, retry) {
    note.textContent = text;
    if (retry) button(note,"Retry",retry,"link");
  }

  function showInbox() {
    if (!list) return;
    const n = list.received.length;
    badge.hidden = !n;
    badge.textContent = n > 99 ? "99+" : String(n);
    library.ariaDescription = n ? n+" shared with me" : "";
    library.title = n ? "Inquiries · "+library.ariaDescription : "Inquiries";
    const query = find.value.trim().toLowerCase();
    const matches = list.received.filter(s => (s.title+" @"+s.sender.login).toLowerCase().includes(query));
    inbox.hidden = !matches.length;
    if (query && matches.length) inbox.open = true;
    summary.textContent = "Shared with me · "+matches.length;
    const focused = document.activeElement?.dataset.share;
    received.replaceChildren();
    for (const item of matches) {
      const b = button(received,"",() => preview(item));
      b.setAttribute("aria-haspopup","dialog");
      b.dataset.share = item.id;
      b.title = item.title+" · "+when(item);
      add(b,"span","",item.title);
      add(b,"small","","@"+item.sender.login+" · "+count(item.turns));
      if (item.id === focused) b.focus({preventScroll:true});
    }
  }
  function update(next) {
    const book = next.thread;
    share.hidden = !book.turns.length || list === null;
    share.disabled = writing || (!complete(book) && !list?.sent.some(s => s.thread === book.id));
    if (!dialog.open || !view || writing) return;
    if (view.id) {
      const fork = body.querySelector(".share-fork");
      if (fork) {
        fork.disabled = ["thinking","waiting","checking"].includes(book.phase);
        const hint = body.querySelector(".share-actions p");
        hint.textContent = fork.disabled ? "Finish the current turn before forking." : hint.dataset.copy;
      }
    } else if (view.revision !== next.revision) {
      body.replaceChildren();
      message("The inquiry changed. Review the current thread before sharing.");
      button(note,"Review latest",openShare,"link");
    }
  }
  function accept(next) {
    if (list && next.me.id !== list.me.id) {
      dialog.close();
      location.replace("/");
      return;
    }
    const changed = !list || JSON.stringify(list.received) !== JSON.stringify(next.received);
    const redraw = !list || JSON.stringify(list.members) !== JSON.stringify(next.members)
      || JSON.stringify(list.sent) !== JSON.stringify(next.sent);
    list = next;
    if (changed) showInbox();
    if (view?.thread && note.querySelector("button")?.onclick === refresh) message("");
    if (dialog.open && view?.id && !list.received.some(s => s.id === view.id)) unavailable();
    if (dialog.open && view?.thread && (redraw || !body.childElementCount)) sender();
    if (getState()) update(getState());
  }
  async function refresh() {
    if (writing) return;
    const id = ++generation;
    try {
      const response = await request(endpoint,{cache:"no-store"});
      if (response.status === 404 && generation === id) {
        list = null;
        share.hidden = inbox.hidden = badge.hidden = true;
        received.replaceChildren();
        library.title = "Inquiries";
        library.ariaDescription = "";
        if (dialog.open) unavailable();
        return;
      }
      if (!response.ok) throw new Error();
      const next = await response.json();
      if (generation === id) accept(next);
    } catch {
      if (generation !== id) return;
      if (dialog.open && view?.thread) message("Could not refresh sharing.",refresh);
      if (list === undefined) {
        inbox.hidden = false;
        received.replaceChildren();
        button(received,"Retry loading shared inquiries",refresh,"link");
      }
    }
  }

  function openShare() {
    const {revision,thread} = getState();
    open("Share inquiry",{revision,thread});
    if (list) sender();
    else message("Loading members…");
    refresh();
  }
  function sender() {
    const {thread,revision} = view;
    if (revision !== getState().revision) return;
    const previous = !writing && body.querySelector("select")?.value;
    body.replaceChildren();
    message("");
    add(body,"h3","",thread.title);
    const members = list.members.filter(member => member.id !== list.me.id);
    if (complete(thread) && members.length) {
      add(body,"p","muted","Share the full history of "+count(thread.turns.length)+", including the journal, files and setup. Later changes stay private. Recipients keep any forks they make, even if you revoke access.");
      const row = add(body,"div","share-recipient");
      const select = add(row,"select");
      select.ariaLabel = "Portal member";
      select.add(new Option("Choose a portal member",""));
      for (const person of members) select.add(new Option("@"+person.login,person.id));
      if (previous && members.some(m => m.id === previous)) select.value = previous;
      const send = button(row,"Share privately",() => {
        const recipient = members.find(m => m.id === select.value);
        if (recipient) submit({action:"share",revision,thread:thread.id,recipient:recipient.id},
          "Shared with @"+recipient.login+".");
      },"primary");
      select.onchange = () => { send.disabled = !select.value; };
      select.onchange();
    } else add(body,"p","muted",members.length ? "Finish the current turn to share a new snapshot." : "No other portal members are available.");
    const sent = list.sent.filter(item => item.thread === thread.id);
    if (!sent.length) return;
    add(body,"h3","share-access","Shared snapshots");
    for (const item of sent) {
      const row = add(body,"div","share-sent");
      const person = add(row,"div","","@"+item.recipient.login);
      add(person,"p","muted",count(item.turns)+" · "+when(item));
      const revoke = button(row,"Revoke",() => {
        revoke.hidden = true;
        const confirm = add(row,"div","share-confirm");
        add(confirm,"p","","Revoke access? Existing forks will remain.");
        const cancel = button(confirm,"Cancel",() => { confirm.remove(); revoke.hidden = false; revoke.focus(); });
        button(confirm,"Revoke access",() => submit({action:"revoke",id:item.id},"Access revoked."),"primary");
        cancel.focus();
      });
      revoke.ariaLabel = "Revoke access for @"+item.recipient.login+" · "+count(item.turns);
    }
  }
  function unavailable() {
    clear();
    message("This snapshot is no longer available.");
  }
  // What each lens showed, then all of them together, as the desk gives it.
  function looks(page, {answer:{through,together},broken}) {
    for (const {lens,sees,blind} of through||[]) {
      add(page,"h4","","Through "+(lenses[lens]?.name || lens));
      add(page,"p","",sees);
      add(page,"p","muted",blind);
    }
    for (const {lens,fault,url,number} of broken||[]) {
      add(page,"h4","",(lenses[lens]?.name || lens)+" is broken");
      add(page,"p","muted","It fails on its own worked example. "+fault);
      const link = add(page,"a","link",number ? "Ticket "+number+" on GitHub" : "Post its ticket on GitHub. It is filled in");
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener";
    }
    if (together) {
      add(page,"h4","","All together");
      add(page,"p","",together.sees);
    }
  }
  function approach(page, turn) {
    const {formulation,limits,no_run,checks=[]} = turn, design = formulation||turn.design;
    if (!design && !checks.length) return;
    const panel = add(page,"details","share-approach");
    add(panel,"summary","","Approach and checks");
    const facts = add(panel,"dl");
    function fact(name, text) {
      if (!text) return;
      add(facts,"dt","",name);
      add(facts,"dd","",text);
    }
    if (design) {
      const nameOf = id => lenses[id]?.name || solverNames[id] || id;
      const all = used(turn), list = rows => rows.map(({id,ran}) => nameOf(id)+(ran ? " · Ran" : " · Did not run")).join("\n");
      fact("Lenses",list(all.lenses) || "None selected");
      fact("Solvers",list(all.solvers) || "None selected");
      fact("Conditions",design.rubric);
      fact("Basis",formulation?.basis);
      for (const {item,reason} of limits||[]) fact(nameOf(item)+" did not run",reason);
    }
    if (!checks.length) fact("No calculation",no_run?.reason||"None recorded");
    for (const {purpose,response} of checks) {
      const {result} = response;
      const outcomes = [];
      for (const [name,scan] of Object.entries(result?.result?.surfaces || {})) {
        const counts = scan.hits == null ? scan.count+" settings" : scan.hits+" of "+scan.count+" settings met the targets";
        outcomes.push(name+" · "+counts);
      }
      const profiles = result?.result?.evidence?.profiles || result?.profiles || {};
      for (const claims of Object.values(profiles)) for (const claim of claims) {
        outcomes.push(...(told(claim) || claim.evidence.map(({solver,status}) => (solverNames[solver] || solver)+" · "+status)));
      }
      fact(purpose,response.ok ? outcomes.join("\n") || "Completed" : response.message || "Could not run");
    }
  }
  async function preview(item) {
    const context = {id:item.id};
    open("Shared inquiry",context);
    message("Opening snapshot…");
    try {
      const response = await request(endpoint+"/"+encodeURIComponent(item.id),{cache:"no-store"});
      if (view !== context || !dialog.open) return;
      if (response.status === 404) { unavailable(); refresh(); return; }
      if (!response.ok) throw new Error();
      const result = await response.json();
      if (view !== context || !dialog.open) return;
      if (result.share.id !== item.id || result.share.recipient.id !== list.me.id) return unavailable();
      message("");
      reader(result.share,result.thread.turns);
    } catch {
      if (view === context) message("Could not open this snapshot.",() => preview(item));
    }
  }

  function reader(item, turns) {
    const meta = add(body,"div","share-meta");
    add(meta,"p","muted","Read-only · @"+item.sender.login+" · "+when(item));
    add(meta,"h3","",item.title);
    const controls = add(body,"div","share-pager");
    const prev = icon(controls,"Previous turn","M15 5l-7 7 7 7",() => show(index-1));
    const selector = add(controls,"select");
    selector.ariaLabel = "Turn to preview and fork from";
    turns.forEach((turn,i) => selector.add(new Option("Turn "+(i+1)+" · "+turn.answer.title,i)));
    selector.onchange = () => show(Number(selector.value));
    const next = icon(controls,"Next turn","M9 5l7 7-7 7",() => show(index+1));
    const page = add(body,"article","share-page");
    page.tabIndex = 0;
    const actions = add(body,"div","share-actions");
    const hint = add(actions,"p","muted");
    button(actions,"Fork and continue",() => submit({
      action:"fork",id:item.id,revision:getState().revision,turn:index+1
    }),"primary share-fork");
    let index;
    function show(i) {
      dispose();
      index = i;
      selector.value = String(i);
      prev.disabled = i === 0;
      next.disabled = i === turns.length-1;
      hint.dataset.copy = "Create your own copy through turn "+(i+1)+" of "+turns.length+".";
      hint.textContent = hint.dataset.copy;
      page.replaceChildren();
      const {selected,input,answer} = turns[i];
      if (selected) add(page,"p","link",selected);
      if (input) add(page,"p","link",input);
      add(page,"h3","",answer.title);
      add(page,"p","",answer.insight);
      looks(page,turns[i]);
      approach(page,turns[i]);
      // The readings already say what their own plots show.
      const read = [...answer.through||[],answer.together].filter(Boolean);
      for (const element of answer.elements || []) {
        if (element.kind === "plot" && read.some(look => look.check === element.check && look.display === element.display)) continue;
        if (element.kind === "visual" && visuals[element.form]) {
          const block = add(page,"figure","mf-figure");
          add(block,"figcaption","",element.title);
          stamp(block,certainty(element,visuals));
          observers.push(visual(block,element,{},() => {},visuals[element.form]));
        } else {
          add(page,"h4","",element.title);
          add(page,"p","muted",element.text || element.description || element.display || "");
          for (const node of element.nodes || element.items || []) {
            add(page,"p","muted",[node.name || node.label,node.detail,node.values?.join(", ")].filter(Boolean).join(" · "));
          }
        }
      }
      if (answer.journal) {
        const note = add(page,"details");
        add(note,"summary","","Journal · "+answer.journal.principle);
        add(note,"p","",answer.journal.remark);
      }
      for (const file of answer.files || []) {
        const d = add(page,"details");
        add(d,"summary","",file.path);
        d.ontoggle = () => { if (d.open && !d.querySelector("pre")) add(d,"pre","",file.content); };
      }
      if (answer.question) add(page,"p","share-question",answer.question);
      for (const choice of answer.choices || []) add(page,"p","muted",choice);
      page.scrollTop = 0;
    }
    show(turns.length-1);
    update(getState());
    selector.focus();
  }

  async function submit(data, success) {
    if (writing) return;
    writing = true;
    ++generation;
    const context = view;
    body.inert = true;
    share.disabled = true;
    message({share:"Sharing…",revoke:"Revoking access…",fork:"Opening fork…"}[data.action]);
    let reload = false;
    try {
      const response = await request(endpoint,{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify(data)});
      const result = await response.json();
      if (!response.ok) {
        reload = response.status === 404;
        if (response.status === 404 && view === context && data.action === "fork") unavailable();
        else if (view === context && dialog.open) message(result.error || "Could not complete the request. Try again.");
        else notice("Could not complete the sharing request.");
        return;
      }
      if (data.action === "fork") {
        dialog.close();
        render(result);
      } else {
        accept(result);
        if (view === context && dialog.open) message(success);
        else notice(success);
      }
    } catch {
      reload = true;
      const text = "Could not confirm the change. Check your inquiries before retrying.";
      if (view === context && dialog.open) message(text);
      else notice(text);
    } finally {
      writing = body.inert = false;
      update(getState());
      if (reload) refresh();
    }
  }
  return {update,refresh};
}
