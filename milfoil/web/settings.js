import {svg} from "./plot.js";

const endpoint = "/api/v1/settings";
const providers = {codex:"OpenAI", claude:"Anthropic"};
const names = {codex:"GPT via Codex", claude:"Claude"};
const hosts = {
  codex:["auth.openai.com", "platform.openai.com", "chatgpt.com"],
  claude:["claude.ai", "console.anthropic.com", "platform.claude.com", "claude.com"]
};
function signInURL(login) {
  try {
    const url = new URL(login.url);
    if (url.protocol === "https:" && !url.username && !url.password && !url.port &&
        hosts[login.provider].some(h => url.hostname === h || (h !== "claude.com" && url.hostname.endsWith("."+h)))) return url.href;
  } catch { /* Wait for the provider to return a sign-in URL. */ }
}

function add(parent, tag, cls="", text="") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  parent.append(node);
  return node;
}
function button(parent, text, run, cls="") {
  const node = add(parent,"button",cls,text);
  node.type = "button";
  node.onclick = run;
  return node;
}
function icon(parent, title, path, run) {
  const node = button(parent,"",run);
  node.ariaLabel = node.title = title;
  const image = svg("svg",{viewBox:"0 0 24 24",width:19,height:19,"aria-hidden":true},node);
  svg("path",{d:path},image);
  return node;
}
function link(parent, text, href) {
  const node = add(parent,"a","link",text);
  node.href = href;
  node.rel = "noopener noreferrer";
  node.target = "_blank";
  const image = svg("svg",{viewBox:"0 0 24 24",width:15,height:15,"aria-hidden":true},node);
  svg("path",{d:"M6 18 18 6M6 6h12v12"},image);
}

export function mountSettings(initial, apply, requestRepo, showRepo) {
  const local = !initial || initial.local;
  initial ??= {user:"Local workbench"};
  let state = initial, edits = {}, tab = "accounts", writing = false, timer, request = 0;
  const gear = icon(document.querySelector(".tools"),"Settings",
    "M10 2h4l.5 3L17 6.5l3-1 2 3.5-2.5 2v2l2.5 2-2 3.5-3-1-2.5 1.5-.5 3h-4l-.5-3L7 17.5l-3 1L2 15l2.5-2v-2L2 9l2-3.5 3 1L9.5 5ZM15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0",
    () => open());
  gear.id = "open-settings";
  gear.setAttribute("aria-haspopup","dialog");
  const dialog = add(document.body,"dialog");
  dialog.id = "settings";
  dialog.setAttribute("aria-labelledby","settings-title");
  const head = add(dialog,"div","settings-head");
  add(head,"h2","","Settings").id = "settings-title";
  const user = add(head,"span","muted",state.user);
  user.title = state.user;
  if (!local) link(head,"Portal","https://portal.autonom.io/");
  icon(head,"Close settings","M6 6l12 12M6 18 18 6",() => dialog.close());
  const tabs = add(dialog,"div","settings-tabs");
  tabs.role = "tablist";
  tabs.ariaLabel = "Settings";
  const panels = apply ? {accounts, models, research, github, appearance} : {github};
  const sections = Object.keys(panels);
  const pane = add(dialog,"div","settings-pane");
  pane.id = "settings-panel";
  pane.role = "tabpanel";
  const foot = add(dialog,"div","settings-actions");
  const note = add(foot,"p","muted");
  note.role = "status";
  const reset = button(foot,"Discard",() => { edits = {}; note.textContent = ""; render(); });
  const save = button(foot,"Save",() => post("save",{changes:edits.model ? {...edits,effort:value("effort")} : edits}),"primary");
  for (const key of sections) {
    const node = button(tabs,key==="github" ? "GitHub" : key[0].toUpperCase()+key.slice(1),() => switchTab(key));
    node.id = "settings-"+key;
    node.role = "tab";
    node.setAttribute("aria-controls",pane.id);
  }
  tabs.onkeydown = event => {
    const i = sections.indexOf(tab), n = sections.length;
    const target = {Home:0,End:n-1,ArrowRight:(i+1)%n,ArrowLeft:(i+n-1)%n}[event.key];
    if (target !== undefined) {
      event.preventDefault();
      switchTab(sections[target]);
    }
  };
  dialog.onkeydown = event => event.stopPropagation();
  dialog.onclose = () => {
    if (dialog.open) return;
    pane.replaceChildren();
    edits = {};
    note.textContent = "";
  };
  function switchTab(key) {
    tab = key;
    for (const item of tabs.children) {
      const active = item.id === "settings-"+tab;
      item.ariaSelected = String(active);
      item.tabIndex = active ? 0 : -1;
      if (active) {
        pane.setAttribute("aria-labelledby",item.id);
        item.focus();
      }
    }
    render();
  }
  function render() {
    pane.replaceChildren();
    panels[tab]();
    pane.scrollTop = 0;
    actions();
  }
  const value = key => edits[key] ?? state[key];
  const pending = () => state.login?.status === "pending";
  function actions() {
    const dirty = Object.keys(edits).length > 0;
    save.hidden = reset.hidden = !dirty;
    save.disabled = writing;
    reset.disabled = writing;
    pane.inert = writing;
    tabs.inert = writing;
    foot.hidden = !dirty && !note.textContent;
  }
  function edit(key, next) {
    if (next === state[key]) delete edits[key];
    else edits[key] = next;
    note.textContent = "";
    actions();
  }
  function message(text) {
    note.textContent = text;
    actions();
  }

  function credentials(parent, provider, action) {
    const key = action === "key";
    const form = add(parent,"form","settings-row");
    const input = add(form,"input");
    input.type = "password";
    input.autocomplete = "off";
    input.maxLength = key ? 2048 : 1024;
    input.required = true;
    input.ariaLabel = input.placeholder = providers[provider]+(key ? " API key" : " sign-in code");
    add(form,"button","settings-connect",key ? "Add key" : "Submit code");
    form.onsubmit = event => {
      event.preventDefault();
      const value = input.value.trim();
      input.value = "";
      if (value) post(action,{provider,value});
      else input.focus();
    };
  }
  function signingIn(parent, login) {
    const {provider,code} = login;
    const url = signInURL(login);
    const flow = add(parent,"div","settings-flow");
    const hint = add(flow,"p","",login.message || "Waiting for sign-in…");
    hint.role = "status";
    if (login.url && !url) {
      hint.textContent = "The sign-in address could not be verified. Cancel and try again.";
      return;
    }
    if (url || code) {
      const row = add(flow,"div","settings-row");
      if (url) link(row,provider === "codex" ? "Sign in to OpenAI" : "Sign in to Claude",url);
      if (code) {
        const token = add(row,"span","settings-token",code);
        button(row,"Copy code",async () => {
          try { await navigator.clipboard.writeText(code); message("Code copied"); }
          catch {
            window.getSelection().selectAllChildren(token);
            message("Copy the selected code to finish signing in.");
          }
        });
      }
    }
    if (login.needs_input) credentials(flow,provider,"submit");
  }
  function accounts() {
    const ready = state.accounts[state.provider].connected;
    const connected = Object.values(state.accounts).some(a => a.connected);
    add(pane,"p","muted",ready ? "Your next turn will use "+state.agent+"."
      : connected ? "Choose a connected account in Models before your next turn."
        : "Connect your OpenAI or Anthropic account to start an inquiry.");
    for (const [provider,name] of Object.entries(providers)) {
      const account = state.accounts[provider];
      const login = state.login?.provider === provider ? state.login : null;
      const box = add(pane,"div","settings-account");
      box.setAttribute("role","group");
      box.ariaLabel = name;
      box.dataset.provider = provider;
      const row = add(box,"div","settings-row");
      const info = add(row,"div","settings-detail");
      add(info,"h3","",name+" · "+names[provider]);
      const status = account.connected ? "Connected" : pending() && login ? "Signing in…" : account.installed ? "Signed out" : "Unavailable";
      add(info,"p",account.connected ? "link" : "muted",
        [status,account.identity || (account.connected && account.detail),account.version].filter(Boolean).join(" · "));
      if (pending() && login) {
        button(row,"Cancel",() => post("cancel",{provider}));
        signingIn(box,login);
        continue;
      }
      if (account.connected && !account.external) {
        const disconnect = button(row,"Disconnect",() => {
          disconnect.hidden = true;
          const confirm = add(box,"div","settings-row");
          add(confirm,"p","","Disconnect "+name+" from Milfoil?");
          const keep = button(confirm,"Keep",() => { confirm.remove(); disconnect.hidden = false; disconnect.focus(); });
          button(confirm,"Disconnect",() => post("disconnect",{provider}),"primary");
          keep.focus();
        });
        disconnect.disabled = pending();
      } else {
        const retry = login?.status === "error";
        const connect = button(row,retry ? "Retry" : account.external ? "Use another account" : "Connect",
          () => post("connect",{provider}),"settings-connect");
        connect.disabled = pending() || !account.installed;
        if (retry || (!account.external && account.detail && account.detail !== status)) {
          add(box,"p","muted",retry ? login.message : account.detail).role = "status";
        }
        if (!pending() && state.api_keys && account.installed) {
          const options = add(box,"details");
          add(options,"summary","link","Use an API key");
          credentials(options,provider,"key");
          options.ontoggle = () => { if (!options.open) options.querySelector("input").value = ""; };
        }
      }
    }
    if (connected && !pending()) {
      button(pane,"Choose model",() => {
        if (!state.accounts[value("provider")].connected) {
          chooseProvider(Object.keys(providers).find(id => state.accounts[id].connected));
        }
        switchTab("models");
      },"link");
    }
    add(pane,"p","muted",local ? "These settings apply to the workbench and chats on this computer." :
      "Milfoil stores your credentials on the server until you disconnect.");
  }

  function select(key, title, options, change) {
    const label = add(pane,"label","settings-field",title);
    const field = add(label,"select");
    field.name = key;
    for (const [id,name] of options) field.add(new Option(name,id));
    field.value = value(key);
    field.onchange = () => change ? change(field.value) : edit(key,field.value);
    return field;
  }
  function input(parent,key,title,placeholder,limit) {
    const label = add(parent,"label","settings-field",title);
    const field = add(label,key === "instructions" ? "textarea" : "input");
    field.maxLength = limit;
    field.value = value(key);
    field.placeholder = placeholder;
    field.oninput = () => edit(key,field.value);
    return field;
  }
  function chooseProvider(provider) {
    edit("provider",provider);
    chooseModel(provider === state.provider ? state.model : state.models[provider][0]);
  }
  function chooseModel(model) {
    edit("model",model);
    edit("effort",model === state.model ? state.effort : state.model_options[model].effort);
  }
  function models() {
    add(pane,"p","muted","Model changes take effect on your next turn.");
    select("provider","Provider",Object.entries(providers).map(([id,name]) => [id, name+" · "+names[id]]),provider => {
      chooseProvider(provider);
      render();
      pane.querySelector("select").focus();
    });
    const provider = value("provider"), ids = state.models[provider];
    select("model","Model",ids.map(id => [id,state.model_options[id].name]),model => {
      chooseModel(model);
      render();
      pane.querySelector('[name="model"]').focus();
    });
    const option = state.model_options[value("model")];
    select("effort","Reasoning effort",option.efforts.map(id => {
      const name = id === "xhigh" ? "Extra high" : id[0].toUpperCase()+id.slice(1);
      return [id,name+(id === option.effort ? " (default)" : "")];
    }));
    add(pane,"p","muted","Lower effort usually answers faster and uses less of your allowance."+
      (provider === "codex" ? " Ultra allows parallel agents." : ""));
    if (!state.accounts[provider].connected) {
      button(pane,"Connect "+providers[provider],() => {
        switchTab("accounts");
        focusProvider(provider);
      },"link");
    }
  }
  function research() {
    input(pane,"language","Answer language","Follow the language of my question",80);
    input(pane,"instructions","Instructions for every turn","For example, distinguish observations from assumptions.",4000).rows = 4;
  }
  function github() {
    const panel = add(pane,"div","settings-github");
    const api = endpoint+"/repository";
    const note = add(panel,"p","muted","Checking connection…");
    note.role = "status";
    const content = add(panel,"div","settings-github");
    let config, poll, scope = local ? "chats" : "workbench";
    async function send(action, fields={}) {
      if (panel.inert) return;
      panel.inert = true;
      note.hidden = false;
      note.textContent = action ? "Checking GitHub…" : "Checking connection…";
      try {
        const response = await requestRepo(api,action ? {method:"POST",headers:{"Content-Type":"application/json"},
          body:JSON.stringify({revision:config.revision,scope,action,...fields})} : {cache:"no-store"});
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Could not update GitHub settings.");
        if (result === null) {
          note.textContent = "Sync is unavailable on a temporary desk or when started with --no-sync.";
          return;
        }
        note.hidden = true;
        if (action === "check") {
          if (panel.isConnected) confirm(result,fields.token);
          return;
        }
        config = result;
        showRepo(config.scopes.workbench);
        if (panel.isConnected) draw();
      } catch (error) {
        note.hidden = false;
        note.textContent = error.message || "Could not reach GitHub. Try again.";
        if (["connect","create"].includes(action)) draw(fields.name);
      } finally {
        panel.inert = false;
      }
    }
    function draw(previous="") {
      clearTimeout(poll);
      content.replaceChildren();
      if (local) {
        const label = add(content,"label","settings-field","Library");
        const select = add(label,"select");
        select.add(new Option("Desktop chats","chats"));
        select.add(new Option("This workbench","workbench"));
        select.value = scope;
        select.onchange = () => { scope=select.value; note.hidden=true; draw(); };
      }
      const repo = config.scopes[scope];
      if (repo) {
        if (repo.status === "syncing") poll = setTimeout(() => {
          if (panel.isConnected && !panel.inert) send();
        },3000);
        const row = add(content,"div","settings-row");
        link(row,repo.name,"https://github.com/"+repo.name);
        add(row,"span","muted",({synced:"Synced",syncing:"Syncing…",error:"Sync failed"})[repo.status] || "Connected");
        if (repo.error) add(content,"p","muted",repo.error);
        add(content,"p","muted","Each thread has its own folder and research state. Disconnecting stops future uploads and leaves the GitHub history intact.");
        const actions = add(content,"div","settings-row");
        button(actions,"Sync now",() => send("retry",{name:repo.name}),"settings-connect");
        button(actions,"Disconnect",() => send("disconnect",{name:repo.name}));
        return;
      }
      const form = add(content,"form","settings-github");
      const name = add(add(form,"label","settings-field","Private repository"),"input");
      name.placeholder = "owner/repository";
      name.value = previous;
      name.required = true;
      name.autocomplete = "off";
      name.spellcheck = false;
      let token;
      if (local) add(form,"p","muted","Uses the GitHub CLI account signed in on this computer.");
      else {
        token = add(add(form,"label","settings-field","GitHub access token"),"input");
        token.type = "password";
        token.autocomplete = "off";
        token.required = true;
        add(form,"p","muted","Use your own token with Contents read and write access. Creating a repository also requires Administration write access. Milfoil saves the token privately for sync.");
      }
      add(add(form,"div","settings-row"),"button","settings-connect","Check repository");
      form.onsubmit = event => {
        event.preventDefault();
        send("check",{name:name.value.trim(),token:token?.value.trim()});
      };
    }
    function confirm({name,create,confirmation},token) {
      content.replaceChildren();
      add(content,"h3","",create ? "Create "+name+" as a private repository?" : "Connect "+name+"?");
      if (create) add(content,"p","muted","GitHub could not find this repository. If it already exists, check your access.");
      const library = scope === "chats" ? "Milfoil chats on this computer" : "inquiries on this workbench";
      add(content,"p","","This uploads all existing and future "+library+", including full prompts, answers, research states and generated files. Everyone with repository access can read the history.");
      const row = add(content,"div","settings-row");
      button(row,"Cancel",() => draw(name));
      button(row,create ? "Create private repository and sync" : "Connect and sync",
        () => send(create ? "create" : "connect",{name,confirmation,token}),"primary");
    }
    send();
  }
  function appearance() {
    select("theme","Theme",[["dark","Dark"],["light","Light"]]);
    select("motion","Motion",[["system","Follow system"],["reduced","Reduce motion"]]);
  }

  function update(next) {
    if (next.user !== initial.user) {
      clearTimeout(timer);
      pane.replaceChildren();
      tabs.hidden = save.hidden = reset.hidden = true;
      edits = {};
      message("Your portal account has changed. Reload Milfoil to continue.");
      return false;
    }
    const relevant = {accounts:["accounts","login","api_keys","provider","model","effort"], models:["models","provider","model","effort","accounts"],
      research:["language","instructions"], github:[], appearance:["theme","motion"]};
    const changed = relevant[tab].some(key => JSON.stringify(state[key]) !== JSON.stringify(next[key]));
    if (pending() && next.login?.status !== "pending") message("");
    state = next;
    if (dialog.open && changed) {
      render();
      if (tab === "accounts" && pending()) pane.querySelector(".settings-flow")?.scrollIntoView({block:"nearest"});
    }
    schedule();
    return true;
  }
  function schedule() {
    clearTimeout(timer);
    if (pending() && !tabs.hidden) timer = setTimeout(refresh,2000);
  }
  async function refresh() {
    if (writing) return;
    const id = ++request;
    try {
      const response = await fetch(endpoint,{cache:"no-store"});
      if (!response.ok) throw new Error();
      const next = await response.json();
      if (id !== request) return;
      const notify = next.revision !== state.revision || pending() && next.login?.status !== "pending";
      if (update(next) && notify) apply(next);
    } catch {
      if (id === request) {
        message(pending() ? "Checking sign-in again in a moment…" : "Could not refresh settings. Reopen to retry.");
        schedule();
      }
    }
  }
  async function post(action, data) {
    if (writing) return;
    writing = true;
    ++request;
    clearTimeout(timer);
    message(action === "save" ? "Saving…" : "Updating account…");
    let conflict = false;
    try {
      const response = await fetch(endpoint,{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({revision:state.revision,action,...data})});
      const next = await response.json();
      if (!response.ok) {
        conflict = response.status === 409;
        if (conflict) message(next.error === "Wait for the current response to finish."
          ? next.error : "Settings changed elsewhere. Review your edits and try again.");
        else message(data.value ? "Could not verify the "+(action === "key" ? "key" : "code")+". Please try again."
          : next.error || "Could not update settings. Please try again.");
        return;
      }
      if (action === "save") edits = {};
      if (!update(next)) return;
      apply(next);
      message(action === "save" ? "Saved" : "");
    } catch {
      message("Could not update settings. Check your connection and try again.");
    } finally {
      writing = false;
      actions();
      if (conflict) refresh();
      else schedule();
    }
  }
  function focusProvider(provider) {
    const box = [...pane.querySelectorAll(".settings-account")].find(node => node.dataset.provider === provider);
    if (pending()) pane.querySelector(".settings-flow")?.scrollIntoView({block:"nearest"});
    else box?.querySelector(".settings-connect:enabled")?.focus();
  }
  function open(section=sections[0]) {
    if (!dialog.open) dialog.showModal();
    if (tabs.hidden) return message("Your portal account has changed. Reload Milfoil to continue.");
    switchTab(Object.hasOwn(panels,section) ? section : "accounts");
    if (tab === "accounts") focusProvider(value("provider"));
    if (apply) refresh();
  }
  open.update = update;
  schedule();
  return open;
}
