"""The model IDs and effort levels used by the workbench and its settings API."""

from . import library


EFFORTS = ("low", "medium", "high", "xhigh", "max")


def label(name, effort):
    return name + " · " + ("Extra high" if effort == "xhigh" else effort.title())


def _option(name, effort, levels=EFFORTS):
    return dict(name=name, label=label(name, effort), effort=effort, efforts=levels)


ASTRA = "gpt-6.3-astra"
OPUS = "claude-opus-5-5"
FABLE = "claude-fable-5-2"

MODELS = {
    "codex": {ASTRA: _option("GPT-6.3 Astra", "ultra", (*EFFORTS, "ultra")),
              "gpt-6.2-sol": _option("GPT-6.2 Sol", "max", (*EFFORTS, "ultra"))},
    "claude": {OPUS: _option("Opus 5.5", "max"),
               FABLE: _option("Fable 5.2", "max")},
}


def model_args(provider, model, effort=None):
    if not isinstance(model, str) or model not in MODELS[provider]:
        raise ValueError("Choose a supported model for this provider.")
    option = MODELS[provider][model]
    if effort is None:
        effort = option["effort"]
    if effort not in option["efforts"]:
        raise ValueError("Choose a supported effort for this model.")
    if provider == "claude":
        return ["--model", model, "--effort", effort]
    args = ["app-server", "--listen", "stdio://", "-c", "mcp_servers={}", "-c", 'web_search="disabled"' if library.lenses() else 'web_search="live"',
            "-c", f'model_reasoning_effort="{effort}"']
    # Ultra is a Codex delegation mode. Keep the workbench's other restrictions.
    if effort != "ultra":
        args.extend(["--disable", "multi_agent"])
    for feature in ("apps", "plugins", "hooks", "memories", "shell_tool", "unified_exec"):
        args.extend(["--disable", feature])
    return args
