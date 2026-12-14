"""The model IDs and effort levels used by the workbench and its settings API."""


def _option(name, effort):
    return dict(label=f"{name} · {effort.title()}", effort=effort)


ASTRA = "gpt-6.3-astra"
OPUS = "claude-opus-5-5"
FABLE = "claude-fable-5-2"

MODELS = {
    "codex": {ASTRA: _option("GPT-6.3 Astra", "ultra"),
              "gpt-6.2-sol": _option("GPT-6.2 Sol", "max")},
    "claude": {OPUS: _option("Opus 5.5", "max"),
               FABLE: _option("Fable 5.2", "max")},
}


def model_args(provider, model):
    if not isinstance(model, str) or model not in MODELS[provider]:
        raise ValueError("Choose a supported model for this provider.")
    effort = MODELS[provider][model]["effort"]
    if provider == "claude":
        return ["--model", model, "--effort", effort]
    args = ["--model", model, "-c", f'model_reasoning_effort="{effort}"']
    # Ultra is a Codex delegation mode. Keep the workbench's other restrictions.
    if effort != "ultra":
        args.extend(["--disable", "multi_agent"])
    for feature in ("apps", "plugins", "hooks", "memories", "shell_tool", "unified_exec"):
        args.extend(["--disable", feature])
    return args
