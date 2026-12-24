"""Input identity for a single verified claim. Never execute a changed external binding."""

from hashlib import file_digest, sha256
import json
from pathlib import Path

from .solvers import cards


def load_claim(path, claim_id):
    if not path.is_file():
        raise ValueError('Expected a local plan file')
    source = path.read_bytes()
    plan = json.loads(source)
    if not isinstance(plan, dict) or not isinstance(plan.get('claims'), list):
        raise ValueError('A plan needs a claims array')
    matches = [c for c in plan['claims'] if isinstance(c, dict) and c.get('id') == claim_id]
    if len(matches) != 1:
        raise ValueError('Select exactly one claim by ID')
    return matches[0], sha256(source).hexdigest()


def inputs(path, claim):
    """Keep local paths and file digests in the receipt, outside the worker view."""
    params = claim.get('parameters')
    if not isinstance(params, dict):
        raise ValueError('Expected an object of solver parameters')
    solvers = {name for stage in claim['stages'] for name in stage['solvers']}
    files = []
    for name, card in cards().items():
        if card.files and name in solvers and isinstance(params.get(name), dict):
            files.extend(card.files.named(params[name]))
    base = path.resolve().parent
    hashes = {}
    for name in files:
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Expected a file name')
        target = base / name
        hashes[name] = sha256(target.read_bytes()).hexdigest() if target.is_file() else None
    return dict(plan=str(path.absolute()), base=str(base), files=hashes)


def current(result):
    # Older receipts still prove what was checked, but cannot establish freshness.
    if 'inputs' not in result:
        return False
    saved = result['inputs']
    path = Path(saved['plan'])
    if 'experiment' in result:
        try:
            with path.open('rb') as stream:
                return file_digest(stream, "sha256").hexdigest() == saved['sha256']
        except OSError:
            return False
    old = result['claim']
    try:
        claim, _ = load_claim(path, old['id'])
        # Compare the selected claim, ignoring edits to siblings and JSON formatting.
        return (json.dumps(claim, sort_keys=True) == json.dumps(old, sort_keys=True)
                and inputs(path, claim) == saved)
    except (OSError, ValueError, RuntimeError):
        return False


def can_refresh(old, claim):
    """Only repeat the same data-only solver stages from an explicitly trusted run."""
    data = {name for name, card in cards().items() if card.run and not card.files}
    return (old['stages'] == claim.get('stages')
            and all(name in data for stage in old['stages'] for name in stage['solvers']))
