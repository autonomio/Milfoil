"""Edit a mechanism diagram and check which parent maps and domains changed."""
from bisect import bisect_right
from copy import deepcopy
from fractions import Fraction
from math import erf, erfc, exp, fsum, isfinite, pi, sqrt

from .inference import Investigation, distribution, score


def validate_thresholds(threshold, thresholds):
    if threshold is not None and (type(threshold) not in (int, float) or not isfinite(threshold)):
        raise ValueError("Use a finite threshold in the readout unit.")
    if thresholds is not None and (
        threshold is not None or not isinstance(thresholds, list) or len(thresholds) < 2
        or not all(type(x) in (int, float) and isfinite(x) for x in thresholds)
        or any(a >= b for a, b in zip(thresholds, thresholds[1:]))
    ):
        raise ValueError("Use a single threshold or two or more strictly increasing finite thresholds.")


def _gap(x, y):
    # Subtract large integer readings before rounding the gap to a float.
    if (type(x) is int and abs(x) > 2**53) or (type(y) is int and abs(y) > 2**53):
        return float(Fraction(x) - Fraction(y))
    return x - y


def _gaussian_bins(value, sigma, cutoff):
    if not isinstance(cutoff, list):
        z = _gap(cutoff, value) / sigma / sqrt(2)
        law = dict(below=erfc(-z) / 2, at_or_above=erfc(z) / 2)
    else:
        z = [_gap(cut, value) / sigma / sqrt(2) for cut in cutoff]
        law = {"bin_0": erfc(-z[0]) / 2}
        for i, (a, b) in enumerate(zip(z, z[1:]), 1):
            # Two standardized edges can round to the same float. For tiny
            # widths the midpoint density error is quadratic in width.
            width = _gap(cutoff[i], cutoff[i-1]) / sigma / sqrt(2)
            if width * (1 + max(abs(a), abs(b))) < 1e-8:
                mid = (a + b) / 2
                mass = width * exp(-mid * mid) / sqrt(pi)
            elif a >= .5:
                mass = (erfc(a) - erfc(b)) / 2
            elif b <= -.5:
                mass = (erfc(-b) - erfc(-a)) / 2
            else:
                mass = (erf(b) - erf(a)) / 2
            law[f"bin_{i}"] = mass
        law[f"bin_{len(z)}"] = erfc(z[-1]) / 2
    if not all(mass > 0 for mass in law.values()):
        raise ValueError("Measurement tail underflow. Review the unit and noise model.")
    return law


def measurement_design(predictions, prior, *, readout, unit, sigma, costs, cost_unit, threshold=None, thresholds=None):
    """Score one Gaussian readout at fixed boundaries or the prediction midpoint."""
    prior = distribution(prior)
    if (sum(p > 0 for p in prior.values()) < 2 or not isinstance(predictions, dict)
            or not isinstance(costs, dict) or predictions.keys() != costs.keys()):
        raise ValueError("Provide competing models and a cost for each measurement.")
    if not all(isinstance(s, str) and s.strip() for s in (readout, unit)):
        raise ValueError("Declare the common readout and unit.")
    if type(sigma) not in (int, float) or not isfinite(sigma) or sigma <= 0:
        raise ValueError("Use a positive finite standard deviation in the readout unit.")
    validate_thresholds(threshold, thresholds)
    boundaries, tests = {}, {}
    for name, means in predictions.items():
        if (not isinstance(means, dict) or means.keys() != prior.keys()
                or not all(type(x) in (int, float) and isfinite(x) for x in means.values())):
            raise ValueError("Supply a finite prediction from every model at every point.")
        cutoff = thresholds if thresholds is not None else threshold
        if cutoff is None:
            values = [x for model, x in means.items() if prior[model]]
            low, high = min(values), max(values)
            cutoff = low / 2 + high / 2
            if low != high and not low < cutoff < high:
                raise ValueError("The measurement midpoint loses precision. Recenter or rescale the readout.")
        boundaries[name] = deepcopy(cutoff)
        laws = {model: _gaussian_bins(value, sigma, cutoff) for model, value in means.items()}
        tests[name] = dict(cost=costs[name], likelihoods=laws)
    study = Investigation(prior, tests, cost_unit)
    measurement = dict(readout=readout, unit=unit, sigma=sigma, noise="additive Gaussian",
                       predictions=deepcopy(predictions), thresholds=boundaries)
    return dict(prior=study.prior, tests=study.tests, cost_unit=cost_unit, measurement=measurement)


def composition_design(candidates, points, prior, *, readout, sigma, costs, cost_unit):
    """Evaluate trusted static candidates on shared points, including a parent and its mutations."""
    from .composition import digest, evaluate_path

    if not isinstance(candidates, dict) or candidates.keys() != distribution(prior).keys():
        raise ValueError("Each hypothesis must have a candidate.")
    if not isinstance(points, dict) or not points:
        raise ValueError("Supply nonempty design points.")
    predictions = {name: {} for name in points}
    interface = None
    for model, candidate in candidates.items():
        maps = {m["name"]: m for m in candidate["maps"]}
        fields = {o["name"]: o["fields"] for o in candidate["objects"]}
        inputs = fields[maps[candidate["path"][0]]["src"]]
        outputs = fields[maps[candidate["path"][-1]]["dst"]]
        parameters = {k: v["unit"] for k, v in candidate["params"].items()}
        current = inputs, parameters, outputs.get(readout)
        if readout not in outputs or (interface is not None and current != interface):
            raise ValueError("Align input, parameter and readout names and units across candidates.")
        interface = current
        for name, point in points.items():
            if (not isinstance(point, dict) or point.keys() != {"inputs", "parameters"} or
                    not isinstance(point["inputs"], dict) or not isinstance(point["parameters"], dict) or
                    point["inputs"].keys() != inputs.keys() or point["parameters"].keys() != parameters.keys() or
                    not all(type(v) in (int, float) and isfinite(v) for v in [*point["inputs"].values(),
                                                                              *point["parameters"].values()])):
                raise ValueError("Supply the same complete design point for each candidate.")
            predictions[name][model] = evaluate_path(candidate, point["parameters"], point["inputs"])[readout]
    if interface is None:
        raise ValueError("No candidates to compare.")
    design = measurement_design(predictions, prior, readout=readout, unit=interface[2],
                                sigma=sigma, costs=costs, cost_unit=cost_unit)
    design["measurement"]["candidate_hashes"] = {name: digest(c) for name, c in candidates.items()}
    design["points"] = deepcopy(points)
    design["measurement"]["points_sha256"] = digest(points)
    return design


def measured_outcome(measurement, name, value):
    if value is None:
        return None
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("A measurement must be finite or missing.")
    cutoff = measurement["thresholds"][name]
    if isinstance(cutoff, list):
        return f"bin_{bisect_right(cutoff, value)}"
    return "below" if value < cutoff else "at_or_above"


def paired_design(observations, sigma):
    """Construct a study from paired predictions without consulting outcomes."""
    if "comparison" not in observations:
        raise ValueError("This phenomenon has no paired predictions for discrimination.")
    spec = observations["comparison"]
    models = spec["models"]
    rows = {str(r[spec["index"]]): r for r in observations["cases"]}
    if len(rows) != len(observations["cases"]):
        raise ValueError("Measurement identifiers must be unique.")
    predictions = {k: {m: row[field] for m, field in models.items()} for k, row in rows.items()}
    design = measurement_design(predictions, dict.fromkeys(models, 1 / len(models)),
                                readout=spec["observed"], unit=spec["unit"], sigma=sigma,
                                costs=dict.fromkeys(rows, 1), cost_unit="observation")
    return design, rows


def discriminate(observations, sigma):
    """Choose one retrospective comparison before consulting its measured value."""
    design, rows = paired_design(observations, sigma)
    measurement = design.pop("measurement")
    study = Investigation(**design)
    ranking = study.rank()
    result = dict(measurement=measurement, ranking=ranking, prior=study.prior, selected=None,
                  scope="Retrospective single measurement with equal priors and assumed noise.")
    if ranking[0]["expected_bits"] > 0:
        selected = ranking[0]["test"]
        value = rows[selected][measurement["readout"]]
        outcome = measured_outcome(measurement, selected, value)
        result.update(selected=selected, observed=value, update=study.observe(selected, outcome))
    return result


def compare_models(design, calibration, holdout, *, codes, baseline, unit):
    """Two-part MDL over fixed candidates, followed by a separate score on unseen binary measurements."""
    measurement = design["measurement"]
    models = design["prior"]
    if unit != measurement["unit"]:
        raise ValueError("Observations must use the design unit.")
    if (not isinstance(codes, dict) or codes.keys() != models.keys() or baseline not in models
            or any(not isinstance(c, str) or not c or set(c) - set("01") for c in codes.values())
            or any(codes[a].startswith(codes[b]) for a in codes for b in codes if a != b)):
        raise ValueError("Specify a baseline and a prefix-free binary code for every candidate.")
    if (not all(isinstance(part, dict) and part and part.keys() <= design["tests"].keys()
                for part in (calibration, holdout)) or calibration.keys() & holdout.keys()):
        raise ValueError("Use disjoint nonempty calibration and holdout sets from this design.")
    if "points" in design:
        from .composition import digest

        points = design["points"]
        if digest(points) != measurement["points_sha256"]:
            raise ValueError("Recompute the experimental design for the revised points.")
        if any(points[a] == points[b] for a in calibration for b in holdout):
            raise ValueError("The same input cannot appear on both sides of the split.")

    def losses(part):
        losses = {m: [] for m in models}
        for name, value in part.items():
            outcome = measured_outcome(measurement, name, value)
            if outcome is None:
                raise ValueError("Use complete paired measurements to compare models.")
            for m, law in design["tests"][name]["likelihoods"].items():
                losses[m].append(score(law, outcome)["surprise_bits"])
        return {m: fsum(bits) for m, bits in losses.items()}

    fit = losses(calibration)
    total = {m: len(codes[m]) + fit[m] for m in models}
    # Freeze the choice before reading a single target value. Keep the baseline on a tie.
    selected = min(models, key=lambda m: (total[m], m != baseline, m))
    unseen = losses(holdout)
    return dict(baseline=baseline, selected=selected, codes=codes, calibration=list(calibration),
                holdout=list(holdout), calibration_bits=fit, total_bits=total, holdout_bits=unseen,
                held_out_savings_bits=unseen[baseline] - unseen[selected],
                improves_baseline=unseen[selected] < unseen[baseline], measurement=measurement,
                scope="Fixed codebook and predictions. Scores cover the thresholded observations only.")


def generalize(observations, sigma):
    """Retrospective selection and validation on predeclared groups of paired predictions."""
    design, rows = paired_design(observations, sigma)
    split = observations["comparison"]["split"]
    spec = observations["comparison"]
    calibration, holdout = {}, {}
    for name, row in rows.items():
        part = holdout if row[split["field"]] >= split["from"] else calibration
        part[name] = row[spec["observed"]]
    codes = {name: str(i) for i, name in enumerate(spec["models"])}
    return compare_models(design, calibration, holdout, codes=codes, baseline=spec["baseline"],
                          unit=spec["unit"]) | dict(split=split)


def compare_outputs(values, pairs):
    """Compare the declared endpoints of one accepted design at fixed inputs."""
    return {name: dict(before=values[a], after=values[b],
                       difference=values[b]-values[a], ratio=values[b]/values[a])
            for name, (a, b) in pairs.items()}


def apply_edit(parent, edit, replacement, objects, params, conditions):
    """Replace a path segment and propagate the explicitly supplied object domains."""
    before, after, _, _ = edit_boundaries(parent, edit)
    original = parent['records']['candidate']
    maps = {m['name']: deepcopy(m) for m in original['maps']}
    maps.update({m['name']: deepcopy(m) for m in replacement})
    path = before + [m['name'] for m in replacement] + after
    domains = {o['name']: deepcopy(o) for o in original['objects']}
    domains.update({o['name']: deepcopy(o) for o in objects})
    order = [maps[path[0]]['src']] + [maps[n]['dst'] for n in path]
    return dict(objects=[domains[n] for n in order], maps=[maps[n] for n in path], path=path,
                params=deepcopy(original['params']) | deepcopy(params), conditions=conditions, routes=[])

def edit_boundaries(parent, edit):
    """Locate the parent map to replace or the terminal object to extend."""
    original = parent['records']['candidate']
    assert parent['manifest']['representation'] == 'static_maps', 'This edit requires a static parent'
    old = {m['name']: m for m in original['maps']}
    path = original['path']
    assert set(edit) in ({'parent', 'replace'}, {'parent', 'attach'},
        {'parent', 'substitute', 'changes'}, {'parent', 'substitute', 'changes', 'donor'}), 'Name one edit operation'
    if 'attach' in edit:
        assert edit['attach'] == old[path[-1]]['dst'], 'Attachment must use the terminal interface'
        return path, [], edit['attach'], None
    replacement = edit.get('substitute', edit.get('replace'))
    assert len(replacement) == 1, 'Replace one parent map in this experiment'
    replaced = replacement[0]
    assert replaced in path, 'Unknown parent map'
    at = path.index(replaced)
    return path[:at], path[at+1:], old[replaced]['src'], old[replaced]['dst']

def edit_parents(edit):
    """Return the recipient and donor identifiers named by the edit."""
    names = [edit['parent']]
    if 'donor' in edit:
        assert set(edit['donor']) in ({'parent', 'maps'}, {'parent', 'maps', 'context'}) and edit['donor']['maps']
        if 'context' in edit['donor']:
            assert isinstance(edit['donor']['context'], dict) and edit['donor']['context'], 'Declare nonempty context fields'
        assert edit['donor']['parent'] != edit['parent'], 'Crossover requires distinct parents'
        names.append(edit['donor']['parent'])
    return names

def check_diagram_edit(parent, candidate, edit, donor=None):
    """Check map connections and compare retained equations and domains with the parents."""
    from formalgen import composition as c
    edit_parents(edit)
    original = parent['records']['candidate']
    old = {m['name']: m for m in original['maps']}
    before, after, source, target = edit_boundaries(parent, edit)
    at = len(before)
    route = candidate['path']
    assert route[:at] == before and (not after or route[-len(after):] == after), 'Retained route changed'
    inserted = route[at:len(route)-len(after)]
    substitution = 'substitute' in edit
    assert len(inserted) >= (1 if target is None or substitution else 2), 'Expose the added mechanism as an explicit path'
    maps = {m['name']: m for m in candidate['maps']}
    assert len(maps) == len(candidate['maps']) and set(maps) == set(route) and len(route) == len(set(route)), 'Unused or duplicate maps'
    objects = {o['name']: o for o in candidate['objects']}
    assert len(objects) == len(candidate['objects']), 'Duplicate object'
    if substitution:
        changes = edit['changes']
        assert set(changes) == {'objects', 'maps', 'params', 'conditions'}, 'Declare the substitution dependencies'
        assert all(len(v) == len(set(v)) for v in changes.values()), 'Duplicate change declaration'
        assert {o['name'] for o in original['objects']} <= objects.keys(), 'Missing parent interface'
        assert original['params'].keys() <= candidate['params'].keys(), 'Missing reference parameter'
        actual = dict(objects={o['name'] for o in original['objects'] if objects[o['name']] != o},
            maps={n for n in before+after if maps[n] != old[n]},
            params={n for n,v in original['params'].items() if candidate['params'][n] != v},
            conditions=set(original['conditions']) ^ set(candidate['conditions']))
        assert actual == {k:set(v) for k,v in changes.items()}, 'Undeclared or unused substitution change'
        assert candidate != original, 'Substitution must change the child'
    else:
        assert all(maps[name] == old[name] for name in before+after), 'Retained parent map changed'
        assert all(objects.get(o['name']) == o for o in original['objects']), 'Retained parent object changed'
        assert all(candidate['params'].get(name) == value for name, value in original['params'].items()), 'Retained parameter changed'
        assert set(original['conditions']) <= set(candidate['conditions']), 'Parent regime weakened'
    assert all(m['src'] in objects and m['dst'] in objects for m in maps.values()), 'Unknown route object'
    assert all(maps[a]['dst'] == maps[b]['src'] for a,b in zip(route, route[1:])), 'Disconnected child route'
    added = set(objects)-{o['name'] for o in original['objects']}
    assert added or substitution, 'The edit needs an explicit new object'
    visited = {source}
    for name in inserted:
        arrow = maps[name]
        assert arrow['src'] == source and arrow['dst'] in objects, 'Incompatible edit port'
        source = arrow['dst']
        visited.add(source)
    if target is not None:
        assert source == target, 'Replacement must return to the original interface'
    else:
        assert source in added, 'Attachment must expose a new output interface'
    assert added <= visited, 'Unused added component'
    receipt = dict(kind='static_path_replacement' if target is not None else 'static_interface_attachment', parent_id=parent['manifest']['id'],
        parent_candidate_sha256=c.digest(original), candidate_sha256=c.digest(candidate),
        edit_sha256=c.digest(edit), replaced=edit.get('replace', []), inserted=inserted,
        added_objects=sorted(added), retained_maps=before+after,
        scope='Typed structural check. Physical mechanism and added behavior need separate review.')
    if target is None:
        receipt['attached_interface'] = edit['attach']
    if substitution:
        receipt.update(kind='static_component_substitution', replaced=edit['substitute'],
            changed_records=changes, retained_maps=[n for n in before+after if n not in changes['maps']],
            scope='Declared typed substitution. Changed laws, dependent domains, restoration and behavior require source review and full Lean verification.')
    if 'donor' in edit:
        assert donor is not None and donor['manifest']['representation'] == 'static_maps', 'Missing static donor'
        source = donor['records']['candidate']
        inherited = edit['donor']['maps']
        assert inherited[0] in source['path'], 'Unknown donor map'
        at = source['path'].index(inherited[0])
        assert source['path'][at:at+len(inherited)] == inherited, 'Donor block must be contiguous'
        assert inherited[0] in inserted, 'Donor block is missing'
        start = inserted.index(inherited[0])
        assert inserted[start:start+len(inherited)] == inherited, 'Donor block is missing or reordered'
        donor_maps = {m['name']:m for m in source['maps']}
        ports = {donor_maps[n][key] for n in inherited for key in ('src','dst')}
        assert ports <= objects.keys(), 'Missing donor interface'
        context = edit['donor'].get('context')
        if context is None:
            assert all(maps[n] == donor_maps[n] for n in inherited), 'Donor map changed'
            assert all(objects.get(o['name']) == o for o in source['objects'] if o['name'] in ports), 'Donor interface changed'
        else:
            for obj in (o for o in source['objects'] if o['name'] in ports):
                lifted = objects[obj['name']]
                assert not set(context) & obj['fields'].keys(), 'Context collides with donor fields'
                assert lifted['fields'] == obj['fields'] | context, 'Lifted donor fields changed'
                assert set(obj['conditions']) <= set(lifted['conditions']), 'Donor predicate removed'
                assert {k:v for k,v in lifted.items() if k not in {'fields','conditions'}} == {
                    k:v for k,v in obj.items() if k not in {'fields','conditions'}}, 'Donor object metadata changed'
            for name in inherited:
                expected = donor_maps[name] | dict(assignments=donor_maps[name]['assignments'] | {n:n for n in context})
                assert maps[name] == expected, 'Product lift changed a donor law or context identity'
            receipt['donor_context'] = context
        assert all(candidate['params'].get(n) == v for n,v in source['params'].items()), 'Donor parameter changed'
        assert set(source['conditions']) <= set(candidate['conditions']), 'Donor regime weakened'
        receipt.update(kind='static_parent_crossover', donor_id=donor['manifest']['id'],
            donor_candidate_sha256=c.digest(source), inherited_donor_maps=inherited)
    return receipt
