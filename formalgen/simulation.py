"""Test an accepted composition by simulation. The agent plans the test, writes Python for a solver, and a miss returns to compose."""

# Modified by SolverGen contributors to route feedback to the selected backend's case.

from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import sympy as sp

from formalgen import composition as c
from formalgen.inference import Investigation, investigate

PLAN = """Plan a numerical test of the accepted mechanism model. State the question the test answers.
Choose one simulator from the available list. Follow the supplied question and suggestions when they are
given. A supplied design point is used as given. With none supplied, choose a point inside the declared
domain. Choose the readouts
that the simulation returns and the prediction of the model for each, written as an expression in the
terminal output, parameter, and input names of the model. Set the pass criteria before any solve. Return JSON with question,
simulator, reason, parameters and inputs (each maps a name to a number in the unit of the model), setup
(geometry, materials, loads, boundary conditions, units),
meshes (at least two, coarse to fine, each with a label), readouts (each with name, prediction, unit, rtol),
mesh_rtol, assumptions (a list), and scope. The simulation is an independent realization of the mechanism,
a continuum or structural model with its own geometry, material constants, loads, and boundary conditions.
It does not evaluate the laws of the model or assemble them numerically. State as assumptions the constants
that the realization needs and the model does not fix. Choose tolerances that such a realization can meet.
Compare only quantities that the model predicts."""

SCRIPT = """Write one self-contained Python script that runs the planned test with the chosen simulator.
Use the standard library, numpy, and the simulator. For CalculiX, write the input decks in the
working directory and run the executable named by the environment variable CCX. The script writes
results.json in the working directory with meshes, a list ordered coarse to fine, each with label, elements,
and readouts (a number for each planned readout name, in the planned unit), and with assumptions (a list).
Work only in the working directory. Do not use the network. Compute the readouts from the solver output
only, and do not fit them to the model. On a script or solver error you receive the previous script and its
output. Preserve the planned physics in a repair. Return JSON with script and scope. If the simulator
cannot represent the planned physics, return an empty script and explain in scope."""


def simulators(ccx='ccx'):
    return (['calculix'] if shutil.which(str(ccx)) else []) + (['jax'] if find_spec('jax') else [])


def judge(plan, expected, readouts):
    """Compare the finest mesh with the saved predictions and with the next coarser mesh."""
    rows = {r['name']: dict(observed=readouts[-1][r['name']], expected=expected[r['name']], unit=r['unit'], rtol=r['rtol'],
                            relative_error=readouts[-1][r['name']]/expected[r['name']] - 1,
                            mesh_change=readouts[-1][r['name']]/readouts[-2][r['name']] - 1) for r in plan['readouts']}
    for row in rows.values():
        row['passed'] = abs(row['relative_error']) <= row['rtol'] and abs(row['mesh_change']) <= plan['mesh_rtol']
    return rows


def design_point(points, measurement=None, **study):
    """Choose one supplied design point using predictions available before simulation."""
    if not isinstance(points, dict) or points.keys() != study["tests"].keys():
        raise ValueError("Supply a design point for each test.")
    for point in points.values():
        if (not isinstance(point, dict) or point.keys() != {"parameters", "inputs"} or
                not all(isinstance(v, dict) for v in point.values())):
            raise ValueError("Each design point must specify parameters and inputs.")
    report = investigate(**study)
    if not report["ranking"] or report["ranking"][0]["expected_bits"] <= 0:
        raise ValueError("No informative unobserved design point.")
    selected = report["policy"]["next_test"] if "policy" in report else report["ranking"][0]["test"]
    if measurement is not None:
        if measurement.get("points_sha256", c.digest(points)) != c.digest(points):
            raise ValueError("Recompute the experimental design for the revised points.")
        report["measurement"] = dict(measurement, test=study["tests"][selected])
    return points[selected], dict(report, selected=selected,
                                  design_sha256=c.digest(dict(study, points=points, measurement=measurement)))


def _update_design(report, rows, mesh_rtol):
    """Score only the frozen measurement when the numerical meshes agree."""
    from .discovery import measured_outcome

    selection = report.get("investigation", {})
    measurement = selection.get("measurement")
    if not measurement:
        return
    name = selection["selected"]
    row = rows.get(measurement["readout"])
    if not row or row["unit"] != measurement["unit"] or not abs(row["mesh_change"]) <= mesh_rtol:
        selection["update"] = dict(status="missing", reason="No matching mesh-stable readout.")
        return
    outcome = measured_outcome(measurement, name, row["observed"])
    study = Investigation(selection["posterior"], {name: measurement["test"]}, selection["cost_unit"])
    selection["update"] = study.observe(name, outcome)


def test(api, candidate, output, *, point=None, design=None, question=None, suggestions=None, ccx='ccx',
         llm_model=c.MODEL, max_attempts=3, timeout_s=3600):
    """Plan, run, and judge one simulation test of a static composition. A missed prediction is not repaired."""
    output = Path(output)
    if (output/'report.json').exists():
        # A restart continues the saved test. The plan, the predictions, and the earlier attempts stay as they are.
        plan, expected, report = (json.loads((output/name).read_text()) for name in ('plan.json', 'expected.json', 'report.json'))
        if "investigation" in report and report["model_sha256"] != c.digest(candidate):
            raise ValueError("Use a new test folder for a revised candidate.")
        if report['status'] != 'test_failed':
            return report
    else:
        if design is not None:
            if point is not None:
                raise ValueError("Specify a fixed point or an experimental design.")
            point, selection = design_point(**design)
            if "measurement" in selection:
                measure = selection["measurement"]
                hashes = measure.get("candidate_hashes")
                if hashes and c.digest(candidate) not in hashes.values():
                    raise ValueError("Recompute the experimental design for the revised candidate.")
                question = (question or "") + f" Include readout {measure['readout']} in {measure['unit']}."
        available = simulators(ccx)
        plan = c.ask(api, {}, 'simulation_plan', dict(model=candidate, point=point, question=question,
                     suggestions=suggestions, available_simulators=available), PLAN, output,
                     llm_model=llm_model, allow_empty_sources=True)
        assert plan['simulator'] in available and len(plan['meshes']) >= 2 and plan['readouts']
        if point:
            plan.update(parameters=point['parameters'], inputs=point['inputs'])
        values = plan['parameters'] | plan['inputs'] | c.evaluate_path(candidate, plan['parameters'], plan['inputs'])
        names = {k: sp.Symbol(k) for k in values}
        expected = {r['name']: float(sp.sympify(r['prediction'], locals=names).subs({names[k]: v for k, v in values.items()}))
                    for r in plan['readouts']}
        # The criteria and predictions are saved before any solve. The script writer does not receive the predicted values.
        c.save(output/'plan.json', plan)
        c.save(output/'expected.json', expected)
        report = dict(status='test_failed', target_stage='test', model_sha256=c.digest(candidate), plan_sha256=c.digest(plan),
                      question=plan['question'], simulator=plan['simulator'], expected=expected, attempts=[],
                      assumptions=plan['assumptions'], scope=plan['scope'], suggestions=suggestions)
        if design is not None:
            report["investigation"] = selection
        c.save(output/'report.json', report)
    done = report['attempts']
    feedback = dict(previous_script=(output/done[-1]['folder']/'test.py').read_text(), error=done[-1]['error']) if done else None
    for number in range(len(done) + 1, len(done) + max_attempts + 1):
        folder = output/f'attempt_{number:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        answer = c.ask(api, {}, 'simulation_script', dict(model=candidate, plan=plan, feedback=feedback), SCRIPT,
                       output, llm_model=llm_model, allow_empty_sources=True)
        if not answer['script'].strip():
            report.update(status='unsupported', reason=answer['scope'])
            break
        (folder/'test.py').write_text(answer['script'])
        run = subprocess.Popen([sys.executable, 'test.py'], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True, env=dict(os.environ, CCX=shutil.which(str(ccx)) or str(ccx)))
        try:
            out, err = run.communicate(timeout=timeout_s)
            log, code = out + err, run.returncode
        except subprocess.TimeoutExpired:
            os.killpg(run.pid, signal.SIGKILL)        # the solver runs that the script started stop with it
            log, code = f'Timed out after {timeout_s} s.\n' + run.communicate()[0], 1
        (folder/'run.log').write_text(log)
        error = None if code == 0 else log[-6000:]
        if error is None:
            try:
                meshes = json.loads((folder/'results.json').read_text())['meshes']
                readouts = [{r['name']: float(m['readouts'][r['name']]) for r in plan['readouts']} for m in meshes]
                assert len(readouts) >= 2 and all(math.isfinite(v) for row in readouts for v in row.values())
            except (OSError, ValueError, KeyError, TypeError, AssertionError) as problem:
                error = 'results.json is missing, incomplete, or not finite: ' + repr(problem)
        report['attempts'].append(dict(folder=folder.name, script_sha256=c.digest(answer['script']), error=error))
        if error is None:
            rows = judge(plan, expected, readouts)
            passed = all(row['passed'] for row in rows.values())
            report.update(status='passed' if passed else 'numerical_mismatch', target_stage='evidence' if passed else 'composition',
                          comparisons=rows, meshes=meshes)
            _update_design(report, rows, plan["mesh_rtol"])
            break
        feedback = dict(previous_script=answer['script'], error=error)
        c.save(output/'report.json', report)
    c.save(output/'report.json', report)
    return report


def loop(api, papers, goal, study, *, question=None, suggestions=None, design=None, ccx='ccx', rounds=3, llm_model=c.MODEL,
         supervised=True, registry=None, name=None):
    """Compose, test, and return the test result to the loop.

    A model that passes its test joins the registry when one is given. A model that misses goes back to one agent of
    the compose loop, chosen by the supervisory agent, and source review and Lean run again on the revision.
    """
    from formalgen import library, supervisor
    papers = c.paper_paths(papers)
    compose, run_test = (supervisor.supervise, supervisor.supervise_test) if supervised else (c.run, test)
    study = Path(study)
    for number in range(1, rounds + 1):
        result = compose(api, papers, goal, study, llm_model=llm_model)
        if not result['accepted']:
            return result
        candidate = c.result_records(result)[0]
        report = run_test(api, candidate, study/'tests'/f'round_{number:02d}', question=question, suggestions=suggestions, design=design,
                          ccx=str(ccx), llm_model=llm_model)
        result = result | dict(test=report, rounds=number)
        if report['status'] == 'passed' and registry is not None:
            entry = library.publish(result, registry, name)
            c.save(entry/'test.json', report)
            result['registry_entry'] = str(entry)
        if report['status'] != 'numerical_mismatch' or number == rounds:
            return result
        miss = {k: report[k] for k in ('question', 'simulator', 'comparisons', 'assumptions', 'scope')}
        case = c.case_path(papers, goal, study, llm_model=llm_model, backend=c.backend_name(api))
        if supervised:
            reason = supervisor.return_miss(api, case, goal, study, miss, llm_model=llm_model)
            if reason:
                return result | dict(reason=reason)
        else:
            supervisor.revisit(case, 'composition', miss, 'The simulation test missed the prediction.')
    return result
