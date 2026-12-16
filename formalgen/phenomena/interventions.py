"""Explicit example contrasts for the numbered phenomena.

A control axis varies between model runs. Only kind "control" denotes a
prescribed action in the setup. "simulation" compares model assumptions and
"observation" compares contexts or sampling points. Neither implies agency.
"""

from math import pi
from typing import NamedTuple

from . import FAMILIES, _resolve, model


class _Contrast(NamedTuple):
    name: str
    kind: str
    axis: str
    alternatives: tuple[float, ...]
    description: str
    uncertain: tuple[str, ...] = ()
    displays: tuple[str, ...] = ()


# Keep the SPEC example as the first point. Only the alternatives live here, with displays where some outputs stay idle.
_CONTRASTS = {
    "balance": _Contrast(
        "Balanced flow", "control", "inflow", (2,),
        "Match inflow to outflow and check whether the tank volume stays constant.",
        displays=("volume", "change")),
    "heat": _Contrast(
        "Double heat capacity", "simulation", "C", (40,),
        "Double heat capacity at fixed conductance and compare temperature and outward power at ten seconds.",
        uncertain=("G",)),
    "diffusion": _Contrast(
        "Pulse spreading", "observation", "time", (6,),
        "Measure variance and center density again after twice the elapsed time.",
        uncertain=("D",)),
    "advection": _Contrast(
        "Flow reversal", "control", "velocity", (-2,),
        "Reverse the flow and compare the pulse position and the reading at the same probe."),
    "conversion": _Contrast(
        "Double reactant", "control", "initial_a", (16,),
        "Double the initial amount of A and compare conversion and final A plus B in each vessel.",
        uncertain=("rate",)),
    "radiation": _Contrast(
        "Two equal layers", "control", "length", (4,),
        "Double the path length and test whether transmission squares at fixed absorption.",
        uncertain=("absorption",),
        displays=("radiance", "transmission")),
    "inertia": _Contrast(
        "Force removal", "control", "force", (0,),
        "Remove the applied force and check whether the initial velocity persists."),
    "field": _Contrast(
        "Radial decay", "observation", "radius", (4,),
        "Double the probe distance and compare the decay of potential and acceleration.",
        uncertain=("mu",),
        displays=("potential", "acceleration")),
    "elasticity": _Contrast(
        "Equal bar stiffness", "simulation", "modulus_a", (1e9,),
        "Match the two moduli at fixed load and compare the extension and the load on each bar.",
        uncertain=("modulus_b",),
        displays=("extension", "force_a", "force_b")),
    "dissipation": _Contrast(
        "Motion reversal", "control", "velocity", (3,),
        "Reverse the velocity and check which changes sign, drag force or dissipated power.",
        uncertain=("drag",)),
    "contact": _Contrast(
        "Elastic impact", "simulation", "restitution", (1,),
        "Compare partial and complete restitution at the same incoming velocities.",
        displays=("left_after", "right_after", "impulse")),
    "fatigue": _Contrast(
        "Nominal damage threshold", "control", "cycles_b", (40,),
        "Add ten cycles to the second block and check whether cumulative damage reaches one.",
        uncertain=("life_a", "life_b")),
    "phase": _Contrast(
        "Latent heat input", "control", "energy", (0,),
        "Compare heat input with no added heat at the transition temperature.",
        uncertain=("latent_heat",)),
    "aggregation": _Contrast(
        "Faster breakup", "simulation", "split", (2,),
        "Double the breakup rate at the same counts and compare net pair formation.",
        uncertain=("join",),
        displays=("singles_rate", "pairs_rate", "units", "settled_singles", "settled_pairs", "settled_groups")),
    "feedback": _Contrast(
        "React or replay", "control", "replay", (1,),
        "Cool the surroundings by ten degrees. Compare reacting to each reading with replaying the commands of the calm run."),
    "delay": _Contrast(
        "Frequency and lag", "control", "frequency", (1,),
        "Double frequency at fixed transport delay and compare the unwrapped phase lag.",
        uncertain=("delay",)),
    "memory": _Contrast(
        "Stress relaxation", "observation", "time_s", (6,),
        "Compare residual stress and its decay rate at two times after the same step.",
        uncertain=("fast_s", "slow_s")),
    "hysteresis": _Contrast(
        "Relay history", "observation", "previous", (0,),
        "Compare both previous states at the same signal between the switching thresholds."),
    "oscillation": _Contrast(
        "Resonance sweep", "control", "drive", (1, 1.97, 3),
        "Compare displacement amplitude, phase lag and speed below, at and above the speed peak.",
        uncertain=("damping", "stiffness"), displays=("amplitude_m", "lag_rad", "speed_m_s")),
    "wave": _Contrast(
        "Half-wave cancellation", "control", "difference", (0,),
        "Compare a half-wavelength path difference with equal coherent paths.",
        uncertain=("wavelength",)),
    "bifurcation": _Contrast(
        "Pitchfork onset", "simulation", "mu", (0, -4),
        "Move the parameter through zero and count equilibria at the same perturbation."),
    "synchronization": _Contrast(
        "Locking threshold", "simulation", "coupling", (5, 6),
        "Raise coupling to and above the detuning and distinguish zero slip from stable locking.",
        uncertain=("detuning",),
        displays=("locked", "mean_slip")),
    "pattern": _Contrast(
        "Spatial instability", "simulation", "wave_number", (0, 4),
        "Compare growth of a spatial mode with the uniform mode and a shorter wavelength.",
        uncertain=("diff_a", "diff_b")),
    "chaos": _Contrast(
        "Trajectory separation", "observation", "steps", (0, 5),
        "Compare the same nearby trajectories at the start and after five and ten iterations."),
    "criticality": _Contrast(
        "Through the transition", "simulation", "coupling", (0.3, 0.6),
        "Compare how far spins agree and whether a plane orders below, at and above the critical coupling."),
    "quantum": _Contrast(
        "Phase interference", "control", "phase", (0, pi),
        "Compare readout probabilities at different phase shifts and fixed visibility.",
        uncertain=("visibility",)),
    "entanglement": _Contrast(
        "Measurement axes", "control", "angle", (0,),
        "Compare the predicted CHSH margin for angled and coincident axes at fixed visibility.",
        uncertain=("visibility",)),
    "fluctuations": _Contrast(
        "Fair steps", "simulation", "p_up", (0.5,),
        "Remove step bias and compare the upper-hit probability with the starting fraction."),
    "switching": _Contrast(
        "Initial occupancy", "simulation", "initial", (1,),
        "Compare initially active and inactive populations after the same ten steps.",
        uncertain=("enter", "leave")),
    "renewal": _Contrast(
        "Age dependence", "observation", "age", (0,),
        "Compare event probabilities over the next two seconds for new and surviving intervals.",
        uncertain=("scale", "shape")),
    "branching": _Contrast(
        "Critical reproduction", "simulation", "p", (0.5,),
        "Reduce mean offspring to one at the same founder count and compare extinction.",
        displays=("mean", "extinction")),
    "extremes": _Contrast(
        "Shorter observation window", "observation", "draws", (100,),
        "Compare the probability of at least one exceedance in 1,000 draws and 100 draws.",
        uncertain=("tail",),
        displays=("exceedance",)),
    "attachment": _Contrast(
        "Degree advantage", "observation", "degree", (1,),
        "Compare link probabilities for nodes of different degrees at fixed network size.",
        uncertain=("offset",)),
    "percolation": _Contrast(
        "One open link per node", "simulation", "p", (0.2, 0.3),
        "Open bonds until each node has more than one open link. One piece then spans a share of the large network."),
    "cascade": _Contrast(
        "Seed separation", "control", "spacing", (12,),
        "Compare adjacent and opposite seeds on the same ring at fixed seed count.",
        uncertain=("threshold",)),
    "consensus": _Contrast(
        "One-way trust", "simulation", "a", (0,),
        "Remove one direction of influence and compare the estimates and remaining gap.",
        uncertain=("b",)),
    "sorting": _Contrast(
        "Mild preference", "simulation", "threshold", (0,),
        "Let everyone ask for about a third of similar neighbors or for none, and compare how far the crowd separates."),
    "congestion": _Contrast(
        "Approach saturation", "simulation", "arrival_rate", (950, 990),
        "Compare queue delays as traffic approaches service capacity from below.",
        uncertain=("service_rate",)),
    "routing": _Contrast(
        "Bridge bottleneck", "control", "bridge", (3, 4),
        "Increase crossover capacity until another edge limits throughput."),
    "growth": _Contrast(
        "Crowding", "simulation", "initial", (75,),
        "Compare growth from low and high initial populations at the same capacity.",
        uncertain=("capacity", "rate_per_year")),
    "inheritance": _Contrast(
        "Faithful copying", "simulation", "loss", (0,),
        "Remove copying errors from A to B while keeping both types equally successful.",
        uncertain=("gain",),
        displays=("fraction", "changed")),
    "selection": _Contrast(
        "Reversed advantage", "simulation", "gap_vs_B", (-1,),
        "Reverse the payoff advantage against B and compare A's frequency from the same start."),
    "interaction": _Contrast(
        "Consumer pressure", "simulation", "consumers", (6,),
        "Triple consumer numbers at fixed resource abundance and compare both growth rates.",
        uncertain=("growth", "contact", "yield_factor", "loss"),
        displays=("resource_rate", "consumer_rate")),
    "sampling": _Contrast(
        "Resolve an alias", "control", "sample_rate", (20,),
        "Double the sampling rate and test whether the original frequency is recovered.",
        uncertain=("frequency",),
        displays=("alias", "sample", "backwards")),
    "channel": _Contrast(
        "Random bit flips", "simulation", "flip", (0.5,),
        "Raise the flip probability to one half at fixed input bias and compare capacity.",
        displays=("output_one", "capacity")),
    "compression": _Contrast(
        "Lossless limit", "control", "distortion", (0,),
        "Require exact reconstruction and compare the minimum bit rate at fixed source speed."),
    "computation": _Contrast(
        "Prefix memory", "observation", "initial", (2,),
        "Feed the same bits after different prefix remainders and compare acceptance."),
    "inference": _Contrast(
        "Uninformative evidence", "simulation", "alternative", (0.8,),
        "Equalize event likelihoods and check whether one observation leaves the prior unchanged.",
        uncertain=("prior", "likelihood")),
    "learning": _Contrast(
        "Adaptation rate", "simulation", "rate", (1,),
        "Compare partial and complete error correction after the same observed reward.",
        displays=("prediction_error", "next_expectation")),
    "decision": _Contrast(
        "Value of exploration", "simulation", "plays", (1,),
        "Remove the second play and check whether the preferred first action changes."),
    "strategy": _Contrast(
        "Less weight on the future", "simulation", "discount", (0.25,),
        "Lower the discount factor below the cooperation threshold at fixed payoffs."),
    "signaling": _Contrast(
        "Cheaper imitation", "simulation", "low_cost", (2,),
        "Reduce the low type's signaling cost and test whether strict separation survives."),
    "market": _Contrast(
        "Supply shift", "simulation", "supply_base", (5,),
        "Raise supply at every price and compare the clearing price and volume at fixed demand.",
        uncertain=("supply_slope", "demand_slope"),
        displays=("price", "quantity")),
    "matching": _Contrast(
        "Program priority", "simulation", "program0", (0,),
        "Reverse the contested program's ranking and compare both assignments."),
    "voting": _Contrast(
        "Additional first-choice votes", "simulation", "abc", (9,),
        "Add five A-first ballots ranking B second and compare the plurality and Borda winners."),
    "allocation": _Contrast(
        "Relax the cap", "control", "cap_a", (9,),
        "Raise the cap on A above its unconstrained share and compare both allocations."),
    "behavior": _Contrast(
        "Response to an urge", "simulation", "if_present", (0.5, 0.25),
        "Hold opportunity and urge frequency fixed. Compare action and unacted urges.",
        uncertain=("state", "if_absent"),
        displays=("action", "with_state", "without_state", "state_only")),
    "causation": _Contrast(
        "Treat both kinds alike", "simulation", "treated_a", (0.2,),
        "Give the treatment to the same share of both kinds and compare the difference found with the effect.",
        uncertain=("share_a",),
        displays=("association", "effect")),
    "scaling": _Contrast(
        "Growth in proportion", "simulation", "exponent", (1, 1.15),
        "Keep both sizes and compare an amount that lags behind size with one in proportion and one that outruns it.",
        uncertain=("amount",),
        displays=("new_amount", "per_unit")),
    "work": _Contrast(
        "Hotter source", "control", "hot_K", (400, 900),
        "Take the same heat from a cooler and a hotter source and compare the work it can do.",
        uncertain=("share",),
        displays=("work_J", "limit", "at_full_power")),
    "pooling": _Contrast(
        "Risks with something in common", "simulation", "correlation", (0.05, 0.25),
        "Pool as many risks when they share a cause and compare the spread that is left.",
        uncertain=("spread",),
        displays=("average_spread", "floor", "worth_of")),
    "delegation": _Contrast(
        "Smaller bonus", "simulation", "bonus", (25, 20),
        "Lower the bonus to and then below the least one that makes effort pay. Compare effort and what the owner keeps.",
        uncertain=("cost", "success_idle"),
        displays=("tries", "owner")),
    "complementarity": _Contrast(
        "From substitutes to complements", "simulation", "substitution", (1, -2),
        "Keep both amounts and compare ingredients that replace each other with ones that need each other.",
        uncertain=("weight_a",)),
    "landscape": _Contrast(
        "Rougher and smoother", "simulation", "slope", (0, 3),
        "Keep the number of traits and change how much single traits count against their combinations. Compare the peaks.",
        displays=("peaks", "favored_peak")),
}


def intervention(name):
    """Return a fresh JSON-ready example with the baseline first on its axis.

    Uncertain parameters are candidates for sensitivity analysis. They stay
    fixed here. No distributions or missing inputs are inferred for user runs.
    """
    name = _resolve(name)
    spec = model(name).SPEC
    contrast = _CONTRASTS[name]
    fixed = dict(spec["example"])
    baseline = fixed.pop(contrast.axis)
    roles = dict.fromkeys(fixed, "fixed")
    roles.update(dict.fromkeys(contrast.uncertain, "uncertain"))
    roles[contrast.axis] = "control"
    return dict(model=name, name=contrast.name, kind=contrast.kind, description=contrast.description,
                agency=FAMILIES[name]["descriptors"]["Agency and resources"], domain=spec["domain"],
                fixed=fixed, controls={contrast.axis: [baseline, *contrast.alternatives]},
                displays=list(contrast.displays or spec["outputs"]), roles=roles,
                units={"inputs": dict(spec["inputs"]), "outputs": dict(spec["outputs"])})
