# SolverGen examples

- [Compile, run and replay a study](../docs/experiments.md) with the [experiment manifests](experiments/).
- [Predict a volume](solvergen/agent.json) or [check the entire range](solvergen/tank.json) in the [first example](../docs/quickstart.md).
- [Evaluate a spring with several solvers](solvergen/README.md) or inspect the [pressure fixture](calculix/pressure.json).
- [Compare experiments](solvergen/investigation.json) and [replay a selection policy](solvergen/adaptive-investigation.json).
- [Check catalog equations](../docs/equations.md) using the [example inputs](equations/).

## Compose a model from two sources

A sunflower phototropism model and a bamboo radial grading model are composed, and their mutation is the [sunflower and bamboo laminate](sunflower_bamboo/README.md). The notebooks regenerate its proof obligations before evaluating the equations and testing the predictions.

| Composition | Physical response | Evidence |
|---|---|---|
| Delayed phototropic bending of an unloaded planar rod | Fixed light through delayed auxin transport, growth, rod equilibrium and shared tip feedback | [Diagram](compositions/plant_phototropism/composition.png) · [Proof](compositions/plant_phototropism/certificate.lean) · [Source scope](compositions/plant_phototropism/provenance.json) |
| Bamboo radial grading and bending stiffness | C1 radial modulus profile to exact moments, matched rigidity and static stiffness | [Diagram](compositions/bamboo_radial_gradient/composition.png) · [Proof](compositions/bamboo_radial_gradient/certificate.lean) · [Radial proof](compositions/bamboo_radial_gradient/static_supplement/radial_certificate.lean) |

The [registry](registry.json) holds the mathematical records of both compositions.
