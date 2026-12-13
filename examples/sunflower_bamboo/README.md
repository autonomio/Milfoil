This example mutation from the [original study](../../docs/provenance.md) combines a sunflower phototropism model with bamboo-inspired radial grading. It compares aligned and diagonal reinforcement in a bonded laminate. `manifest.json` identifies the accepted model and records the hash of each input file.

| File | Content |
|---|---|
| `candidate.json` | The accepted 11-map composition |
| `reference.json` | Independently derived interface definitions and output equations |
| `certificate.lean` | Archived composition proof |
| `proofs.json` | Lemmas and proof terms used to compile the current obligations |
| `workflow.json` | The change to the material law, output comparisons, and units |
| `provenance.json` | Map colours and the hash of the model they describe |
| `point.json` | Parameter and input values for evaluating the equations |
| `test.json` | Archived pure-bending test and acceptance tolerances |
| `live.json` | Protocol for generating new CalculiX inputs |
| `solver/` | Six saved CalculiX reaction files, two states on three meshes |
| `evidence.json` | Additional simulations, failed tests, and unresolved checks |
| `manifest.json` | Model identifiers and file hashes |

Composition compiles the required Lean proofs and compares all 55 outputs with the reference equations at the saved evaluation point. Discovery displays the recorded replacement of the free off-axis wall law with a bonded laminate law. Test compares bending rigidity with CalculiX results. The [workflow instructions](../../docs/workflow.md) explain how to run these steps.

The evaluation uses force and work requirements of 1 N and 1 J, with 1 mm clearance, to supply positive inputs to the map equations. These algebraic test inputs do not establish measured actuation capacity. The beam length in this evaluation is 0.8 m, as in the reference design of the paper. The independent pure-bending specimen is 400 mm long; its section rigidity is independent of specimen length.

The pure-bending calculation uses `B = M L / phi`, with moment in N mm, length 400 mm, and rotation 0.01 rad. The result is converted to N m². Each fine-mesh rigidity and their ratio must agree with the model within 10%, and each medium-to-fine change must remain below 1%. The predicted ratio is 2.460 and the fine-mesh ratio is 2.447. The default run recomputes these comparisons from saved C3D20R results.

Live testing generates 64-element and 384-element C3D20R meshes for each reinforcement state using the saved geometry and material properties. The generated inputs must satisfy the same numerical and mesh criteria. Their geometry, material assignments, and boundary conditions require review.

`evidence.json` records the simulations of the whole member and the tests that failed, as in Supplementary Table 2 of the paper.

Mesh refinement for the whole member and sensitivity to the number of diagonal reinforcement bundles remain unresolved. Fiber orientation is prescribed, and switching hardware is not simulated. The archive contains a composition proof but no separate proof of inheritance from the parent models. Experimental validation and renewed source review require additional measurements and the original papers, respectively.
