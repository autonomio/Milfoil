# Audit a composition proof

`verification.verify` generates Lean statements for a candidate and compiles their proofs against an independently derived reference. It writes `certificate.lean` and a verification record in `verification.json`. `verification.accepted` checks that this record reports success for the same candidate, reference, source record, and proof file before later stages reuse it.

| Check | Required evidence |
|---|---|
| Input identity | Matching candidate, reference, source, and certificate hashes |
| Domains and expressions | A nonempty parameter space, a state in every object at every valid parameter value, defined expressions, matching dimensions, and maps that preserve target domains |
| Composition | Agreement of the selected path with the reference and any additional declared route equations |
| Category structure | All required object, arrow, identity, associativity, and family-arrow equality declarations |
| Dynamics | Derivative, domain, and vector-field obligations for a `continuous_chain` |
| Kernel audit | Successful compilation and allowed axiom dependencies for generated declarations and required foundations |

The axiom audit permits `propext`, `Classical.choice`, and `Quot.sound`. Dependencies on `sorryAx` or other unapproved axioms fail acceptance. The checker derives the required nonemptiness and categorical declarations from the candidate, then compares them with the compiled proof. Supplementary Methods, section 5, of the [original study](provenance.md) describes the archived verification contract.

`lean/Static.lean` holds the parameter-indexed families of the algebraic route, and `lean/Dyn.lean` holds the dynamical morphisms. `formalgen/lean_static.py` generates expression and domain obligations. `formalgen/leangen.py` instantiates dynamic morphisms. `formalgen/verification.py` generates categorical declarations for the selected maps.

Real division and several elementary functions are totalized in Lean. The generator therefore emits separate guards for their intended mathematical domains, including guards inside predicates. Dimension checks compare rational exponent vectors for metres, kilograms, seconds, kelvin, amperes, and moles. Equal dimensions establish neither equal physical quantities nor a numerical unit conversion.

The [parameter range check](https://github.com/lamm-mit/FormalGen/commit/faeb7cf00418dd8f9735325f16b9d16e8d6c1b61) requires at least one valid parameter setting. For every valid setting, each object must admit a state. Regenerate saved proofs that predate this check before reusing them.

Proof repair can replace proof terms and add proved helper lemmas. It cannot change generated definitions, assumptions, or existing theorem statements. Changing a mathematical claim requires generating and verifying a new certificate.

The output folder also contains `inputs.json` and `generated.lean`. The verification record stores the schema version, representation, input hashes, categorical checks, compiler output, and axiom dependencies. Later stages check this record without recompiling. Calling `verification.verify` recompiles the proof.

`composition.run` also requires source review and a check that the composition implements the declared physical relations. A standalone mathematical verification does not repeat the source review. Numerical agreement requires solver results, and experimental validation requires measurements.

`scripts/replay_certificates.py` recompiles archived certificates as written. `library.verify_case` generates the current obligations for a saved static example and compiles its supplied proof terms. Use the latter before running the notebook workflow.
