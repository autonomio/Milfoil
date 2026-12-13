# Reasoning about change and relationships

Which condition changed first? What sustains it, what limits it, and which observation could tell two explanations apart? Use either tradition independently or combine them around one subject. The `symbolic` agent operation returns `hypotheses_only`. It keeps the traditional rules, the user's mapping and the proposed tests visible.

## Try a service desk

```sh
solvergen agent < examples/solvergen/changes.json
solvergen agent < examples/solvergen/pillars.json
```

The [first request](../examples/solvergen/changes.json) fixes six conditions from incoming load to delivery outcomes. Each condition occupies one line. The caller supplies five before/after observations. SolverGen determines the sixth by running `congestion` twice. Under a stationary single-server queue with Poisson arrivals and exponential service, increasing arrivals from 0.6 to 0.8 jobs/s at 1 job/s service raises mean queue wait from 1.5 to 4 seconds. The declared 3-second threshold is crossed. Exception reporting also starts.

- **Change.** Lines 2 and 4 change. The transition is 63 (After Completion) to 43 (Breakthrough). Zhu Xi gives line 4 priority. The [passage on preparing for leakage](https://github.com/mikkokotila/Yuzuan-Zhouyi-Zhezhong/blob/accfdea3f8756d03d249ab752eb34fa70fd4f174/translation/juan-08.md#L2645-L2651) prompts a question about preparedness. Who can act on a report before delivery fails?
- **Relationship.** The desk produces reports and is constrained by queue pressure. Applying [Sanming's generation and control cycle](https://github.com/mikkokotila/Sanming-Tongshui/blob/7135c3f6271990830266de2d0c9b80acabdaaeec/translation/juan-05.md#L24-L39) suggests testing whether that output can restrain the constraint. More incoming orders could also cause both signals.
- **Check.** At the same arrival rate, compare no reports, reports alone and reports that trigger extra service. The queue equation has no reporting input. At unchanged rates both first cases give 4 seconds. Raising service to 1.2 jobs/s gives about 1.67 seconds. The remaining empirical question is whether reporting actually changes service. Measure response time and effective capacity under matched load.

## Map another subject

Give a `subject` and one or both objects in a [versioned request](agents.md). Define positions, time windows, thresholds, units and roles before looking for a reading. These choices are modern analogies. If another defensible order changes the recommendation, report that dependency. If six meaningful observations are unavailable, use relationships alone.

### I Ching

- Supply `"iching":{"hexagram":1,"moving":[1]}` or the equivalent `"iching":{"lines":[9,7,7,7,7,7]}`. Read from the bottom. Six and eight are broken, seven and nine solid. Six and nine change.
- Alternatively provide six named `positions`, each with boolean `before` and `after` (true is solid). A position may instead specify a phenomenon `model`, an `output`, an inclusive `at_least` threshold and both input dictionaries. Check [model assumptions](phenomena.md) first. The response includes the numeric values.
- Inspect the lower and upper trigrams, changes in opposite polarity between neighbors and corresponding positions three apart, and `priority`. The [Primer in Juan 20](https://github.com/mikkokotila/Yuzuan-Zhouyi-Zhezhong/blob/accfdea3f8756d03d249ab752eb34fa70fd4f174/translation/juan-20.md#L511-L631) specifies the order. The [compilers discuss objections](https://github.com/mikkokotila/Yuzuan-Zhouyi-Zhezhong/blob/accfdea3f8756d03d249ab752eb34fa70fd4f174/translation/juan-20.md#L4271-L4273). Each figure's `question` is a modern prompt.

### BaZi

Set `bazi.factors` to one to ten objects with a unique `name` and a `role` relative to the focal activity. A `peer` is of the same kind, an `output` is produced by it, an `asset` is under its control, a `constraint` controls it, and `support` sustains it. In this order each phase generates the next and restrains the one two steps ahead, wrapping around. Use `polarity` of `same` or `opposite` only with independent justification. Otherwise both Ten Gods candidates remain visible.

A factor's `when` can be `before`, `after`, `both` (default), or `indicator` to share an I Ching position's exact name and states. Only coexisting factors produce pair tests. When priority passages refer to named lines, `selected_tests` indexes the tests involving those lines, starting at zero. The probes and directions are proposals to challenge.

For traditional inputs use the [second request](../examples/solvergen/pillars.json). Compute the calendar separately with the pinned Eight-Characters engine. From its `compute_engine_payload` result, build the request's `bazi` object with

```python
bazi = {name: p["stem"]["chinese"] + p["branch"]["chinese"]
        for name, p in payload["pillars"].items()}
```

Keep boundary alternatives separate. SolverGen checks valid pairs and the year/month and day/hour stem conventions. It does not establish a date. Inspect visible and hidden stems relative to the day master, Standard interactions, and how an optional `period` adds interactions or completes partial ones. This measures rule matches only. Strength, actual transformations and personal predictions are outside the calculation.

## Read the editions

The agent works offline with source links by default. To include passages set top-level `"excerpts":true` after installing the texts. Each excerpt carries a pinned source link and truncation flag. Search across the volumes for other commentators.

```sh
solvergen texts install
solvergen texts find "overreaching dragon" --work iching
solvergen texts find "what generates me" --work sanming
```

The [reader](https://reader.nektari.fi/) points to the English translations. The [manifest](../solvergen/data/symbolic.json) pins 24 files from [Yuzuan Zhouyi Zhezhong](https://github.com/mikkokotila/Yuzuan-Zhouyi-Zhezhong/blob/accfdea3f8756d03d249ab752eb34fa70fd4f174/RIGHTS.md), 13 from [Sanming Tongshui](https://github.com/mikkokotila/Sanming-Tongshui/blob/7135c3f6271990830266de2d0c9b80acabdaaeec/LICENSE.md) and the [Eight-Characters taxonomy](https://github.com/mikkokotila/Eight-Characters/blob/36648ebacc8f9e976860e13178825e38f7ebb50b/canon/Taxonomy.md). Their texts remain under their respective terms. The package includes derived rule tables and the [Eight-Characters MIT notice](../solvergen/data/Eight-Characters-MIT.txt).

The installer verifies SHA-256 digests and caches files under `~/.local/share/solvergen/texts`. For offline import, put the three repositories at their pinned revisions in a common parent under their exact names and run `solvergen texts install --from-dir PARENT`. To regenerate the tables, maintainers can run `python scripts/import_symbolic.py PARENT` with the trusted Eight-Characters checkout and its dependencies. This imports upstream Python code, verifies the 100 stem relationships and checks all 32 charts in both directions against the figures extracted from Juan 1–8.
