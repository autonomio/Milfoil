# Relationship studies and local data

The `relationships` catalog covers expectation updates, conditional cooperation,
turn timing, actor and partner effects, within-couple deviations, friendship
distance and regional neural contrasts. The studies and checks run offline.

```sh
solvergen relationships
solvergen relationships reciprocity --check
solvergen relationships dynamics --plan > dynamics.json
solvergen dynamics.json
solvergen equations relationships/trust-update --dimensions --check examples/equations/relationships-trust.json
solvergen equations relationships/actor-partner --check examples/equations/relationships-conversation.json
```

Select `trust`, `reciprocity`, `responsiveness`, `dynamics` or `neuroscience`.
Omit the topic for all ten summaries. The trust example uses an
illustrative learning rate of 0.2. The conversation example uses the reported
friend slopes and varies partner response time by up to one standard deviation
with all other contributions held at zero.

`--check` asks Z3 whether each comparison holds for every weighting of the
listed differences. Counterexamples are expected. For example, fixed partners
cooperated more often overall, but less often after both players defected.
These checks cover the sampled observations and rounded estimates. They do
not refit models, establish causality or predict an individual's behavior.
The fMRI contrasts use separate observational data. The fNIRS study supplies
protocol details and a reported direction only.

To reproduce the aggregates, put [fix.csv and rand.csv](https://github.com/eladiomontero/PairwiseStrategies/tree/56bdef8518532b5f3602ead19c83a322edced8e6)
and [source_data.csv](https://github.com/lisashen-syx/Neural-Similarity-Predicts-Whether-Strangers-Become-Friends/tree/cc831559826fa7899ca7f81bf41fe9e99c73e11e)
in one directory. Run `python scripts/import_relationships.py DIRECTORY` and
compare its output with [aggregates.json](../formalgen/data/relationships/aggregates.json).
The importer verifies all three digests. [Study records](../formalgen/data/relationships/studies.json)
give publication and table locations. The [four-week couples study](https://rdc-psychology.org/en/zygar-hoffmann_2020)
provides individual records separately through its scientific-use process.

## Four-week couples study

`solvergen relationships dynamics` includes the published recall and communal
behavior estimates and a separate descriptive analysis (`sampling`) of the
same archive. The latter uses 63,603 completed scheduled prompts from 557
people. It retains respondents excluded by the published models. The mean
was 7.8565 out of 10 across prompts and 7.8162 when weighting people equally.

On 28,747 matched occasions in 277 couples, partners' scores correlated
at 0.5342 overall and 0.4318 after subtracting each person's matched mean.
Matching uses the same day, prompt index and survey type. It does not imply
simultaneous responses. The behavior ratings come from one respondent.
The weekly means pool different sets of respondents and cannot establish
individual change. The retrospective correlations use 513 completed
post-study questionnaires. All comparisons are descriptive.

Data credit goes to Zygar, C., Hagemeyer, B., Pusch, S. & Schönbrodt, F. D.
(2020), [ZPID couples study](https://doi.org/10.5160/psychdata.zrce18mo99_v20000).
The [study record](../formalgen/data/relationships/studies.json) includes the
archive citation and scoring rules. With your own [scientific-use license](https://doi.org/10.23668/psycharchives.4988)
and pandas, run `python scripts/summarize_couples.py /path/to/zygar_0078.zip`
to reproduce [the pooled results](../formalgen/data/relationships/sampling.json).
The script checks the archive digest and reads only the needed columns.

## Local study data

Keep the scientific-use archive outside the checkout. Use the complete ZIP
directly or an extracted table. These commands read local files without
uploading them or extracting the archive to disk.

```sh
solvergen relationships --local ~/Downloads/zygar_0078.zip
solvergen relationships --local ~/Downloads/zygar_0078.zip --column RS3 --target 5 10 --check
solvergen relationships --local ./flags_data.tsv --column flag.sums
```

By default SolverGen reads `zrce18mo99_fd4.tsv` and applies the
[authors' scoring formula](https://osf.io/psqx8/files/osfstorage/5f8807ab37b6bb0178309382)
`(RS1 + RS3 + 10 - RS4) / 3` to complete 0–10 ratings. This is a raw
observation-weighted mean including setup and partial surveys with all three
ratings (64,182 observations). It does not reproduce the study's exclusions,
person-level averaging or fitted models. Use `--member NAME` for another
table in a ZIP and `--column NAME` for one numeric field in a UTF-8 TSV or
CSV. Blank and `NA` values count as missing. With `--target LOW HIGH`,
`--check` checks the mean against inclusive bounds and `--plan` exports
only the measure name, counts, mean and arithmetic check. Review aggregates
for sensitivity before sharing or journaling them.
