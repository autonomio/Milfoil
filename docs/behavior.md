# Behavior change

Start with one person, their chosen goal, an observable action, the alternatives and a time window. A lower action rate can reflect fewer opportunities, fewer urges or a change in response. Measure them separately. Ask what the person values and what costs to them or others would rule out a gain.

Select **Behavior change** in the workbench, or inspect the same canon through Python, CLI or the agent. The examples below use synthetic rates. The study calibration appears separately with `--check`.

```sh
milfoil phenomena behavior --check
echo '{"version":"milfoil/v1","operation":"phenomenon","name":"57","check":true}' | milfoil agent
milfoil equations behavior/response --dimensions --check examples/equations/behavior-response.json
milfoil run examples/experiments/behavior.yaml > response.json
milfoil replay response.json
milfoil run examples/experiments/practice.yaml > practice.json
milfoil phenomena switching --check
```

## Analyze observations

The five lenses support scalar calculations and analyses of observations. Start with one of the 14 studies below for a broad question. For a specific mechanism, use any of the 153 source IDs directly. Each ID has an input schema, a synthetic example and a calculation. The source record describes the measurement, proposed model, field test and limits. Numerical fitting uses SciPy from `milfoil[solvers]`.

```sh
milfoil behavior                         # index of studies and sources
milfoil behavior --source B02            # passage, proposed measurement, test and limits
milfoil behavior B02                     # input schema, example and links to studies
milfoil behavior B02 --example           # onset, persistence, preoccupation and reverse lags
milfoil behavior I01 --example           # Fogg model and probability contours
milfoil behavior B06 observations.json   # four efforts, including intensity during maintenance
milfoil behavior R04                     # schema and example inputs
milfoil behavior R04 --example           # run the example
milfoil behavior R04 episodes.json       # run your own data
echo '{"version":"milfoil/v1","operation":"behavior","study":"R03","data":{"reported":0.32,"sensitivity":[0.7,0.9],"specificity":[0.95,1]}}' | milfoil agent
```

In the R04 example, three of six opportunities end in action. Suppose that when craving arises, the conditional chance of clinging falls from two thirds to one fifth. How often would the person act if everything else stayed the same?

```python
from milfoil import analyze_behavior

data = analyze_behavior("R04")["example"]
data["replace"] = {"clinging": {"1": {"0": 0.8, "1": 0.2}}}
result = analyze_behavior("R04", data)
arm = result["estimates"]["arms"]["pause"]["all"]
print(arm["observed"]["risk"], arm["scenario"]["action"])  # 0.5 0.325
```

The replacement changes the prediction to **32.5%**. Craving still arises in half the windows. The example uses separate observations for each stage, including action without craving. Propagation assumes each transition depends only on the preceding stage within context and arm, with access gating action independently. An unobserved branch with positive mass stops the calculation. To test whether training causes a change, assign equal-length pauses with and without the instruction to notice, retain everyone in their assigned groups and measure subsequent outcomes. A simulated transition cannot establish that effect.

| Study | Calculation | What to check |
| --- | --- | --- |
| R01 Opportunity | Tabulate eligible windows, conditional responses and possible scheduled risks with missing outcomes. Estimate attempts per exposure and completions per attempt. | Wilson intervals assume independent trials. Empty branches have no measured response rate. |
| R02 Prompt | Fit intercept, additive and interaction logistic models to eligible decisions with independent working correlation and person-clustered errors. Compare risks and calibration by ease. | Use assignment, keep detection separate and specify any ridge penalty. A person omitted entirely from training counts as a new person. |
| R03 Detection | Invert sensitivity and specificity or intersect the feasible ranges. With calibrated emissions and transition rates, filter and smooth a binary hidden state. | Report fractions condition on eligibility. Missing probes carry no signal. Smoothed states use future information. The bounds express compatibility with stated rates. |
| R04 Pathway | Compare observed episodes, onset, persistence, reverse conditioning and stage substitutions. Fit within-person lagged ratings by cumulative logit or linear regression. | Use separate windows in temporal order. Provide the next rating only for a valid linked pair. Leave it null across gaps or split boundaries. |
| R05 Timing | Fit both choices and times by a [two-boundary diffusion likelihood](https://www.sciencedirect.com/science/article/pii/S0022249609000200) with unit noise and a midpoint start. Estimate [stop time](https://elifesciences.org/articles/46323) separately using the integration method. | Use seconds. Go omissions take the longest observed time. Inspect response probability, trigger failures, failed-stop latency and sample size before interpreting a race estimate. |
| R06 Choice | Fit hyperbolic, exponential and reward-per-time alternatives by binary likelihood. Fit matching by binomial allocation counts. | Use positive reinforcement rates and a common time overhead. Vary amounts and delays independently. Suppress unidentified estimates. |
| R07 Learning | Update chosen values and all repetition traces within the visited cue. Fit softmax repetition, reward, hybrid and optional planning models. A full table of potential rewards runs simulation and refitting for every rival. | Choice precedes reward. Plan scores must be known before choice. Held-out trials are scored before updating. Repeat recovery across seeds before interpreting a mechanism. |
| R08 Retrieval | Fit recall half-life, optionally compare independent retrieval from earlier rehearsals, and compare flat, elapsed-time and repetition curves with subject random intercepts when supported. | Supply time since each rehearsal in the same unit. Check how much of the fitted rise was observed. Record action after recall separately. |
| R09 Effort | Fit linked entry and exit, stationary share, forecasts, survival with censoring, geometric and interval-censored Weibull spells. | Use separate wanted and unwanted histories with equally spaced slots. Null breaks a link. Duration analysis requires known onsets. Stationarity need not imply convergence. |
| R10 Adaptation | Compare [adaptive trial rules](https://pmc.ncbi.nlm.nih.gov/articles/PMC12594441/) by products of inverse assignment probabilities. Retain the full randomized denominator and compare paired contributions. | Encode stage and history in each decision key. Stop at withdrawal. Inspect matched paths, effective sample size and support. |
| R11 Control | Fit a scalar lagged response or supply dynamics. Enumerate permitted schedules and check burden and state limits through withdrawal. Compare against no support. | Without a cost weight inspect the trade-off frontier. The calculation simulates outcomes and sends no prompts. |
| R12 Social context | Compute weighted exposure on a baseline graph. Estimate direct and spillover differences by [joint exposure probabilities](https://arxiv.org/abs/1305.6156). For staggered rollout compare cohort changes with untreated units, including pretrends. | Isolates stay separate. Use the actual design, adequate clusters and prespecified threshold. A rollout comparison assumes parallel untreated trends. |
| R13 Consequences | Compare benefit, adherence, harm, autonomy, attrition and costs by original assignment, horizon, subgroup and setting. Bound differences and transfer with missing outcomes. | Include each participant at every follow-up. Supply the limits. A harmed subgroup can veto a gain in the mean. |
| R14 Identification | Fit weighted centered least squares with person-level errors, held-out scores, paired bootstrap and binary missingness bounds. For two-stage observational rules use sequential standardization over measured history. | Supply known assignment probabilities. If a target is specified use the target-to-actual probability ratio. Binary effects use an identity link. Observational effects require sufficient adjustment at both decisions. |

Supply labels local to the study. Use pseudonyms and remove identifying text. Desk checks and saved inquiries retain requests. For data that should stay out of an inquiry, use the local Python or CLI interface. Study checks on the desk require a compatible selected lens, explicit data and the usual experiment. Keep simulated observations clearly labeled. For fitted models examine convergence, `at_bound` indices, sample size and held-out losses. A missing estimate denotes insufficient information for the specified calculation. Statistical uncertainty and sensitivity to assumptions are separate.

## Choose a source method

The agent catalog lists the general studies in `behavior` and the specific calculations in `behavior_methods`. Send either ID as `study`. Use `source` alone to see the research record. In a saved inquiry, the behavior lens exposes all 153 methods. Switching exposes 48, renewal 17, learning 32 and causation 81. These sets overlap. A method follows its source's study links into each relevant lens.

For example, [Fogg](https://behaviordesign.stanford.edu/resources/fogg-behavior-model) motivates I01. Milfoil fits its own logistic equation to the supplied opportunities and returns equal-probability curves within the training ranges. [Right effort](https://www.dhammatalks.org/suttas/SN/SN45_8.html) motivates B06. With prevalence p, entry e and exit x, next prevalence is (1 − p)e + p(1 − x). Two practices can produce the same prevalence while changing entry and exit in different ways. B06 also measures depth during sustained episodes. The interpretation of the quality and the direction of improvement come from the person and the study design.

| Question | Source IDs | What runs |
| --- | --- | --- |
| What changed at the opportunity? | A05, A13, A15–16, B14, B16, B18, I01, W01, W14 | Prompt contours, assigned contrasts, coverage, missing-outcome bounds and follow-up. |
| Did experience, detection or recovery change? | A06, B03, B06, B15, B20, M13, P04, W05 | Entry, exit, intensity, probes, competing events, interval bounds and recurrent-event hazards. |
| What is the effect of practice, support or context? | A01–03, A07–10, A14, B02, B04–05, B07, B10–11, B13, B17, B19, B22–23, C05–06, C11, I02, I05–08, I10, I12, I14, I20, P03, P14, Q08, W02–04, W07, W11–12 | Predefined outcome equations, lags, interactions, group contrasts and calibration. P03 compares combined training with monitoring alone and estimates the factorial interaction when all four arms are present. |
| What is an acceptable action? | A11, B01, B21, W06, W08 | Consequence and consent constraints, burden, work schedules, correction and retention. |
| What does the instrument measure? | A12, B12, C01, P07, P09 | Ordinal item models, group equivalence, factor and joint measurement models, predictive checks. |
| How are actions and practices coded? | I03–04, P05, P08, P13, P15, P17 | Component matrices, identification, graph matching, synthesis, counting errors, coder agreement and transfer. |
| What explains learning and choice? | P01, Q01–07, Q17, W09–10 | Cached, hybrid and alternative agents, action traces, counterfactual learning, practice curves, confusion and parameter recovery. |
| What is a reward worth, and when? | Q09–12 | Matching, state dependence, temporal discounting and reward rate. |
| Is a response slow or inhibited? | A04, Q13–16 | Joint choice and latency, response-time quantiles, integration and ex-Gaussian races with and without trigger failure. |
| When does a cue retrieve an action? | B08, C02–04, D06, D08 | Acquisition, decay, reminder timing, automaticity and half-life regression. |
| How does the process evolve? | C07–09, D16, M11–12, P11 | Lag selection, feedback, bounded control, change over practice, state filtering and interval transitions. |
| Which strategy should follow nonresponse? | B09, M04–07 | Backward induction, logged policy evaluation, longitudinal standardization and [sequential doubly robust estimation](https://arxiv.org/abs/2006.01366) for supported dose changes. |
| What did assignment change? | C10, D01–02, I13, M03, M08–09, W13 | Weighted centered estimates, [binary excursion effects](https://pmc.ncbi.nlm.nih.gov/articles/PMC8494142/), spillovers, rollout comparisons and staggered baselines. |
| Does the effect persist or transfer? | D07, I09, I11, I15–19, P10, P16 | Assignment, uptake, withdrawal, heterogeneity, attrition, accumulation and adverse outcomes. |
| What do longitudinal records show? | D03–05, D09–15, P02, P06, P12 | Paired records, diaries, cumulative logits, multisite pooling, event reconstruction, recurrence and held-out predictions. |
| Is the claim identifiable and robust? | M01–02, M10, M14–19 | Graph adjustment, randomization inference, missingness, [omitted-variable sensitivity](https://carloscinelli.com/sensemakr/articles/sensemakr.html), time splits, rank calibration, detection and selection. |

Several sources share estimators. In the repeated-observation models, `@person` and similar terms are partially pooled deviations with a fixed Gaussian precision. Unseen groups receive zero deviation. A leading `~` denotes centering using training observations within person. The fallback for an unseen person is the overall training mean. Where reported, cluster sandwich errors cover the fixed coefficients conditional on the specified penalty. Check support, rank and held-out performance before interpreting coefficients.

Q04 and Q17 refit six candidate agents to simulated trajectories. Provide observed choices on the same schedule to compare their held-out signatures. Missing opportunities skip learning in these models. Q16 estimates a penalized likelihood mode with the [SSRTcalc](https://github.com/agleontyev/SSRTcalc/tree/8749d9b6c392462f318334b42a366a205df91924) race equations. Its estimates differ from posterior means obtained by sampling. A successful example checks computation. The proposed field tests still require data and appropriate assignment.

## Reproduce the field checks

From the repository root run `uv run --with . benchmark/behavior.py`. The script downloads five public datasets into temporary storage, verifies hashes before parsing, runs Milfoil and checks against previously computed aggregates. These are selected tests of numerical reproduction. They give no general guarantee of predictive accuracy.

| Archive | Reanalysis |
| --- | --- |
| [Klasnja et al., HeartSteps V1](https://github.com/klasnja/HeartStepsV1/tree/3016391de426116bdef41880d72bc8cd4b9b2477) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | R14 reconstructs the study day, filters available decisions and models log steps plus a 0.5 offset at 6,061 decision points. D01 checks sensitivity to sensor and missing-step assumptions. |
| [Bell et al., Drink Less](https://osf.io/w3szp/) | R09 uses the first 20 days for 349 users to forecast the next ten evenings. Predicted activity was 9.95%, observed activity 5.82%. D02 checks two log risk ratios and participant-level standard errors against the R estimator. |
| [Blanke et al., Thinking mindfully](https://osf.io/nvt6a/) | On 845 later pairs, R04's linear prediction error fell from 1.671 to 1.636 after adding distress, attention and a reversed judgment item. P06's ordinal model added centered attention, nonjudgment and the time gap to prior rumination. Mean squared error rose slightly from 1.694 to 1.697. Neither comparison establishes a causal sequence. |
| [Grüning et al., one sec](https://osf.io/p4wy6/) | R01 distinguishes attempts and completed openings among 280 included users. From week one to week six, attempts fell 36.90% and openings fell 24.72%. Both weeks include the intervention. D03 separately pairs 268 users observed in both weeks. |
| [Multisite mindfulness study](https://github.com/alessandro992/A-large-multi-site-test-of-self-administered-mindfulness/tree/5f8df77) | P12 reproduces the published R script's inclusion counts and five group means. Of 6,691 rows, 2,239 from 37 sites remain. The script's one-row table calculation and an alternative repeated-answer flag give different results. Milfoil reports that flag separately. |

## Five layers

Milfoil preserves the observations of contemplative practitioners alongside behavioral studies. Each source answers a particular question. Record what a practitioner observed, what a study measured and what a proposed equation assumes. The equations below are modern representations.

| Layer | What to observe | What to vary |
| --- | --- | --- |
| Conditions | Capability, material and social access, motivation, ease, prompt delivery and detection | Compare removing a barrier with adding a cue. [COM-B](https://doi.org/10.1186/1748-5908-6-42), [Fogg](https://behaviordesign.stanford.edu/resources/fogg-behavior-model), [evidence on access](https://doi.org/10.1038/s44159-024-00305-0) |
| Experience | Contact, pleasant, unpleasant or neutral feeling, craving and clinging. Distinguish pain from the further distress of resistance. | Observe when the state arises, how long it lasts and which forms of attention sustain it. [SN 12.2](https://www.dhammatalks.org/suttas/SN/SN12_2.html), [SN 36.6](https://www.dhammatalks.org/suttas/SN/SN36_6.html), [SN 46.51](https://www.dhammatalks.org/suttas/SN/SN46_51.html) |
| Action | Intention, delay, acting or declining, competing rewards | Compare a pause to examine the mind with an equally long wait. [AN 6.63](https://www.dhammatalks.org/suttas/AN/AN6_63.html), [Śāntideva 5.47–48](https://www.upaya.org/wp-content/uploads/2021/03/Santideva_bodhicaryavatara_skilton-and-crosby-trans.pdf#page=87) |
| Adaptation | Repetition in context, reward, change in expectation and spontaneous recall | Rehearse a chosen alternative while holding rewards fixed. [MN 19](https://www.dhammatalks.org/suttas/MN/MN19.html), [MN 20](https://www.dhammatalks.org/suttas/MN/MN20.html), [implementation intentions](https://doi.org/10.1080/10463283.2024.2334563), [habit experiments](https://doi.org/10.1525/collabra.92949) |
| Transformation | Entry, exit, recovery after a lapse, costs to self and others before, during and after action | Test persistence after support ends and transfer to a different setting. [MN 61](https://www.dhammatalks.org/suttas/MN/MN61.html), [gym attendance](https://doi.org/10.1038/s41586-021-04128-4) |

## One window

Let O be the probability of an eligible window, S the probability of the state given eligibility, and A and B the chances of acting when the state is present and absent respectively, both conditional on eligibility. For an action requiring that opportunity, the law of total probability gives

```text
action        = O × [S × A + (1 − S) × B]
with_state    = O × S × A
without_state = O × (1 − S) × B
state_only    = O × S × (1 − A)
```

To split a change, add `opportunity_change`, `state_change`, `present_change` or `absent_change`. `from_opportunity`, `from_state` and `from_response` then give the part of the change in action due to each, averaged over the orders in which they can move. The parts add up to `change`.

Use the same population and clock throughout. Measure the rates where you will use them. Across 19 held-back papers, borrowing response rates missed the action share by 21.3 percentage points on average. Counting stated intentions missed by 15.0. See the [transfer tests](#forecasts-from-observations) for when to use peer observations.

Do not equate an inaccessible window with a choice to abstain. A prompt is usually optional. An unobserved state is missing, even if an action was recorded. When a branch has zero weight, its supplied response rate has no effect and cannot be estimated from those windows.

In **Urge and response**, with every window eligible, both competing changes reduce action from 50% to 37.5%. The rate of urges without action is 6.25% under fewer urges and 25% under changed response. That is a distinguishing measurement. The simulation does not establish which intervention produces either change.

### What was noticed?

[MN 10](https://www.dhammatalks.org/suttas/MN/MN10.html) describes recognizing a state as present or absent and observing its arising and passing. [Evagrius, Praktikos §50](https://evagriusponticus.net/cpg2430/cpg2430.eng.1990.dysinger.html) asks practitioners to attend to the timing and succession of thoughts. A state can arise unnoticed, and someone can notice it without reporting it. Compare [spontaneous reports and independent probes](https://www.nature.com/articles/s41598-026-66405-4).

In **Noticing an urge** (`noticing.yaml`), suppose every window is eligible and there are no false positives. Reporting half of the urges when they occur 75% of the time gives the same 37.5% report rate as reporting three quarters when they occur 50% of the time. At the example's fixed response rates, action differs, 62.5% versus 50%. Neither marginal rate alone measures awareness.

Lens 57 uses the [forward measurement equation](https://pmc.ncbi.nlm.nih.gov/articles/PMC7619182/). Supply sensitivity D and false-positive probability F conditional on eligibility and state presence or absence respectively. Defaults D=1 and F=0 treat the recorded state as its own report. To distinguish an underlying state from a report, use independent estimates or compare explicit assumptions. The two rates combine noticing and reporting. Treat a skipped probe as missing.

```text
reported = O × [S × D + (1 − S) × F]
missed   = O × S × (1 − D)
```

For report rate r and action rate a in either state, their [joint probability lies between max(0, r + a − 1) and min(r, a)](https://causality.cs.ucla.edu/blog/index.php/2019/11/). Weight the two intervals by O × S and O × (1 − S). The resulting `reported_action_min` and `reported_action_max` bound baseline overlap per window without assuming independence. They describe what is possible given the inputs. Sampling uncertainty is separate. Pair reports with actions to narrow the range. Vary reporting rates across scenarios separately from the decomposition of action change.

**Calibration.** [Hofmann et al. (2012)](https://doi.org/10.1037/a0026545) studied 7,827 desire reports. Here each report is eligible and the state is attempted resistance, distinct from desire itself. Their fitted enactment probabilities were 17.4% with resistance and 69.6% without it. Mixing these at the reported resistance frequency of 42% gives 47.676%, close to their descriptive 48%. The rates come from the same study. Resistance was self-selected.

## Over successive opportunities

[SN 45.8](https://www.dhammatalks.org/suttas/SN/SN45_8.html) describes four right efforts for skillful and unskillful qualities of mind. The following mapping extends these directions to a named behavior. Track unwanted and wanted patterns separately. Ending one does not establish the other.

| Pattern | Absent | Present |
| --- | --- | --- |
| Unwanted | Prevent onset by lowering entry | Abandon by raising exit |
| Wanted | Cultivate by raising entry | Sustain by lowering exit |

In **Starting and continuing**, `switching` (29) uses `next = (1 − initial) × enter + initial × (1 − leave)`. From 50%, increasing entry from 0.3 to 0.5 or decreasing exit from 0.3 to 0.1 both yield 60% after one day. After eight days, these scenarios give 62.5% and 74.6% respectively. Link yesterday’s action to today’s to distinguish them immediately. If earlier history changes either rate at fixed current state, revisit the fixed Markov assumption.

The `action` output can initialize `switching` through a step with `links: {initial: action}` when the action defines being active on the same clock. Supply new transition rates for a change of regime such as withdrawal of support.

`entries` and `exits` count expected transitions per person over the whole period. Count a return each time it occurs. Starting at 50%, the two paths to 60% above give 25 starts and 15 lapses versus 15 starts and 5 lapses per 100 people. At every horizon, entries minus exits equal the change in active share.

**Check fixed rates against later behavior.** In [Drink Less dataset A](https://osf.io/w3szp/), pair consecutive days by user. Active means opening the app between 8 and 9 pm. Days 1–20 give 489 starts in 5,913 previously inactive evenings and 533 stops in 718 previously active evenings. Starting from 23 of 349 active on day 20, the ten forecasts average 9.95%. The observed rate was 203 of 3,490 evenings (5.82%). This exploratory comparison in `switching --check` pools notification conditions. It tests stability of rates. [Bell et al.](https://mhealth.jmir.org/2023/1/e38342/) estimate the effect of a notification separately.

## Choosing the next test

Run each example with `milfoil run examples/experiments/FILE.yaml` or select its title in the workbench. The scenarios are synthetic.

| Study | Lens and test |
| --- | --- |
| **Repetition without reward** (`repetition.yaml`) | Learning (49). Start both traces at 0.5. On each observed trial the action repeats and reward is absent. With `other=0`, use the action indicator for the repetition trace and the reward indicator for expectation. Only the latter falls. Missing reward data cannot count as absence. |
| **Return after a lapse** (`return.yaml`) | Renewal (30). Given no return so far, compare the next 86,400 seconds across elapsed times. With a seven-day scale, shape below one means a falling chance of return, one gives constant chance and above one gives a rising chance. Compare independent spells under stable conditions. Retain unfinished spells as censored when fitting. |
| **Who gets a reminder** (`reminder.yaml`) | Causation (58). When regular and occasional practitioners are equally common, reaching mostly occasional practitioners makes practice look 20 percentage points lower among recipients. The benefit in each group is 10 points. Standardize to the same mix only when both groups have overlap and baseline group suffices for adjustment. Never select on a response to treatment. |

## Forecasts from observations

Run `milfoil behavior next_move` for inputs, `milfoil behavior next_move --example` for a synthetic calculation or `milfoil behavior next_move data.json` for observations. Each name below also works in the agent's `study` field. The inquiry lists these under `behavior_forecasts`. Source IDs identify the ideas behind each calculation. The specific forecasting rules and coefficients are Milfoil's.

These are repeat comparisons on the [existing split](phenomena.md#what-each-lens-has-passed). Earlier scores were known. Development sources guided model selection. Every comparison retains the earlier forecast and all original rivals. Ranges for scalar calls measure the original equations on the expanded samples.

| Lens and calculation | Inputs and rule | Held-back result |
|---|---|---|
| Learning · `next_move` (P01, M15) | Enter early histories with the focal learner first. For the next move supply the current prediction error and the last error and move. Reset both lags at a break. | **Great** on seven papers. Average error fell from 44.8% to 42.4% of the gap. The 90th percentile fell from 66.0% to 64.4%. This measures the next adjustment only. |
| Behavior · `transfer_response` (I02, M15) | Supply prior response rates and current opportunity and state. Fit changes in log odds using same-year peers observed in both periods. | **Level** on 25 jurisdictions. Average error in solo driving was 0.83 percentage points. With current transit use also known, a regression missed by 0.78 points and a simple peer adjustment by 0.70. |
| Behavior · `follow_through` (I09) | Supply one pair of response rates per comparable paper. Move the intended share only to the nearest forecast when at least two papers all support a change in the same direction. | **Level** on 25 papers. The nearest forecast missed by 13.2 points on average. Using median rates when all comparable papers overestimated or all underestimated action missed by 14.2. Both had a 90th percentile of 29.2 points. |
| Renewal · `age_forecast` (M13) | Supply interval ends from age zero, risk sets and event counts. `event` pools the observed rate with a Weibull curve and neighboring exposure. `adjusted` scales the fitted hazard using nearby observed and expected failures. | **Level** on 38 studies. Mean error went from 4.44 to 4.41 points (p = 0.867). The 90th percentile fell from 11.4 to 10.6. Only first events were tested. |
| Causation · `selection_sensitivity` (M14) | Supply taker and non-taker counts and means within baseline strata and an external effect in the same units. Repeat the estimated selection correction, then average with the reference. `bounded` limits the second correction to movement toward zero before averaging. | **Level** on nine trials. Adding [a randomized canvassing trial](https://doi.org/10.7910/DVN/EWISS3) to the development data raised both scenarios’ mean error from 30.7% to 32.2% of the non-taker outcome. The two-group estimate missed by 23.9%. Neither scenario establishes causality. |

The commuting comparison scales the 2019 response at today's vehicle availability by the change in the [non-transit share](https://api.census.gov/data/2024/acs/acs1/groups/B08141.html) among commuters. Add the mean residual among development peers or estimate it from each state's baseline driving and transit rates. Both require contemporary transit data. For follow-through we added [14 prospective samples](https://doi.org/10.1136/bjsports-2022-106640), [another exercise study](https://doi.org/10.3390/bs16060989) and [a turnover study](https://doi.org/10.1371/journal.pone.0270958). Their published counts were visible during transcription. All 70 samples stay grouped by their 56 papers.

The [27 additional reliability series](https://github.com/Auburngrads/SMRD.data/tree/e1bd42d8ac9ef6b329e1941b87ae91430d73e431) often list failures in time order. Hash unit indices within each series before alternating, then choose age boundaries from the first half alone. The adjusted forecast retains observed rates at both ends. In interior spans, weight the adjusted curve by 100 / (100 + events²) and give the rest to the observed rate. For the trial comparisons the bounded scenario uses the mean effect of other development trials of the same offer, or zero when none match.

For Learning let g be outcome minus prediction and r the root mean square of early gaps. The signed move has four terms, with inputs g, g × (|g| / (r + |g|) − ½), the last gap and the last move. Fit by least squares on early trials, normalizing each person's cross products by squared gap sum. Add the group average to the personal cross products, add 0.01 to the four diagonal entries and bound the first coefficient to [0, 1]. Later observations enter only as the known history before a move or to score it. The [collector](../scripts/collect_lens_evidence.py) stores sums for all 33 experiments, with the original split and trials intact.

## Equation catalog

Use `milfoil equations behavior/ID` for the precise inputs, conditions and sources. Exact arithmetic checks apply to the supplied box. Check the scientific domain separately.

| ID | Relation and scope |
| --- | --- |
| `response`, `report`, `transition` | Action, positive report and one subsequent transition as above |
| `action-log-odds` | Proposed model for eligible windows. Fit an intercept, motivation, ease, prompt assignment and motivation × ease. Compare with zero interaction. Fogg's B = MAP provides the design questions, with no universal numeric coefficients. |
| `discount` | Present value = reward / (1 + rate × delay). Use seconds and a rate per second. Compare competing curves on unseen delays. |
| `matching` | Log response ratio = sensitivity × log reinforcement ratio + log bias. Use positive rates and a common log base. |
| `expectation`, `habit` | Update a prior by a fraction of the difference from a binary observation. For `learning` (49) the observation is reward. For a repetition trace it is action in the visited context. These predict identical traces when rates, starting values and observations coincide. |

## Designing a test

For unwanted app openings, compare immediate choice, a neutral five-second wait and the same wait with an instruction to notice the urge. Keep the option to dismiss identical. Record urge before first assignment, randomize by person, and compare completed openings per scheduled focus hour, including hours with no attempt. Distinguish missing logs. Compare the original groups after removing the screens. Check for burden, missed intended tasks and substitution. This is a proposed test motivated by [a study separating delay, dismissal and deliberation](https://doi.org/10.1073/pnas.2213114120).

Keep the participant's outcome separate from changes in the pathway. [Garrison et al.](https://doi.org/10.1093/ntr/nty126) found a weaker association between craving and smoking in the mindfulness arm, with no significant difference in six-month abstinence. Conditioning on an urge measured after assignment can introduce selection bias. For time-varying prompt effects, the [HeartSteps data](https://github.com/klasnja/HeartStepsV1) provide randomized decision points and step counts. They do not measure urge awareness.
