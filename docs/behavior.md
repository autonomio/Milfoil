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

Use the same population and clock throughout, and measure the rates where you will use them. With each U.S. state's own rates from 2019, the split forecast how many workers would drive alone in 2021 to 2024, when many had begun to work from home. On 25 states held back it was 1.07 points off. Lowering the share by as many points as commuting fell was 2.38 off. Most of that gain comes from knowing how many still commute. Keeping the share of commuters who drive alone as it was is 1.16 off. Rates borrowed from other studies did badly. On 26 samples of people held back, who were asked beforehand whether they would act, the split was 18.4 points off. Simply counting those who said yes was 11.5 off.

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
