# Testing a transfer

Run `milfoil phenomena NAME` to see the domain, input and output quantities, relation, example, sources and proposed transfers. A model covers one specified regime. For a new problem use `--input FILE` with finite JSON numbers in the listed units. Inputs replace the complete example. Those under `neutral` may be left out. They then take the values shown there, which switch off a later extension and leave the earlier equation.

1. **Analogy.** State which quantities correspond, which assumptions transfer and what would break the mapping.
2. **Model verification.** Run `--check`. Each fixed case reports a method, actual value, expected value and absolute tolerance. These checks are independent of any custom inputs. A successful numerical comparison has the scope of its test cases.
3. **Empirical validation.** `standing` says how the lens did against simpler guesses on measurements it had not seen, and `--check` repeats that comparison in full under `evidence`. For single cases `observations.kind` distinguishes a `comparison` against measurements from `calibration` using published parameter estimates. A failed prediction remains visible even if the mathematics checks out.

The reports are ordinary JSON. Existing Milfoil claim plans and their solver receipts remain separate.

Explore 64 families by stable number or model name. Each has one executable example, twelve descriptors and a test for distinguishing it from nearby explanations. Use the `solvers` extra for the reference checks. For your own prediction supply all inputs in the units shown by that model.

```sh
milfoil phenomena
milfoil phenomena --canon
milfoil phenomena 03 --check
milfoil phenomena heat --check
milfoil phenomena growth --discriminate 2
milfoil phenomena heat --discriminate 10
echo '{"initial_K":320,"bath_K":300,"G":2,"C":20,"power_W":0,"time_s":10}' > body.json
milfoil phenomena heat --input body.json
milfoil phenomena --check
milfoil phenomena --standing
```

A report separates the prediction for your inputs, fixed reference cases and any empirical comparisons. Failed reference checks return exit code 1. Each transfer records the proposed mapping and where it stops applying.

## Canon and model scope

`milfoil phenomena --canon` returns the 64 families by model name and a guide to their twelve descriptors. `milfoil phenomena 03` and `milfoil phenomena diffusion` select the same model. Each report includes the wider family question and a suggested distinguishing test under `family.descriptors["Intervention and evidence"]`. That suggestion can require new data or an additional model. `own_test` shows that the equation can return both outcomes of it.

| Numbers | Group | Models in number order |
|---|---|---|
| 01–06 | Balance, transport and transformation | balance, heat, diffusion, advection, conversion, radiation |
| 07–14 | Motion and structure | inertia, field, elasticity, dissipation, contact, fatigue, phase, aggregation |
| 15–25 | Time and nonlinear dynamics | feedback, delay, memory, hysteresis, oscillation, wave, bifurcation, synchronization, pattern, chaos, criticality |
| 26–27 | Quantum behavior | quantum, entanglement |
| 28–32 | Randomness and events | fluctuations, switching, renewal, branching, extremes |
| 33–39 | Networks and collective behavior | attachment, percolation, cascade, consensus, sorting, congestion, routing |
| 40–43 | Population and evolution | growth, inheritance, selection, interaction |
| 44–50 | Information and learning | sampling, channel, compression, computation, inference, learning, decision |
| 51–56 | Strategic and institutional interaction | strategy, signaling, market, matching, voting, allocation |
| 57 | Human behavior change | [behavior](behavior.md) |
| 58 | Information and learning | causation |
| 59 | Motion and structure | scaling |
| 60, 63 | Balance, transport and transformation | work, complementarity |
| 61 | Randomness and events | pooling |
| 62 | Strategic and institutional interaction | delegation |
| 64 | Population and evolution | landscape |

An ID names a family of questions. Read the specific model before drawing conclusions. For example, 37 moves agents on a small board by one rule. It cannot predict the final segregation of a city. Family 24 compares finite trajectories. Separation alone cannot establish chaos. Family 13 accounts for energy during phase change, while 18 uses a two-state relay with no latent heat.

## Combining models

First identify the observable and the system boundary. Match state, units, clock, scale and conservation rules. Supply any required transformation explicitly. Keep competing mechanisms separate when the same observation could come from both.

For example, use 04 to move a pulse and 03 to spread it. In this example the initial mass is 1 kg, the center travels at 2 m/s, and the density is evaluated at 6 m after 3 s. Constant drift translates the Gaussian without changing its variance. Diffusion increases variance from 4 to 7 m² without moving its center.

```python
from milfoil import predict

motion = predict("04", dict(center=0, velocity=2, time=3, sigma=2, peak=1, x=6))
pulse = predict("03", dict(mass=1, sigma=2, D=0.5, time=3, x=6-motion["position"]))
print(motion["position"], pulse["variance"], pulse["density"])
```

The first calculation uses only the center, so the normalized peak is arbitrary. Convert the second output into temperature only after specifying heat capacity per unit length and an energy input. The [comparison tests](../tests/test_phenomena_canon.py) integrate the spatial moments and test contrasts in growth, selection, learning, coding and other families.

## What each lens has passed

Each lens has to show three things.

1. **Its own test.** The equation can return both outcomes of the distinguishing test in the canon.
2. **Its invariants.** Both sides of every stated invariant agree at 48 random settings.
3. **Evidence.** It forecasts measurements from at least ten independent sources, such as studies, countries, species or rivers, and so does every simpler guess. Two guesses face it wherever they apply, that things stay as they were and that they go as usual elsewhere. A fixed hash of its name decides whether a source is held back, which is about half of them. Everything is chosen on the others, the strongest guess included. The sources held back then settle it.

A great lens gives a tighter range than anything simpler, on cases it has not seen. The range is how far off nine in ten of its forecasts are at most, with each source counting the same.

| Grade | Meaning |
|---|---|
| great | A tighter range than every simpler guess. Luck alone would open the gap less than one time in twenty |
| level | No better than the best of the guesses, or not in every comparison |
| behind | A guess does clearly better in at least one comparison |
| untested | No measurements yet, or too few sources to rule out luck |

`milfoil phenomena --standing` prints the grade of all 64 and each comparison in a sentence. In December 2026, 60 were great and 4 level. [Forecasts from observations](behavior.md#forecasts-from-observations) reports the repeated comparisons for learning, behavior, renewal and causation. `--check` adds the source, the scope and how far off the lens and every guess were. To question a lens, add a stronger guess to its `evidence` and judge it again.

A grade is a label and blocks nothing. It speaks only for the comparison it names. A law of nature that is level is not in doubt. Its simplest form did no better than a simple guess on those data, which matters to anyone using that form. For a theorem the data can only show how well a real case meets its assumptions.

### The range around a forecast

For 28 lenses a comparison measures an output directly. The report gives the matching range under `prediction.give_or_take`. The research agent gets it beside each result. A figure draws it as a band when the same equation applies throughout the sweep.

Where two equations were compared, `standing.ranges[].when` lists the settings for each. Existing calls keep their earlier equations. For example, growth with `shape: 1` is logistic. With `shape: 0.05` it follows the Richards curve tested on technology adoption. Their ranges are 20.8 and 13.9 percentage points respectively. Other shapes have no measured range. Both comparisons assume no external arrivals.

The test can also measure an application of an equation. In markets the test uses earlier prices to forecast later rounds. The direct price output is the clearing price, so its range comes from the immediate clearing comparison. Likewise, a single conversion keeps its own range when the tested mixture uses two rates.

On cases the lens had not seen, a range this wide held nine in ten measurements. It takes your inputs as exact, and your case as one like those it was judged on, which it names. With only a dozen sources, expect it to hold a little less often for the next one, about 85% of the time. Of two ranges for one output the wider counts. A linked lens has none, because it also carries the error of the lens before it.

### What was not blind

The sources held back had judged each lens once before, against a single guess. The other guesses were then chosen without them and judged once. One detail was settled after that. Ranges are compared at the three digits shown, which moved 37 from great to level, as both read 10.1.

For 19, 25–27, 39, 47, 49, 50, 53, 54, 57 and the power plants of 60, some of the sources held back had been visible while their data were being read. Two reading errors in the school data of 54 were corrected after its first verdict had been seen.

The repairs used the development sources to choose equations and parameters, then scored the fixed choices on the existing split. The earlier grades were already known. This is a repeat comparison on the same data. The behavior split now keeps each paper together, including four papers that previously crossed the split. Field settings on one magnet count together. The original auction test excluded one market with only one recorded price. Counting seller records recovered its earlier rounds.

Phase, feedback, memory, hysteresis and growth moved to great. A second pass used the same split for bifurcation, chaos, delay and radiation. The previous forecasts remain among the rivals. Criticality still lacks the spin symmetry for each magnet, and action rates from other studies poorly predict who follows through on an intention.

- **Bifurcation.** Measure the liquid–vapor density difference at 5% below the critical temperature. Divide by the critical density to get `gap`. With `below` between 0.01 and 0.10, use `mu = fluid_control(below, gap)` from `formalgen.phenomena.bifurcation` and zero bias. Multiply the stable amplitude and the ends of its range by the original density difference. On 38 held-back fluids, the 90th percentile of the error fell from 1.82% to 1.37%. The median ratio from the five closest development fluids gave 1.52%. On 50 additional CoolProp fluids the advantage over that comparison was inconclusive. Both checks use fitted equations of state.
- **Chaos.** Fit a one-step logistic map on the first half of each count series. Keep its forecast between the latest count and the median so far. The ten held-back sources favor this rule over the map alone. The 90th percentile error still reaches 156% of the mean count. The grade applies only to this one-step forecast and says nothing about whether the observed system is chaotic.
- **Delay.** The advance forecast combining local travel time with travel time on other rivers was inconclusive. The gain below needs observations after the event.

### Applications with more information

The same split and grading rule apply. The previous results on these sources were known. The original forecasts remain in each comparison. The new grades apply when the extra information is available.

- **Radiation.** Use two readings ten meters apart to forecast daylight ten meters deeper. Reduce local absorption by 25% for the first forecast at 25 m and halve the correction at each step. Give typical transmission at the same depth on other development cruises a quarter of the weight in log space. Across 1,774 forecasts in 351 ocean casts, the 90th percentile error was 5.53% of the first reading against 6.40% with the depth correction alone. The 25 m forecasts alone remain inconclusive.
- **Elasticity.** Divide the previous peak stress by the strain recovered on unloading. Use that stiffness to predict the next recovery on the same specimen. Across 2,230 unloadings on 162 coupons, the 90th percentile error was 1.03% of peak strain against 1.67% for repeating the previous recovery. Both methods start with the same estimate, and the first unloadings alone remain inconclusive.
- **Oscillation.** Match 106 hydrogen and deuterium stretches in 42 molecules by symmetry and mode number. In the inverse reduced mass, weight the central atom by how far it moves with the light stretch. For larger molecules allow 5% softening of the light frequency. If the harmonic ratio is `r`, use `r(1 − 0.05r)/0.95`. Across 20 held-back molecules the 90th percentile error was 2.39% against 3.45% with softening alone. First modes alone remain inconclusive. The one-bond equation alone has a 3.36% range over all modes.
- **Channel.** For panels of 3, 5, 7 or 9, measure the share of wrong answers `p` and the share of distinct pairs both wrong `s`, weighting questions equally. Set `correlation` to `(s − p²)/(p(1 − p))` clipped to [0, 1], or zero if all answers agree on correctness. With a beta distribution of error rates across questions the average miss on nine held-back collections was 1.21 percentage points against 3.53 for a mixture of shared and independent flips. The result describes the same questions. For trios alone the range was no tighter. On separate questions carrying over the earlier majority error did as well.
- **Aggregation.** Given the latest mean household size and one earlier survey, multiply the share at size `m` by `r^m` and normalize. The factors specific to each size cancel between equilibria. Solve for `r` so the adjusted mean matches, counting six or more as 6.5. Each earlier survey supplies a separate estimate of the latest distribution. Each country carries equal weight. On 18 held-back countries the average miss was 3.17% against 5.39% for a linear adjustment. Using only the most recent prior survey, carrying its shares forward did just as well.
- **Percolation.** Use mean degree discounted for clustering and positive degree assortativity, and start with a connected tenth. This lowered the 90th percentile error from 39.2 to 24.4 percentage points across 61 network collections. The direct random-graph output keeps the 39.2-point range. Repeated contacts can inflate the degree.
- **Sorting.** A group with initial share `p` and threshold distribution `Pr(T ≤ p) = p⁵` has a share `p(1 − p⁵)` of the total below threshold. Fit a nonpositive slope on alternating tracts. Add half the mean residual from up to four nearby entries in file order. The other tracts test the estimate. The average regional error fell from 6.41 to 6.09 points compared with using the same local adjustment alone. The 90th percentiles were close, 9.22 and 9.20. File order does not guarantee adjacency. This cannot identify individual choices.
- **Interaction.** All 1,405 eligible feeding experiments are included. One had no feeding in the fitting half. The handling curve takes three quarters of the weight and local interpolation one quarter. On 168 held-back papers the average error fell from 22.3% to 21.4% of mean intake. On just the longest series per paper the improvement in the 90th percentile did not hold.
- **Pooling.** Given each region’s spread of yearly log yield changes and the order of those years, estimate the spread of their average over the same period. Convert each midrank `r` among `m` years to the normal quantile at `(r − 0.5)/m`. Multiply the correlation of each pair of [normal scores](https://biblio.ugent.be/publication/8600229) by the two regional spreads. Use the root mean square spread and divide the average pair covariance by its square, flooring negative estimates at zero. The test covers 6,585 groups of consecutive region codes across eight cereals. Each country counts equally. On ten held-back countries the average miss was 4.87% against 5.14% with sine-adjusted ranks. Nine in ten misses were within 10.1% against 11.4%. Code order need not mean geographic proximity. The result is sensitive to the groups included. Barley alone, whole countries alone and a separate check on potatoes, sugar beet and rape were inconclusive. With correlations from earlier years the direct estimate keeps its wider 44.6% range.
- **Congestion.** For [US airports](https://doi.org/10.7910/DVN/HG7NV7), use observed hourly departures, gate delay, aircraft waiting, recent gate departures, take-offs, their mean taxi time and the count waiting over 15 minutes. At each gate departure count only earlier events for the queue and completed trips. Divide workload counts by a service rate averaging the prior peak load, hourly departures and recent take-offs. Fit the counts and workloads by ridge regression on earlier weeks at the same airport, weighting by inverse taxi time. The test covers 16,782 load groups in March and April together and by week, 2006–08. Across 30 held-back airports the average miss was 5.51% against 5.53% using only departures to update the service rate. The 90th percentiles were 12.1% and 12.2%. The gain is small and inconclusive for 2006 or 2008 alone. These are estimates at observed loads. Earlier flights from the same period can contribute after take-off. The result does not cover future schedules, individual flights or packet delays.
- **Landscape.** Estimate the number of peaks from the summary of a complete binary table. With three to seven switches, use midranks and code each switch as ±1. The [single and pair coefficients](https://www.cs.cmu.edu/~odonnell/papers/Analysis-of-Boolean-Functions-by-Ryan-ODonnell.pdf#page=25) are averages of rank multiplied by the corresponding sign or sign product. Pass the single coefficients, pair coefficients in lower triangle order and residual root mean square to `formalgen.phenomena.landscape.peaks_from_effects`. With three switches only one sign is unknown. Average the counts for the two possible signs. With more switches use [independent Gumbel noise](https://arxiv.org/abs/2110.01515) with the observed residual spread. Count strict peaks, with a minimum of one as in the original comparison.
  The 76 original tables and all restrictions leaving at least three switches free give 6,062 counts. Each of the 24 papers carries the same weight. Across 12 held-back papers the average error fell from 0.178 to 0.144 doublings versus independent noise at every size. The 90th percentiles were 0.641 and 0.415. All of the gain comes from the 4,178 three-switch tables. Full tables alone and tables without ties alone were inconclusive. The comparison estimates a count on the same designs. It supplies no range for new designs or the one-slope model.

### Advection between observations

When did a drifting buoy first cross the line halfway between two positions, perpendicular to their separation? Use `formalgen.phenomena.advection.drifter_crossing(latitude, before, shift, after)`. Latitude is in degrees at the start of a 12-hour gap. Give east and north displacements in meters as pairs, 12 hourly steps on either side in time order and the net shift across the gap. A return to the same point gives no halfway line.

The hourly current combines persistent drift, a [rotation that depends on latitude](https://discovery.ucl.ac.uk/id/eprint/1421677/1/olhede_lagrangian.pdf) and a 12.42-hour tide. Fit the missing velocities to the surrounding steps and their known sum. Advance the center with each hourly velocity, interpolating within the first step to reach halfway. The two decay times (72 and 24 hours) and relative weights were chosen on development regions.

The [NOAA tracks](https://data.pmel.noaa.gov/generic/erddap/files/gdp_hourly_velocities/gps/) are already [interpolated hourly](https://doi.org/10.1002/2016JC011716). We hide four half days separately in each of 835 tracks. Each 10° region counts once. On 137 held-back regions the average time error was 10.1% against 12.2% without the tide. Nine in ten misses stayed within 19.5% against 24.5%. This needs measurements after the crossing.

The arrival comparison also keeps all 85 dye releases on 35 rivers. Scale the rise time at station two by the ratio of passage widths (weight ¾) and by the square root of the ratio of leading-edge times (¼). This uses the trailing edge at the destination. On 14 held-back rivers the mean miss fell from 25.3% using upstream speed alone to 3.29%. Simply keeping the previous station’s rise fraction did better at 2.27%. **River peak timing alone remains level.** Only river pulse width has a measured range.

### Delay from rolling daily averages

When did a crest pass the second gauge? Given 15 days of [USGS flow](https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous?f=html), use `formalgen.phenomena.delay.crest_lag(daily_means, upstream_hour, radius)`. The 337 downstream means advance one hour at a time. The first covers hours 0 through 23. Give the upstream crest's hour from the same start and a search radius in hours. The result is the signed lag to the first highest five-hour mean strictly inside that window.

Subtracting adjacent daily totals gives the change in flow since the same hour yesterday. Accumulate those changes separately for each clock hour. A repeating daily pattern can vanish in every total. To estimate it, take the median step for each hour, subtract the mean of the 24 steps so they sum to zero, then remove the accumulated pattern. A true daily flow cycle can still move the crest.

Of the original 987 later crests on 101 rivers, 868 have complete matching windows. Four pairs no longer reproduced the full original list of lags and five other windows had gaps. All 119 unmatched cases keep the earlier forecast. On 59 held-back rivers the mean miss fell from 2.48 hours without closing the cycle to 1.42 hours. Nine in ten misses were within 3 hours against 6. The result holds on matched windows alone. This is reconstruction after the event. The comparison supplies no range for the sinusoidal equation or an advance flood forecast.

The [follow-up on the 2024–25 water year](https://github.com/autonomio/Milfoil/pull/124) uses the same gauge pairs, split and method on later crests. It reports the comparison both against the original rival and against the strongest one on the new development rivers.

### Work from a seasonal heat-pump rating

One warm-water efficiency reading is missing from a test report. The seasonal coefficient of performance (COP) already incorporates it, so this is a reconstruction. The gain requires both seasonal ratings, all four cool readings and the three remaining warm readings. A cooler test alone still gives an inconclusive estimate with an 11.4% range.

Use `work.missing_cop(cool, warm)` with two `work.PumpTest` records. List COP, output in kW and cycling coefficients in order of outside temperature (−7, 2, 7, 12 °C). Set just the missing warm COP to `None`. Supply the seasonal COP, design output in kW, and triples of temperature, output and COP at bivalence and the operating limit. A duplicate cold-weather test at the missing temperature is ignored.

Start with the estimate from the cool reading. Sum electricity over the [average heating season](https://www.diva-portal.org/smash/get/diva2%3A1312951/FULLTEXT01.pdf#page=30), allowing for [cycling and backup heat](https://www.chiltrix.com/miscellaneous/App-B-Teknical-SCOP-NEF-EN14825.pdf#page=7). Treat the discrepancy from the cool seasonal rating as a shared loss. Estimate how much the missing reading would need to move to account for the difference between the two discrepancies. Limit this step to 40% and include it in a log fit on other development makers.

Across [6,935 models](https://github.com/RE-Lab-Projects/hplib), compare each maker’s median at each temperature. On 67 held-back makers, mean error was 1.61% against 1.83% for fitting work directly (paired p = 0.038). The 90th percentile was 4.13% against 4.79% for that fit and 4.62% for the tightest rival. Only the −7 °C result was conclusive alone. Brands can share machines. The difference was inconclusive on the 19 makers with no cool curve in common with development makers. Dropping one held-back maker at a time kept the grade in 46 of 67 runs.

### Market prices in repeated auctions

**Recovering prices after trading closes.** The laboratory gain needs the completed order log. Use `formalgen.phenomena.market.replay_orders(orders, rule)` for the buyer payments in order. Each entry gives the second, a signed trader number (positive buyer, negative seller) and a limit price. Use `None` to take the best offer immediately. A later quote replaces that trader's earlier one. At ten seconds a quote expires. With equal prices the earlier order takes priority.

For example, a seller asks 90 and a buyer offers 100 a second later. With `[(0, -1, 90), (1, 2, 100)]` the default `first` returns `[90]`. Under `bid` the buyer pays 100. Under `random` the expected payment is 95. Replaying a log cannot recover the actual random draw.

All 617 later rounds use the order of submissions in the file. The replay receives no trade prices, match times, matched identities or outcomes. Automatic orders carry no price. Consecutive identical entries count once. The test compares the mean reconstructed payment with total spending divided by the recorded trade count, before rounding. On 53 held-back sessions it recovered the mean exactly in 265 of 283 rounds. Mean error was 0.053% against 0.135% with quotes lasting eleven seconds. The 90th percentiles were zero and 0.385%. The result was inconclusive without the matchmaker treatments or without the random-price treatment.

**Forecasting before a round begins.** The previous results on these sessions were known. The advance comparison remains inconclusive.

For a laboratory auction, use `formalgen.phenomena.market.next_price(prices, previous_clearing, clearing)`. Start at the first round's mean price. Move three quarters of the way to each later completed round's mean, then add a quarter of the scheduled change in clearing price. For example, prices of 80 and 100 give 95. A rise in clearing price from 100 to 120 raises the forecast to 100. The classroom comparison still carries 30% of the midpoint gap forward.

The [experiment schedules](https://github.com/ikicab/Trading-in-a-Black-Box/blob/master/Data%20overview.pdf) distinguish two sets of values and costs under FullLargeCE. Matching both sides of each sale and including 1,827 sales recorded only by sellers gives 6,604 trades in 1,231 rounds across 104 sessions. Where a matchmaker kept the difference, the price is what the buyer paid.

We replayed all 617 forecasts after the midpoint, updating after each completed round. On 53 held-back sessions, mean error fell from 3.47% with the old fixed gap to 1.87%. Recent prices alone gave 1.90%. The advantage over that comparison was inconclusive. The 90th percentile was 4.65%, against 4.60% for the last price alone. The 22.8% range on the direct price output applies to immediate clearing.

### Conversion during a dry week

How much water passed the gauge each day? Give `formalgen.phenomena.conversion.recession_week(before, high, volume, low, after)` five readings in megalitres. Supply the previous Sunday, Monday's high, the Monday–Sunday total, Sunday's low and the following Monday. For example, `recession_week(108, 100, 420, 25, 22)` estimates about 88 ML on Tuesday. The seven days sum to 420 ML. This requires a completed week.

A constant conversion rate makes successive daily losses a geometric progression. Fit the ratio to the total, working backwards for a late decline. Adjust the two outer losses using the adjacent days, then refit. Correct each day by the median miss in 160 similar weeks, weighted by distance. Restore the total and bounds. If the five readings fit a gauge reporting whole litres per second, allocate whole steps of 0.0864 ML per day. All calibrated alternatives get the same information and rounding rule.

[CAMELS-AUS v2](https://doi.org/10.5281/zenodo.14289037) supplies 112,125 weeks at 561 stations with less than 1 mm of rain on each of the nine days. Only 2000–21 weeks in development regions supply corrections. Across 74 held-back regions in 1980–2021, mean error fell from 1.86% to 1.85% of Monday flow against leaving both outer losses at the fitted rate. The 90th percentile fell from 4.05% to 4.03%. The gain was inconclusive on 2000–21 alone. Earlier results were visible during development.

The original comparison on four drugs remains inconclusive. The 8.7% range for the direct one-rate calculation combines the two applications. It was 4.13% on concentrations alone. Neither range measures the weekly reconstruction.

### Dissipation in a wind tunnel

The thrust reading survived but the torque reading is missing. To recover the shaft power coefficient CP, call `formalgen.phenomena.dissipation.shaft_power_coefficient(readings, rpm, advance, thrust)`. Supply slower runs of the same rotor as rows of `[rpm, J, CT, CP]`. Give the higher rotation speed, advance ratio J and measured thrust coefficient CT for the missing point. At least three distinct advance ratios must be within 5% of the fastest known rotation speed. Use the same diameter and air density throughout.

With rotation frequency n in revolutions per second and diameter D, the airspeed is J n D. In units of air density times n³ D⁵, useful power is J CT and loss is CP − J CT. A quadratic resisting force gives a constant loss coefficient at equal advance ratio. Fit a local quadratic to the slower run to estimate that starting point. Other development designs supply four corrections for changes in useful power, thrust, squared thrust and the effect of rotation speed on loss.

The [UIUC Propeller Database](https://m-selig.ae.illinois.edu/props/propDB.html) measures thrust and torque separately. Divide nominal speeds rounded to 100 rpm into lower and upper halves. The comparison covers 14,876 upper-half readings for 254 designs. On 126 held-back designs, mean torque error was 2.09% against 2.20% for a robust local line. Nine in ten misses were within 4.51% against 4.69%. Each method won on 63 designs. The gain was inconclusive inside the slower run's range of advance ratios alone, with speed increases below 5% removed, or with entire product lines held back.

The original 335 car comparisons remain inconclusive alone. The 11.5% range on force comes from keeping resistance coefficients fixed across both applications. The car-only range was 8.36%. Neither range measures the corrected shaft estimate.

### Scaling from two fitted slopes

Suppose a report gives individual amounts only for smaller members of a group. With all sizes and two fitted slopes, `formalgen.phenomena.scaling.group_amount(sizes, amounts, larger_sizes, overall_slope, larger_slope)` recovers the geometric mean amount of the larger members. For example, `group_amount([1], [3], [2, 8], 1, 1)` gives 12. Regress log amount on log size by ordinary least squares with an intercept, first for everyone, then for the larger group alone.

Multiply each slope by the corresponding sum of squared deviations of log size. This gives the sum of cross-products. Subtract the two groups’ internal cross-products from the overall one. Divide what remains by the gap in mean log size and by the product of the group counts divided by their sum. That gives the gap in mean log amount. This identity works even when no single power describes the observations.

The test computes both slopes from the same observations and rounds them to two decimals. It includes every split with at least one smaller and two larger members. Groups overlap. Each family or country counts equally. The earlier forecasts remain among the rivals.

- Across 460 splits of 38 mammal families, the 15 held-back families gave an average miss of 0.0111 doublings against 0.0559 assuming equal group sizes. The 90th percentile fell from 0.155 to 0.023.
- Across 193 splits of 15 countries, the eight held-back countries gave an average miss of 0.736% of metropolitan GDP against 2.51% after adding half a unit to the group weight. The 90th percentile fell from 7.72% to 1.17%. Equal group sizes gave 2.99%.

Both original half splits alone remain inconclusive. The comparison reused the split after other trials. It was also inconclusive with slopes rounded to one decimal. Close group sizes on the log scale can amplify rounding errors. The result requires summaries of the larger amounts and supplies no range for forecasting from smaller observations alone.

### Quantum interference after a choice of measurement

What changes when the apparatus records the path? [Amit Goswami’s account of quantum activism](https://amitgoswami.org/2016/03/23/an-introduction-to-quantum-activism/) asks what role an observer plays in measurement. The test here concerns a physical record. [Jacques and colleagues](https://arxiv.org/abs/quant-ph/0610241) changed the apparatus after the photon entered. [Ma and colleagues](https://arxiv.org/abs/1206.6578) and [Ashby and colleagues](https://arxiv.org/abs/1601.06089) sorted detections by the other photon's measurement. In the latter experiments the fringes appear in the sorted groups and can cancel in the total. These tests cannot establish that consciousness selects an outcome or that a later choice changes the past.

Use `formalgen.phenomena.quantum.fringe_scan(readings, positions, period=None, marked=False)` for a scan with constant gain and offset. Give at least six pairs of position and reading in increasing position order. At a known period the fit uses a constant, cosine and sine, equivalent to calibrating the baseline, amplitude and phase offset of the two-output equation. Use a period of 360° for phase, 180° for a linear polarizer angle or 90° for a half-wave plate angle. Without a period, the fit searches from half a turn to one turn per four intervals on the calibration segment. A fully resolved path gives the calibration mean.

The [table](../formalgen/phenomena/data/fringes.json) has 6,588 readings on 103 traces in 23 papers. It includes photon coincidences, polarization projections, Ramsey fringes, atom interferometers and a quantum circuit. The collector reads measurement symbols from specific figures in versioned PDFs using PyMuPDF. The selection requires a readable linear scan and distinct symbols. Plots can introduce rounding errors and the choice of axis limits affects the error unit. Each paper counts once. All channels and conditions from it stay together.

Use the first two thirds of each trace in position order to predict the final third. This is a continuation along the horizontal axis, which need not be the order of acquisition. The rivals use the same calibration data. The repeating and triangular curves use the same period and the same flat prediction for resolved paths. Of 1,505 predictions from 15 held-back papers, the mean absolute miss was 3.73% of the vertical plotting span against 4.55% for the fitted triangle. The 90th percentiles were 9.66% and 10.3%. The result also held when calibrating on half or three quarters and when excluding the 24 resolved traces.

The first 13 papers were inconclusive with two thirds for calibration. The next ten papers alone passed that same comparison. This is an exploratory sample. Classical waves can also follow this curve. The test gives no range for a single quantum measurement. The separate comparison of correlations at three times still has only five held-back experiments.

### Synchronization from a brightness record

Two active regions on opposite sides of a star can make the strongest brightness period half the actual rotation period. Use `formalgen.phenomena.synchronization.spot_period(orbit_days, depth, flux)` to choose among the strongest period, twice that period and the orbital period. Supply the fractional primary eclipse depth, or zero when unknown. Give a detrended record with eclipses removed and gaps filled, sampled every 0.020434 day. The collector shows the exact masking and resampling.

Fold the signal at each candidate period. For the first two harmonics, add four times the root mean square amplitude and the real part of the correlation between adjacent turns normalized by power. For orbits shorter than 12 days, give one extra point to candidates within 0.25 natural log units of the orbital period. Omit this preference for a known depth below 0.002. These are empirical choices.

The comparison uses 8,875 non-overlapping records of up to 90 days from the [Villanova catalog](https://keplerebs.villanova.edu/). Each of the 581 systems has the same total weight. The target is the [Lurie et al. catalog period](https://doi.org/10.3847/1538-3881/aa974d), derived from the same Kepler observations. Only 28 of 298 held-back stars have depths that turn off the preference. The advantage over ignoring depth is exploratory. Other choices of weights and record length were examined. With 60 or 120 days the comparison was inconclusive.

This is a way to interpret a measured signal. The orbital forecast alone remains inconclusive. The comparison gives no error range for the phase equation and cannot establish that tides caused synchronization.

### Decision one choice ahead

For the Horizon Task, let A be the option shown once and B the option shown three times. After the first free pick, forecast the chance of A on the next play. Fit one policy for the group and shrink each player's coefficients toward it. Both fits use logistic regression with a quadratic penalty equal to the sum of squared deviations from the center. The group center is zero.

```python
from formalgen.phenomena.decision import next_choice

# Last pick (+1 A or −1 B), mean A minus mean B, free picks A minus B,
# last payoff minus the other mean signed by the last pick, then 1 for A or 0 for B.
history = [[[1, 2, 1, 4, 1], [-1, -3, 0, -6, 0]]]
chance, = next_choice(history, [[1, 2, 1, 4]])
```

Include forced observations in the means. Divide each payoff contrast by ten and apply tanh inside the fit. Divide the free pick difference by three. Give one history and one current situation per player. This is an empirical model of people's choices. The optimal Bernoulli decision and its value remain separate.

All 21 opening forecasts remain in the comparison. Fifteen groups also have later decisions. For each of 1,236 people, the first half of their eligible games in file or game-index order calibrates the policy. In the rest, use only observations up to the preceding play. Compare the predicted and observed shares across 595 group situations defined by turn, which option has more observations and the mean advantage in ten-point bands split at −10, 0 and 10. Groups carry equal weight. The opening forecast alone remains inconclusive. The combined result is narrow and exploratory. Other variants with four inputs can match it, and multiple variants were examined on these groups.

### Strategy from opening choices

To forecast the share cooperating in round two, use `formalgen.phenomena.strategy.second_round(opening, mutual, detection=.5)`. Both shares use the whole group. Count both players in a mutually cooperating pair. If six of ten cooperate and four of ten cooperate with another cooperator, the two facing a defector can switch. With half switching, `second_round(.6, .4)` gives .5. The half is an assumption. Observing a change of action does not identify whether someone noticed a defection.

The [Dal Bó and Fréchette records](https://gfrechette.com/data/Dal_Bo_2016a_data.txt) give 1,574 games reaching a second round across 32 treatments. First-round choices supply the inputs. The 25,600 second-round choices supply the targets. Keep the repeated IDs in two Duffy and Ochs games, one of which has fewer second-round records. Each of 12 papers counts equally. On eight held-back papers the average miss was 8.64 percentage points against 10.8 for the geometric mean of the two shares.

The original 25 opening forecasts remain. Estimate the last three opening shares from the three immediately before them, retaining uniform trust and the typical share elsewhere as rivals. Including those forecasts, the average miss was 8.52 against 10.6 and the 90th percentile was 17.9 against 24.5. A fitted multiplier came close at 18.1. The 52.3-point range on `needed_trust` uses uniform trust without updating across both rounds. The opening test alone remains inconclusive with a 35.7-point range.

This comparison reused the split after other trials. It does not settle the response rate. Assuming one third switch instead gave a smaller miss of 8.20 points. With earlier second-round choices from the same session, carrying forward the average change from round one to round two did as well at 8.46 points. First games alone and extending the half-switch rule to later rounds were inconclusive.

### Selection between wavelengths

Two wavelengths fade at different rates as light travels through water. The share of the first changes with the difference in attenuation. To estimate the 380 nm share of the sum at 380 and 490 nm, use `formalgen.phenomena.selection.spectral_share(upper, lower, middle)`. Give each endpoint as pressure in dbar and irradiance at 380, 412 and 490 nm in W/m²/nm. At the middle pressure supply only the last two bands. For example, `spectral_share([5, 4, 8, 4], [45, 1, 2, 4], [25, 4, 4])` gives one third.

Interpolate the log ratios to 490 nm along pressure. Add the departure from that line at 412 nm to the log ratio at 380 nm, scaled by the wavelength span ratio 110/78. This assumes the departure changes linearly with wavelength. Apply the resulting change in log odds as the advantage over one interval.

The [International Argo Program and contributing national programs](https://argo.ucsd.edu/data/acknowledging-argo/) provide the [profiles](https://doi.org/10.17882/42182) through the Global Ocean Observing System. The comparison covers 2,513 reconstructions in 479 profiles through 2025. All intervals on one float count together. With 143 floats held back, the mean miss fell from 0.497 percentage points with a linear correction to 0.472. The 90th percentile fell from 1.19 to 1.03 points. Excluding unverified readings retained the gain. Keeping only the shortest available interval per reading or testing 2026 separately was inconclusive. A quadratic correction after applying the constant-advantage model also tied at 1.03 points.

Including the original 24 countries unchanged, the 90th percentile was 1.28 points against 1.47 with the linear correction and 1.43 for the tightest rival. The 4.47-point range on `frequency_A` combines both applications without the spectral correction. The country forecasts alone remain inconclusive with a 37.5-point range. The optical gain requires readings on both sides of the gap.

### How quickly does a spatial pattern fade?

A fine stripe and a broad stripe can disappear at different rates. If both fields spread at the same rate D, every growth rate shifts by −Dk² for wave number k. Measuring two rates on the same branch fixes the slope and the uniform part. For example, decay rates of 3 and 11 at wave numbers 1 and 3 predict 6 at wave number 2.

Use `formalgen.phenomena.pattern.decay_rate(low_wave, low_rate, high_wave, high_rate, wave_number)` between the two measured wave numbers. Give positive rates for decay and use consistent units. This also applies to a single diffusing field with uniform loss. The two measurements cannot identify the coupling or tell whether the fields really spread equally.

The [table](../formalgen/phenomena/data/mode_rates.json) contains 553 readings on 51 series in 20 papers, including [spin gratings](https://arxiv.org/abs/1110.6874), [scattering by particles](https://arxiv.org/abs/1109.3293) and [atomic diffusion](https://arxiv.org/abs/1308.2528). The collector records marker centres read by hand, checks their positions against versioned plots and converts horizontal distances to squared wave numbers in panel units. Each series has its own scale. Select experimental points on linear axes. Omit the open markers the authors identify as obscured by back-reflection in [Figure 3](https://arxiv.org/abs/1507.00479).

Average repeated measurements at each end and withhold the 450 interior readings. Each paper counts once. On 334 readings in 11 held-back papers the average miss was 2.54% of the plotted vertical span against 6.49% for a straight line in wave number. Nine in ten misses were within 6.39% against 12.9%. This exploratory comparison measures interpolation. It gives no range for the fastest growing wave or for the spacing of spontaneous patterns. Of eleven candidate systems with measured spacing, only four met the assumptions after excluding flow, travelling waves, nonlocal effects and tuning to the answer.

### When is the harder task worth taking?

In [Geaney, Treadway and Smillie’s experiment](https://doi.org/10.1371/journal.pone.0131357) the easy task earns one displayed dollar on a winning draw. The harder task earns more on the same draw. With a 12% chance and a $3.04 prize, the expected increase is 0.12 × ($3.04 − $1) = $0.2448 on screen. Participants were offered 10% of winnings, so the extra work was worth **2.45 cents in expected cash**. For a worker who values only expected money and can complete either task, this is the most the extra effort and time can cost before the easy task pays better.

Use `formalgen.phenomena.delegation.next_effort(history)` for [Geaney’s 43 offers](../formalgen/phenomena/data/hard_task.json). For the [four other cohorts](../formalgen/phenomena/data/familiar_offers.json) use `next_effort(history, schedule="shared")`. The sequences differ only on offer 20, with a 50% chance in Geaney and 12% in the others. Start with an empty list. Append 0 for easy, 1 for hard or `None` for a missed offer. The result is a probability for the next choice. The task measures willingness to work, with no observation of an employer’s return.

All 94 participants saw the same sequence. Each of 41 development participants contributes a logistic response to payout probability, extra prize, expected extra pay and trial number. A penalty of half the sum of squared coefficients shrinks the fits toward the average at each offer. After each decision, give more weight to profiles that predicted it. The comparison omits the entire participant when fitting and scores each person once by root mean square probability error.

Across 53 held-back people the earlier forecast had a mean error of 0.377. Adapting to response strength and recent workload lowered it to 0.374. The strongest simpler forecast, chosen on development participants, adapted to response strength alone and scored 0.375. The difference was inconclusive (paired sign flips, p = 0.24). The original comparison of 69 contracts in 14 papers remains separate, with only two papers held back.

Four more cohorts contributed 9,220 decisions from 218 people. [Bryant et al.](https://doi.org/10.1371/journal.pone.0173439.s001) contributed 70 and [Gallagher et al.](https://osf.io/rv67g/) 100. In [Nunez et al.](https://doi.org/10.6084/m9.figshare.21127357.v2) use one usable placebo visit per person, 33 and 15 in the two studies. Split by source filename, a colon and the integer subject number. The chance and prize together identify each scheduled position, including six Bryant records with gaps. Missed offers occupy their position, contribute zero to recent workload and supply neither a likelihood update nor a scored choice.

| Familiar offers | People held back | Mean error | Best rival | Paired p |
|---|---:|---:|---:|---:|
| Four new cohorts, separate fits | 113 | 0.379 | 0.380 | 0.612 |
| Including Geaney, separate fits | 166 | 0.378 | 0.379 | 0.162 |
| Four new cohorts, shared fit | 113 | 0.370 | 0.370 | 0.191 |
| Including Geaney, shared fit for the four | 166 | 0.371 | 0.372 | 0.118 |

The first two rows use the original method. After seeing those results we compared alternatives on development participants and repeated the test with one pool of 105 development participants for the four identical schedules. Every rival could use the pool. Geaney always kept its own fit. The strongest rival adapted only to workload in the first three rows and only to response strength in the last. **The advantage remains inconclusive.**

### Do response patterns carry across studies?

Pass `transfer=True` to `next_effort` for an equal mix of the local forecast and one learned from Ohmann development participants. Each external participant contributes a logistic adjustment to local offer odds based on the offer terms, trial position, recent workload and last two choices. Weight the adjustments by how well they predicted earlier choices. A skipped offer supplies no answer. The default stays local.

We repeated the comparison after seeing the earlier results. Among the 113 held-back people in the four cohorts with the same schedule, mean error fell from 0.372 for the strongest rival to 0.368. None of 4,000 sign flips matched that gap. Including Geaney gave 0.369 against 0.370 across 166 people (p = 0.0775).

We then reversed the direction, learning adjustments from the four cohorts and scoring every choice reached through offer 43 in the Ohmann studies. Mean error was 0.345 against 0.344 for the local forecast across 260 held-back people. Across both directions, 426 people contributed once each, with mean error 0.354 against 0.355 (p = 0.305) and 90th percentile 0.460 against 0.462. **The narrower gain did not generalize.** The unseen-offer comparison below reuses the Ohmann participants.

### Can we tell when the forecast will struggle?

Use `formalgen.phenomena.delegation.effort_warning(history)` immediately after the first 17 offers, provided every choice is recorded. Among these offers, 98 pairs have one offer at least as good on both chance and prize and better on at least one. Count a reversal when someone chose hard for the weaker offer and easy for the stronger one, in either order. The warning turns on at 10 reversals. It concerns this person's **next 17 choices in this task**. Changing costs or fatigue can produce the same pattern.

Define high error as exceeding the 90th percentile of development participants’ root mean square probability errors on choices 18–34. The original two comparisons suggested the warning. We then fixed the rule and tested it on 81 of the 113 new held-back people who had all 34 choices. The last two rows score the same people with the separate fits above, using two definitions of high error.

| Held-back group | Error cutoff | High error with warning | High error without warning |
|---|---:|---:|---:|
| Geaney, familiar offers | 0.423 | 9 of 10 | 10 of 43 |
| Ohmann, unseen offers | 0.436 | 14 of 34 | 26 of 226 |
| Four new cohorts, frozen Ohmann cutoff | 0.436 | 16 of 24 | 3 of 57 |
| Four new cohorts, new development cutoff | 0.489 | 7 of 24 | 0 of 57 |

With the earlier cutoff the warning caught 8 of 9 high errors in Bryant and 8 of 9 in Gallagher. All 24 warnings came from those two cohorts. The two placebo groups had only 16 complete held-back records and one high error, which the warning missed. With the follow-up shared forecast and the same earlier cutoff, 14 of the 24 flagged people and 3 of the 57 others had high error.

Warnings miss many large errors. Both forecasts therefore adapt after **every** decision. Each fitted profile starts with 12 equally weighted possibilities. Multiply its log odds of choosing hard by ½, 1, 1½ or 2 to vary how consistently the person follows that profile. Add −⅓, 0 or ⅓ times the number of hard choices minus easy choices among the last three trials. This allows for rest, no effect or persistence. Average the resulting probabilities, then multiply each weight by the probability it gave the observed choice. The original forecast has multiplier 1 and zero workload effect.

The comparison also tests switching to this forecast only on trials 18–34 after a warning. Every person and every observed choice still count in the forecast comparison. A warning is a reason for caution about the next predictions. It does not identify a lasting personal trait.

### Can we forecast a new offer?

In [Ohmann, Kuper and Wacker’s two studies](https://doi.org/10.1371/journal.pone.0262902), 514 people made [24,290 choices](https://osf.io/35k2w/) in a timed task. Two offers added almost the same expected amount over easy work. Of the 260 people held back, 143 (55%) chose hard work at an 88% chance of an extra 0.42, and 115 (44%) at a 12% chance of an extra 3.12. **71 chose hard only for the smaller, more likely prize and 43 only for the larger, less likely one.** Everyone saw these offers in the same order, six trials apart. The difference could reflect order or fatigue. Both studies announced a 5% conversion of displayed winnings. Study 2 paid everyone an extra €5 at the end.

Use `formalgen.phenomena.delegation.offer_chance(history, probability, reward)` with the full displayed hard prize. For example, `offer_chance([(.12, 3.04, 1)], .5, 1.42)` estimates a 42% chance of choosing hard after choosing hard on the first offer. Each earlier triple gives the chance, prize and choice (0 easy, 1 hard). Use at most 69 earlier choices, the three chances .12, .5 and .88, and hard prizes from 1.24 to 4.21. The easy prize stays at 1. The test covers the published sequence. Changing its order or applying the result to employment contracts is extrapolation.

Each of 254 development participants supplies a logistic fit to chance, extra prize, their product and trial number. Standardize over the 70 offers and penalize the sum of squared coefficients, including the intercept, by 1/8. Fit without anyone’s answer to the current offer. Weight each fit by the likelihood of the person’s earlier choices, excluding their own fit. Score only trials reached, once per person by root mean square error.

On 12,267 held-back choices the adaptive forecast averaged 0.341 against 0.342 for the strongest development rival, adapting to workload alone (paired sign flips, p = 0.0055). At the 90th percentile the error was 0.448 against 0.454 for workload alone, 0.458 for switching only during a warning and 0.460 for the original forecast. **Unseen offers pass. Delegation remains level overall** because the familiar-offer test was inconclusive.

Trial 20 is recorded with a 50% chance in Geaney and 12% in both later studies. Keep each source as published. In the earlier comparison using fixed response strength and no workload effect, removing trial 20 from fitting, history and scoring in the later studies while preserving the original trial numbers gave 0.343 against 0.346 for a threshold per chance with the log of the extra prize.

The direction can also change across tasks. In [González-Jiménez’s arithmetic experiment](https://doi.org/10.3982/QE2275) a single paid round out of ten at €2.50 per correct answer and ten paid rounds at €0.25 gave the same expected rate per answer. The [replication files](https://doi.org/10.5281/zenodo.10911176) give 118 versus 97 attempts and 98 versus 81 correct answers per person, respectively. Mean individual accuracy was close to 83% in both groups. Each session used one contract. Giving each session equal weight, 8 of 56 ways to split these eight sessions into groups of three and five give at least as large an absolute gap in correct answers. This comparison alone gives little basis for recommending lottery pay.

An additional check used the [two online piece-rate experiments](https://doi.org/10.17632/8svjvmskyh.1). Pay was certain and the worker’s choice also generated a donation. Among 114 workers, use both projects and the original one-based row number prefixed by `EER-D-13-00550_data_agents.dta:` to keep each worker together. The cost of effort e was e²/2. For the next rate, carry forward a fraction of the previous choice minus its cash optimum. Fit the fraction by least squares through zero on other development workers. Optimize over the 15 permitted levels. On 60 held-back workers the miss averaged 1.67 levels against 1.70 for a line in previous effort and new rate. That comparison was also inconclusive. The package does not redistribute the individual records.

### Who sends a costly message?

When sending is more attractive to one type, how often does each type actually send? In the [lobbying game](https://pure.uva.nl/ws/files/2211444/26390_6.pdf) the fee is the same but the prize differs. In the [resource game](https://doi.org/10.1098/rsos.220335) the prize is the same but the fees can differ. Divide each fee by that type’s prize. The net gain at full belief is then one less this fraction.

Use `formalgen.phenomena.signaling.session_rates(design, high_cost, low_cost)` with these fractions for a repeat of `"lobbying"` or `"resource"`. In the latter game, fees of 200 and 1,500 against a prize of 1,200 give estimated sending rates of 55% and 10%. A line in net gain allows an offset for each game and type. Each session has equal weight. The fit omits the entire session it predicts.

The [counts](../formalgen/phenomena/data/messages.json) cover 6,127 decisions in 27 sessions. Use the actual counts in Table A2, including 50 decisions for HS4. Retain the equal-cost controls in the [resource data](https://doi.org/10.17632/dv4wn5jr2g.1) and omit the two incorrectly programmed blocks as the authors did. Eight sessions set the coefficients and choose the rival. In 19 held-back sessions the mean error was 10.7 percentage points against 12.6 using the same average cost for both types. The nine-in-ten limits were 21.2 and 22.8.

This was exploratory. A logistic fit was inconclusive against its closest rival. The straight line had the smaller development error. Its advantage over dropping just the type offset is less certain. The study covers two games and five fee schedules. It cannot settle how people play a new game, what receivers believe or whether the equilibrium rates in `predict` are accurate. The wider search yielded only seven papers from five teams.

### Consensus from ranked revisions

How much of the advice did someone take? A move of one unit closes a quarter of a gap of four and half of a gap of two. If only summaries and ranks survived, `formalgen.phenomena.consensus.ranked_weights([4, 2], [1, 2], [1, 1], .375, .125, 1)` recovers weights of 0.25 and 0.50.

Separate one person's partial moves toward advice from moves away (`away=True`). For each set give absolute gaps, ascending ranks of the fraction moved, ascending ranks of move size, the mean and population standard deviation of the fractions and the mean move size. Use magnitudes throughout and equal ranks for ties. Use the resulting weights for one step with the adviser fixed. For moves away set repulsion to one and tolerance to half the gap. A person who stays put gets weight zero. Anyone reaching or passing the advice gets one. A single move in a set is already determined by its mean.

Start with normal scores at the midranks. Pool adjacent reversals in move size, weighting by inverse squared gap, then in the fraction moved. Restore the two means and the remaining spread orthogonal to the gaps. Repeat 64 times. This estimates the weights, with no guarantee of satisfying every constraint.

The [advice studies](../formalgen/phenomena/data/advice.json) cover 40 experiments and 2,199 participants. Compute each person's root mean square error as a percentage of the root mean square gap on the same late questions, then average by experiment and paper. On 12 held-back papers the average fell from 3.97% with log odds of ranks to 3.96% (paired p = 0.023). The 90th percentile fell from 9.29% to 9.27%. Earlier trials used the same split. Reversing the order of the two pooling steps tied at the reported precision. Including all 10,956 eligible participants gave 4.28% and 4.27% respectively against log odds, with an inconclusive advantage over evenly spaced ranks. **Forecasting from early responses alone remains inconclusive.** The separate group experiment is unchanged.

### Branching with sibling counts

How many nodes have no grandchildren? Suppose three parents have two children each. Three of the six children go on to have one child each. If two of those three are siblings, two parents have grandchildren. If none are siblings, three parents do. Including the leaves, ten or nine of the twelve nodes have no grandchildren.

Use `formalgen.phenomena.branching.ended_chains([[0,6,0], [1,3,0], [2,3,3]], 1, "school")` for the first case. Give one row per brood size, listing that size, the number of nodes with that many children and how many of their children have children. Count unordered pairs of continuing siblings across the whole forest. This requires observations through the second generation.

Within each size, allocate the continuing children without replacement. Extra pairs imply more empty broods. Adjust the expected count by the excess pair count times the covariance of empty broods and pairs divided by the variance of pairs. Fit the strength of this correction and a bias proportional to the distance between the count bounds on other development sources of the same kind. Round within those bounds.

The [counts](../formalgen/phenomena/data/broods.json) cover 498 schools from [mathematical genealogies](https://doi.org/10.5281/zenodo.23652111) (`school`), 100 [discussion forums](https://convokit.cornell.edu/documentation/reddit-small.html) (`forum`) and 100 languages from [Universal Dependencies](https://universaldependencies.org/) (`word`). On 357 held-back collections the mean miss fell from 0.150 to 0.124 percentage points. Nine in ten misses were within 0.338 against 0.424. The gain held on schools alone and on the 252 collections where the bounds left a choice. Forums and languages were inconclusive separately.

Including the 49 original papers unchanged, the 90th percentile fell from 0.617 to 0.536 points. This comparison reused the split after earlier trials. The tail is sensitive to calibration. Fitting the same correction with pair variance in place of the width and leaving the count unrounded gave 0.521 across all sources and 0.387 on the new collections alone. The 10.4-point range on `extinct_by` measures the direct branching equation across all settings. On the papers alone that equation remains level with a 26.7-point range.

### Complementarity and combined efficiency

Two units supply 75% and 25% of a plant's gross electricity. Their sampled gross efficiencies are 25% and 50%. With electricity output fixed, heat required is inversely proportional to efficiency. Use `complementarity.predict(.25, .50, .75, -1)["output"]` to get 28.6%. Weighting efficiency directly by output would give 31.25%.

The [EPA hourly records](https://zenodo.org/records/24051909) give 9,790 pairs of units over 2018–25. Sample 100 full operating hours per unit at regular intervals through the year. Compute gross efficiency as 3.412 times sampled MWh divided by sampled heat in million Btu. For the other hours only the output shares enter the estimate. The observed combined heat for those hours supplies the check.

On 443 held-back plants, the mean miss was 0.242% against 0.255% for the output-weighted arithmetic mean less variance divided by that mean. Nine in ten misses were within 0.534% against 0.555%. The gain held in both four-year periods. With only 24 sampled hours the 90th percentiles tied. This reconstruction needs the output mix and representative samples.

### Allocation from a fitted budget curve

`formalgen.phenomena.allocation.recover_pair(budgets, amounts, intercept, slope)` estimates the last two allocations to A from five budgets, the first three allocations and a regression that used **all five** allocations. For each fifth, B is its budget minus A. Divide A and B by the third budget, then fit log A on log B with an intercept and equal weights. Use natural logs.

A positive slope gives the curvature for B when A has unit curvature. First split each of the two larger budgets at equal marginal worth. The missing residuals must cancel both the sum of the three known residuals and their sum weighted by log B. Correct the two log weights, update both allocations and repeat. This gives a local solution. Nearly equal remaining amounts and coarse coefficients can make recovery unreliable.

The comparison simulates reporting both coefficients to four decimal places from the [Eurostat household budgets](https://ec.europa.eu/eurostat/databrowser/view/hbs_str_t223/default/table?lang=en). It keeps 162 surveys across 34 countries. Malta in 2005 gave a negative slope, so the curve methods use the previous allocation there. On 12 held-back countries the average miss was 0.139% against 0.178% after just one correction. Nine in ten misses were within 0.0344% against 0.127%. The mean includes the much larger fallback errors. Earlier results were known and several precisions were tried. Three decimals gave no clear advantage.

The original forecast from the middle fifth alone remains inconclusive. The 9.72% and 23.5% ranges still refer to the original unequal-curvature and common-curvature calculations respectively.

### Complementarity in a factorial summary

When all four treatments contributed to a report but the joint mean is missing, use `formalgen.phenomena.complementarity.factorial_output(control, first, second, interaction, within_ss)`. Supply the untreated group and each single treatment as equally long lists in original units. The last two inputs summarize **all four** groups on the square-root scale.

- The interaction is the joint mean of square roots minus the two single-treatment means of square roots plus the control mean of square roots. This is the departure from additivity at substitution 0.5. Use the full difference of differences, with no division by four.
- Within each treatment, subtract its own mean square root from each square root. Sum the squared differences across all four treatments to get `within_ss`. In a balanced analysis with blocks, include both block and residual sums of squares.

For example, `factorial_output([1, 1], [4, 4], [9, 9], 1, 2)` returns 26. The joint mean on the root scale is 5. The remaining variance is 1, giving 25 + 1 in original units.

The test derives both summaries from the [Nutrient Network measurements](https://doi.org/10.5061/dryad.0dt27vb) and rounds them to two decimals. It uses the original 70 blocks at 25 grasslands. The previous results on the split were known. On 14 held-back grasslands the mean miss was 0.0221% against 1.73% subtracting only the two single-treatment contributions to scatter. Nine in ten misses were within 0.05% against 2.82%. This checks recovery from a summary. Forecasts from single treatments alone remain inconclusive. The 44.5% range still applies only to the original pooled calculation at equal weights and substitution 0.5.

### Inheritance across repeated copies

How often does the fifth copy agree with the original if we know only what changed between consecutive copies? Give `formalgen.phenomena.inheritance.copy_retention(transitions)` a square table of counts for each step, with the old state in rows and the new state in columns. Use even and odd indices for the two traits in each class. Each table must start with the counts the last one ended with. The estimate follows both starting groups through the tables, treating copies in the same state as interchangeable. Two reversals can cancel. Round the number still matching after each step to a whole count consistent with the end totals and the parity of the reversals.

In [Jacoby et al. (2024)](https://osf.io/6zd4v/), 918 listeners completed 16,717 five-copy rhythm trials. For each of three pairs of intervals we track whether the first was longer. Group the absolute difference in 10 ms steps up to 500 ms. A state with just one copy identifies its next step. The gain persists among the 351 held listeners with fewer than half such links. Earlier comparisons with coarser classes were visible.

On 484 held listeners the average error was 1.47 percentage points against 1.73 for a regression on simpler guesses rounded by the same rule. Including the original 33 held genes gave 2.21 against 2.46, with nine in ten within 4.94 against 5.80. Genes alone remain level. The gain needs counts through the copy being assessed. The direct constant-rate equation has a separate range of 25.2 points across both settings, with 52.7 on genes alone. Neither comparison measures variation between populations.

### Matching when the final pairs are private

Held offers guarantee stability for submitted lists. A student who concealed a preference might still want a place at a school that would prefer them to a student it admitted. Lens 54 measures the share of markets where no such pair exists under the original preferences.

With just the size of the market, `formalgen.phenomena.matching.stable_fraction(n, m)` gives a rough advance estimate. If each of n applicants independently chooses among m programs at random, n(n−1)/m ordered pairs would share a first choice on average. Assume a constant risk per such opportunity and take the median negative log stable share per opportunity from other development papers. The 14 papers now have market sizes and the [survey, p. 485](https://doi.org/10.1007/s10683-020-09667-7) adds Castillo and Dianat. On six held papers the mean error was 5.64 percentage points against 12.2 for the nearest n²/m.

For small balanced markets with complete rankings use `matching.stable_totals(wishes, priorities, places)`. Rank each side best first using IDs from zero. The result lists possible sums of ranks starting at one for applicants and then programs, followed by each side's count of first choices. Each program has one first choice even with several places. The comparison counts unfilled places and unmatched applicants one rank below last. Starting from the applicant optimum, follow every cycle of applicants trading down to their next willing program. Enumerating all stable assignments can take exponential time.

Across 440 completed markets, 186 sets of totals were compatible with stability and 185 markets were stable. The compatible share is an upper bound. These are all the [decentralized markets](https://doi.org/10.5281/zenodo.14172224), all three [Stephenson mechanisms](https://doi.org/10.5281/zenodo.6791431) and the [paid first study of Vitaku, Brown and Palma](https://doi.org/10.17632/94cb3tbgnv.1). Giving lower lottery numbers priority within each class reproduces all 72 recorded outcomes under held offers from submitted lists. The earlier order reproduced 31. The correction leaves the original school comparison unchanged.

Across 30 held sessions the upper bound missed by 0 points on average against 1.61 for checking the four totals and combined ranks against the two extreme stable assignments. Neither sessions nor papers alone settled the comparison. Counting each paper or session once, the mean miss was 0.94 against 3.38 points and the 90th percentile was 1.33 against 13.7 (closest alternative 8.33). The combined result survived omitting 30 of the 36 held sources one at a time. Earlier results, including trials using only rank sums, were known. No measured range follows for an individual assignment.

### Extremes from a week of quiet days

How often does a stretch of days contain heavy rain? When only monthly summaries are available, use `formalgen.phenomena.extremes.seasonal_exceedance(quiet_week, after_week, days)`. A quiet day stays at or below the chosen level. In each month count days with eight complete readings ending on that day.

- `quiet_week` gives the fraction of these days preceded by seven quiet days.
- `after_week` gives the fraction of those preceded by a quiet week that cross the level.

Give both lists in calendar order, January first. Day eight determines which month's quiet fraction to use. For each day from the eighth through the last, multiply the chance of staying quiet by one minus that month's crossing rate. Average over all 365 possible starting dates and subtract from one. The approximation assumes a week captures the relevant recent history. It cannot see storm dates or which windows contained a crossing.

The [GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily) comparison keeps all 43 original stations and adds 134 reference stations. Each new site is at least 500 km from the others. Test 10, 30 and 90 days at 10, 20 and 50 mm and at the earlier 99th percentile. Disjoint blocks and all starting dates count equally. Each station gets one vote.

On 80 held-back stations the mean miss was 0.944 percentage points against 1.15 for independent weeks with seasonal rates. Nine in ten misses were within 2.67 points against 3.06. The improvement held for the new sites alone. It was inconclusive on the original sites alone, on 30 and 90 days alone, and in a separate check on 2016–25. The estimate uses summary counts from the same years as the windows, 2001–15. Direct forecasts from the earlier daily rate retain separate ranges of 13.4 points with 84% independent days and 18 points with independent days.

### Criticality · estimating the order exponent

The improvement requires **two separately fitted exponents from the same continuous transition**. Use `formalgen.phenomena.criticality.widom_beta(gamma, delta)` with the susceptibility exponent γ and the critical isotherm exponent δ. The slope of log magnetization against log field at the transition is 1/δ. Widom scaling gives β = γ/(δ−1). In [CrI₃, Table I](https://arxiv.org/pdf/1803.01326v1#page=5), use the isotherm value 5.32 with γ = 1.136 to estimate β ≈ 0.263. The 5.37 in the same row as γ already uses the measured β of 0.260.

The [144 measurements](../formalgen/phenomena/data/exponents.json) from 93 papers favor Kouvel–Fisher fits for β and γ where available. The estimates can share magnetization data, so this checks consistency across fits. Repeated materials, compositions in one paper and field settings count together. Combining these with the layered magnets below gives 135 families. On 66 held-back families the average miss was 0.0255 against 0.0372 for a power law fitted to γ and δ. Nine in ten misses were within 0.0788 against 0.0800. Without either input both methods use the original spin estimate.

Results on the first 110 measurements were known before the last 34 were collected. On all 44 held-back families with both inputs, the average miss was 0.0203 against 0.0379. The 14 new held-back families alone were inconclusive. Multiplying the Widom estimate by a median correction from other families made no clear difference. This comparison gives no error range for the magnetization itself.

#### Layered magnets without both fits

The order equation assumes that spins can point only along one line. Before using `formalgen.phenomena.criticality.order_exponent`, check the spin constraints independently of the exponent. The groups below are approximations. A preferred orientation can coexist with other anisotropies.

| Input | Estimate | Evidence used for assignment |
|---|---|---|
| `axis` | 1/8 from the equation | [K₂CoF₄ and Rb₂CoF₄](https://doi.org/10.1016/0031-8914(69)90073-1), [ErBa₂Cu₃O₇](https://doi.org/10.1103/PhysRevB.40.2624), [CsDy(MoO₄)₂](https://www.saske.sk/CLTP/upjs/2D.html) and [Fe(NCS)₂(pyrazine)₂](https://doi.org/10.1103/PhysRevB.69.224405) |
| `weak axis` | A quarter of the way from 1/8 to 0.23, chosen on development magnets | [K₂NiF₄, Rb₂MnF₄, K₂MnF₄, low-field Rb₂MnCl₄ and (CH₃NH₃)₂MnCl₄](https://doi.org/10.1016/j.ssc.2010.11.016), [K₃Mn₂F₇](https://doi.org/10.1103/PhysRevB.19.509), [Cr₂Si₂Te₆](https://www.ornl.gov/publication/magnetic-correlations-quasi-2d-semiconducting-ferromagnet-crsite3) and [MnPS₃](https://doi.org/10.1088/2053-1583/ad4ef1) |
| `plane` | 0.23 as a planar approximation | [Rb₂MnCl₄ above 5.8 T](https://doi.org/10.1016/S0921-4526(96)01182-9), [Rb₂CrCl₄, K₂CuF₄ and K₂FeF₄](https://arxiv.org/pdf/0802.0480v1#page=2), [the two barium nickel compounds](https://doi.org/10.1103/PhysRevB.96.214428), [Sr₂CuO₂Cl₂](https://doi.org/10.1103/PhysRevLett.75.2212), [La₂NiO₄](https://doi.org/10.1038/s42005-024-01701-x) and [YBa₂Cu₃O₆₊ₓ](https://researchoutput.ncku.edu.tw/en/publications/neutron-scattering-study-of-magnetic-excitations-in-yba2cu3o6x/) |

All 53 observations in [Table A1](https://arxiv.org/pdf/0802.0480v1#page=17) remain. The two field settings on Rb₂MnCl₄ count as one material. The comparison uses the median of other development magnets for the 31 settings without an assignment. The previous results on these materials were known. Of 23 held-back magnets only ten had an assignment. The average error fell from 0.0787 with one axis throughout to 0.0346, close to 0.0368 for the median within each group. The result is level. It gives no range for the order itself.

### Routing · when two paths peak at different times

The gain is confined to reconstructing peak generator output with simultaneous heat readings. Use `formalgen.phenomena.routing.peak_output(rated, alone, heat, curves, joint_heat)` for two to four independent units. For each unit give its rating and solo peak in gross MW, its peak solo heat in million Btu/hour and the median heat and output in up to ten bands of solo heat. Each row of `joint_heat` gives heat for all units in the same hour. A zero means off.

Interpolate the nondecreasing solo curves. Beyond the highest solo input, extend the slope from the first band to the peak, bounded below by the ratio of the two maxima and above by the heat available. Limit each path separately to the larger of its rating and solo peak. Add the flows within each hour, then take the best hour including solo operation. This requires observations during the period of interest. It gives no range for the direct flow bound or an advance forecast.

The [EPA hourly records](https://zenodo.org/records/24051909) cover 2018–25. The [unit crosswalk](https://zenodo.org/records/17582121) ends in 2024, so the 2025 check uses that roster and requires the same units. Keep complete hours with positive output on running units. Score against the observed peak. [Reported heat can be calculated or apportioned](https://www.epa.gov/system/files/documents/2024-12/ecmps_emissions_reporting_instructions-12202024.pdf#page=78). Years and pairs at a facility count together.

| Held-back systems | Mean error | Strongest simpler estimate | 90th percentiles | Paired p |
|---|---:|---:|---:|---:|
| 217 across both settings | 4.41% | 4.45% with five bands | 7.73% vs 7.90% | 0.0135 |
| 210 facilities | 2.67% | 2.71% with five bands | 6.38% vs 6.53% | 0.00825 |
| 165 facilities in 2025 alone | 2.40% | 2.47% with proportional extension | 6.17% vs 6.08% | 0.164 |
| 7 network and memory systems | 56.6% | 24.8% with a multiplier on the best route | 199% vs 31.9% | 0.451 |

Earlier results on these systems were known. The five-band estimate merges neighboring bands. The gain over it is small. The 2025 follow-up alone was inconclusive. The [6GSMART-EZ measurements](https://doi.org/10.5281/zenodo.17737767) add a sixteenth network or memory system. All 42 cases in this setting still use the sum of the separate rates. It can greatly overstate the flow achieved together.

### What still needs data

- **Interaction** still has only 5 of 15 culture series or networks held back. Connected bottles count together. The feeding result does not establish accuracy on population changes.
- **Routing** still needs measurements of the separate bottlenecks in networks and of flows through crossovers.
- **Delegation** has only 2 of 14 papers held back. **Quantum** has only 5 of 12 experiments held back in the three-time test. Even a clean sweep of five could be luck. The [photon experiment in Table I of Moreva et al.](https://arxiv.org/abs/1710.00707) counts once.
- **Pattern** needs a published model in which both fields spread and neither flows, with a spacing that was measured and not used to tune the model. Four systems qualify so far, [fairy circles](https://doi.org/10.1073/pnas.1504289112), [Nodal and Lefty in cells](https://doi.org/10.1038/s41467-018-07847-x), [a reaction in a gel](https://arxiv.org/abs/physics/0301079) and [vascular cells](https://doi.org/10.1073/pnas.0308436101).
- **Signaling** needs experiments that print the premium, both costs, the share of high types and how often each type sent the message. Seven papers by five teams do so, for example [Szamado and others](https://doi.org/10.1098/rsos.220335) and [Potters and van Winden](https://pure.uva.nl/ws/files/2211444/26390_6.pdf).

The measurements are small tables in [`formalgen/phenomena/data`](../formalgen/phenomena/data), each with its source, locator, licence and retrieval date. They keep the terms of their sources, some of which are stricter than this repository's licence or not stated. Read one from its source again with `python scripts/collect_lens_evidence.py NAME`, then judge the lenses again with `python scripts/collect_lens_evidence.py standing`. The [tests](../tests/test_lenses.py) compare the stored grades with a fresh measurement and [recompute every lens by a second method](../tests/test_second_method.py).

### Single cases

An `observations` field adds one worked case. None of these settles anything alone.

| Model | Test of the mapping | Evidence beyond the model |
|---|---|---|
| heat | Thermal mass to RC circuit | 15 NPL heat flux measurements and a separate exploratory couples test below |
| oscillation | Driven mass to series RLC circuit | [One measured current peak](https://arxiv.org/pdf/1908.01891#page=6) at 1,044 Hz versus 1,056 Hz predicted |
| entanglement | Spin axes to photon polarizers | [Weihs et al., pp. 3–4](https://arxiv.org/pdf/quant-ph/9810080) reported a CHSH value of 2.73 ± 0.02. Their approximate visibility of 97% gives 2.74 at ideal alignment. This is a same-experiment consistency check. |
| growth | Logistic growth to internet adoption | [Great Britain household shares](https://www.ons.gov.uk/peoplepopulationandcommunity/householdcharacteristics/homeinternetandsocialmediausage/bulletins/internetaccesshouseholdsandindividuals/2015-08-06/pdf#page=40) for 2011–15. Mean absolute error of 0.70 percentage points versus 3.00 for a linear forecast, both fitted to 2006 and 2010 |
| hysteresis | Relay to thermostat and buffered writes | Film thresholds for calibration |
| learning | Single cue to trust updates and cooling | [Published learning rates](https://doi.org/10.1111/desc.70205) for scenarios with an assumed prior of 0.5 |
| behavior | Urge and response to cue detection | [Published resistance and enactment estimates](https://doi.org/10.1037/a0026545) from one experience sampling study |

Household data from the Office for National Statistics, Table 24. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

To add an area, start with one bounded problem and its assumptions. Supply the same fields as [heat](../formalgen/phenomena/heat.py), a predictor, a reference calculation by a second method and a transfer with a stated limit. Test boundary cases and rejected inputs. Add the model to [the catalog](../formalgen/phenomena/catalog.py) with the next stable number, a distinguishing test and the other eleven descriptors. Update the inventory test and installed checks. Preserve numbers when adding another application of the same family. State the `basis` and write `own_test` and `invariants`. Where ten independent sources exist, add a collector, its table and `evidence` against every simple guess you can think of. Choose everything on the sources that are not held back. If an output of the model was compared, name it in `gives`, so that its forecasts carry a range. Otherwise say in `UNTESTED` what is missing.

## Example of a connected system

At each time step a controller sets heater power, a relay can interrupt it, and heat transfer determines the next measurement. Carry the state forward. This is a calculation with synthetic parameters.

```python
from milfoil import predict

temperature, cutoff = 290, 0
for step in range(12):
    cutoff = predict("hysteresis", dict(signal=temperature, lower=292, upper=295, previous=cutoff))["state"]
    command = predict("feedback", dict(target_K=298, measured_K=temperature, gain_W_per_K=2, max_power_W=8))["power_W"]
    power = command * (1 - cutoff)
    temperature = predict("heat", dict(initial_K=temperature, bath_K=290, G=1, C=10, power_W=power, time_s=5))["temperature_K"]
    print(step + 1, power, temperature)
```

The relay also illustrates a phase transition with memory. Its example uses the reported cooling and heating peaks of [VO₂ film V-A, Table 1](https://doi.org/10.1038/s41598-018-23412-4). The states at 55 °C are consequences of the idealized relay. The paper supplies calibration rather than an independent test of those predictions.

## Heat transfer

One uniform body exchanges heat with a fixed bath through a passive conductor. With constant heat capacity C, conductance G and heater power P, the temperature difference x obeys C dx/dt = P − Gx. For G > 0 its equilibrium is P/G and its time constant is C/G. With G = 0 the body integrates the supplied power. The model omits internal gradients, variable properties and phase changes.

- **Static limits.** The Modelica conductor at 2 W/K between 310–320 K and 295–300 K transfers 20–50 W. The checks include QUDT dimensions, rational intervals, Z3 bounds and a deliberately false 49 W ceiling. Two layers at 2 and 4 W/K between 330 and 300 K each carry 40 W. The separate [Lean plan](../examples/equations/mathlib-modelica.json) proves the heat-flow sign under its stated assumptions.
- **Electrical transfer.** In a [linear RC circuit](https://web.mit.edu/snively/www/2_005%20Coursenotes-1.pdf#page=255) replace the temperature difference with voltage, heater power with current, thermal capacitance with capacitance and G with 1/R. The closed form is checked against an independent SciPy integration at four times for each of two currents.
- **Laboratory comparison.** [NIST Technical Note 2059, Table 7](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2059.pdf#page=30) gives the NIST-only fit k = 0.03803 + 0.0001227 T in W/(m·K) with mean surface temperature T in °C. [Appendix C, Fig. 24](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2059.pdf#page=42) supplies the [15 NPL cases](../formalgen/phenomena/npl.csv). Convert thickness to m and temperatures to K. Evaluate the SRSD slab and Modelica conductor with G = kA/L, then divide power by area to compare heat flux. The forms agreed exactly. Mean absolute percentage error was 1.19% versus 12.11% with k fixed at 90 °C. All 15 predictions were low. This retrospective comparison covers one glass mat study. The NPL values were excluded from the fit. Repeats and measurement uncertainty limit generalization.

### Does an exchange model predict satisfaction?

This is a falsifiable analogy. For two equal thermal masses exchanging heat in isolation, each moves a fraction w of the initial gap toward the other over a fixed step, with 0 ≤ w ≤ ½. Transfer just the update to two partners' scores. In the study, a step is a scheduled prompt, without uniform elapsed time. The score measures reported relationship satisfaction. A fit cannot establish emotional contagion or causality.

From a checkout with pandas and your own [authorized archive](https://rdc-psychology.org/en/zygar-hoffmann_2020), run the local analysis. Keep the ZIP outside the repository.

```sh
python -m scripts.check_couples_transfer /path/to/zygar_0078.zip
```

Use the [existing study scoring rule](../scripts/summarize_couples.py) on complete, regular prompts. Require two distinct partners at the same scheduled prompt, with both also present at the next index on the same day. Reserve couples by a fixed hash before fitting. Estimate personal baselines from week one. Fit the exchange weight and a separate own-mean reversion weight by constrained least squares on week two in training couples. Evaluate weeks three and four in held-out couples, weighting each couple equally in mean squared error before taking its square root.

| Split or forecast | Result |
|---|---:|
| Training | 3,972 paired transitions in 215 couples |
| Evaluation | 1,540 paired transitions in 41 couples |
| Repeat current score | 1.119 RMSE |
| Exchange with partner, w = 0.174 | 1.097 RMSE |
| Revert toward own week-one mean, weight 0.378 | 1.022 RMSE |

Exchange beat own history in 12 of 41 evaluation couples. Own history was the stronger aggregate predictor. This exploratory result concerns these particular models and split.

Data credit goes to Zygar, C., Hagemeyer, B., Pusch, S. & Schönbrodt, F. D. (2020), [ZPID four-week couples study, version 2.0.0](https://doi.org/10.5160/psychdata.zrce18mo99_v20000). Only aggregate scientific results are reported.
