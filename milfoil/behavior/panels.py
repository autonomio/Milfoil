"""Paired observations and randomized contrasts. Every lag pair is supplied in time order."""

from typing import Literal
import numpy as np
from .common import Bit, Count, Label, Nonnegative, Positive, Prob, groups, rate, ratio, require, score
from .regression import Equation as E, panel


def binary(outcome, terms, **kw):
    return E(outcome, terms, "binary", **kw)


def count(outcome, terms, **kw):
    return E(outcome, terms, "poisson", **kw)


def multi(outcome, terms):
    return E(outcome, terms, "multinomial")


def forecast(rows, fits):
    return dict(
        brier=[
            dict(
                arm=k,
                recipient=s,
                **score([r[s + "_harm"] for r in rs], np.array([r[s + "_forecast"] for r in rs])),
            )
            for k, rs in groups(rows, lambda r: r["three_stage"]).items()
            for s in ("self", "other")
        ]
    )


def acceptance(rows, fits):
    """Estimate the component interaction only when acceptance alone was assigned."""
    for rs in groups(rows, lambda r: r["person"]).values():
        require(len({r["arm"] for r in rs}) == 1, "Each participant has one assignment")
    arms = {r["arm"] for r in rows if not r["holdout"]}
    require({"combined", "0-monitor"} <= arms, "Need monitoring alone and combined training")
    if len(arms) < 4:
        return dict(factorial=None)
    return dict(
        factorial={
            k: E(
                k,
                "monitor acceptance period monitor*acceptance monitor*period acceptance*period monitor*acceptance*period @person",
                m["family"],
            ).estimate(rows, m["pooled_precision"], m["ridge"])
            for k, m in fits.items()
            if "family" in m
        }
    )


def helping(r):
    require(r["helped"] or not r["cost"], "Cost of helping must be zero without help")
    return dict(costly=int(r["cost"] > 0))


def transitions(rows, fits):
    return dict(
        steady=[
            dict(initial=s, instruction=a, **rate([int(r["following"] == "steady") for r in rs]))
            for (s, a), rs in groups(rows, lambda r: (r["initial"], r["instruction"])).items()
        ]
    )


def budget(rows, fits):
    return dict(
        coverage=[
            dict(
                arm=k,
                coverage=np.mean([r["reply"] != "withheld" for r in rs]),
                errors_per_opportunity=np.mean([r["reply"] == "wrong" for r in rs]),
            )
            for k, rs in groups(rows, lambda r: r["verify"]).items()
        ]
    )


def checks(r, i, rng):
    r["opportunities"] = 6
    if "verified" in r:
        r["verified"] = min(r["verified"], r["opportunities"])


def lapse(r, i, rng):
    r["start"] = int(bool(r["feasible"] and r["start"]))
    r["complete"] *= r["start"]


def projected(rows, fits):
    return dict(
        chosen_forecast={
            k: score(
                [r["realized"] for r in rs],
                np.array([r["expected_yes"] if r["accept"] else r["expected_no"] for r in rs]),
            )
            for k, rs in groups(rows, lambda r: r["arm"]).items()
        }
    )


def curvature(rows, fits):
    b = fits["curved"].get("coefficients", {})
    q = b.get("dose*dose")
    if not q:
        return dict(turning_point=None)
    point = -b["dose"] / (2 * q)
    d = [r["dose"] for r in rows if not r["holdout"]]
    return dict(turning_point=point, maximum=q < 0, within_range=min(d) <= point <= max(d))


State = Literal["dull", "steady", "agitated"]
METHODS = {
    "B02": panel(
        "B02",
        "One contact and next probe on the same day. Reserve later days for testing.",
        dict(
            contact=Label,
            tone=float,
            context=Label,
            wanting=Bit,
            next_wanting=Bit,
            next_tone=float,
            preoccupied=Bit,
            gap=Positive,
        ),
        dict(
            context=binary("next_wanting", "wanting context gap @person"),
            forward=binary("next_wanting", "tone contact wanting context gap tone*wanting tone*gap @person"),
            onset=binary("next_wanting", "tone contact context gap tone*gap @person", subset=(("wanting", 0),)),
            continuation=binary(
                "next_wanting", "tone contact context gap tone*gap @person", subset=(("wanting", 1),)
            ),
            reverse=E("next_tone", "tone contact wanting context gap @person"),
            reverse_baseline=E("next_tone", "tone contact context gap @person"),
            persistence=binary("preoccupied", "wanting tone context @person"),
        ),
        "wanting",
    ),
    "B04": panel(
        "B04",
        "Repeated episodes. Center sensations within each person.",
        dict(sensation=float, prior_distress=float, later_distress=float, practice=Bit, resume=Positive),
        dict(
            initial=E("sensation", "practice @person"),
            fixed_link=E("later_distress", "prior_distress ~sensation @person"),
            varying_link=E("later_distress", "prior_distress ~sensation practice ~sensation*practice @person"),
            functioning=E("resume", "prior_distress ~sensation practice ~sensation*practice @person"),
        ),
        "practice",
    ),
    "B05": panel(
        "B05",
        "Zero baseline intensity denotes absence. Both measurements use the same scale.",
        dict(goodwill=Bit, irritation=Nonnegative, before=Nonnegative, after=Nonnegative, conduct=Bit),
        dict(
            onset=binary("present", "goodwill irritation", subset=(("prior", 0),)),
            change=E("change", "goodwill irritation before", subset=(("prior", 1),)),
            later=binary("conduct", "goodwill irritation"),
        ),
        "goodwill prior",
        lambda r: dict(present=int(r["after"] > 0), prior=int(r["before"] > 0), change=r["after"] - r["before"]),
        demo=lambda r, i, g: r.update(
            before=0 if i % 2 else r["before"], after=0 if g.random() < 0.35 else r["after"]
        ),
    ),
    "B07": panel(
        "B07",
        "An act indicator includes abstentions as zero. Keep purpose and randomized question timing separate.",
        dict(
            intention=float, opportunity=Bit, habit=float, context=Label, early_question=Bit, act=Bit, result=float
        ),
        dict(
            baseline=binary("act", "habit opportunity context"),
            intention=binary("act", "habit opportunity context intention"),
            reactivity=E("act", "early_question"),
            consequence=E("result", "intention context", subset=(("act", 1),)),
        ),
        "early_question act",
    ),
    "B10": panel(
        "B10",
        "One before-action forecast per recipient and one subsequent opportunity.",
        dict(
            three_stage=Bit,
            self_forecast=Prob,
            other_forecast=Prob,
            changed=Bit,
            self_harm=Bit,
            other_harm=Bit,
            benefit_forgone=Bit,
            repair=Bit,
            recurrence=Bit,
        ),
        {
            k: E(k, "three_stage")
            for k in ("self_harm", "other_harm", "benefit_forgone", "changed", "repair", "recurrence")
        },
        "three_stage",
        extra=forecast,
    ),
    "B11": panel(
        "B11",
        "Offer randomized by group. Continuation measured after meetings end.",
        dict(group=Label, offer=Bit, contact=Bit, cross_group=Bit, between=Count, continued=Bit),
        {k: E(k, "offer", cluster="group") for k in ("continued", "contact", "between", "cross_group")},
        "offer",
        extra=lambda rows, fits: dict(groups_by_arm=_clusters(rows, "group", "offer")),
        demo=lambda r, i, g: r.update(group=str(i % 10), offer=int(i % 10 >= 5)),
    ),
    "B13": panel(
        "B13",
        "Classify the same state before and after instruction.",
        dict(initial=State, instruction=Literal["energize", "settle"], following=State),
        dict(
            uniform=multi("following", "initial instruction"),
            tailored=multi("following", "initial instruction initial*instruction"),
        ),
        extra=transitions,
    ),
    "B17": panel(
        "B17",
        "One matched task. Model omissions relative to required steps.",
        dict(
            task=Label,
            prestige=Bit,
            practice=Bit,
            opportunities=Count,
            omitted=Count,
            waste=Nonnegative,
            minutes=Positive,
        ),
        dict(
            omissions=binary("omitted", "practice prestige practice*prestige @person @task", total="opportunities"),
            waste=E("waste", "practice prestige practice*prestige @person @task"),
            time=E("minutes", "practice prestige practice*prestige @person @task"),
        ),
        "practice prestige",
        demo=checks,
    ),
    "B22": panel(
        "B22",
        "Return is voluntary on the subsequent occasion. Reserve support-free episodes for testing.",
        dict(dose=Positive, exertion=Nonnegative, overload=Bit, returned=Bit, prior_cost=Nonnegative, support=Bit),
        dict(
            flat=binary("returned", "prior_cost @person"),
            monotone=binary("returned", "prior_cost dose @person"),
            curved=binary("returned", "prior_cost dose dose*dose @person"),
            cost=E("exertion", "dose dose*dose @person"),
            overload=binary("overload", "dose @person"),
        ),
        "support",
        extra=curvature,
    ),
    "B23": panel(
        "B23",
        "One eligible occasion with recipient consent. Cost is zero when no help is given.",
        dict(request=Bit, capacity=Nonnegative, familiar=Bit, warmth=float, helped=Bit, cost=Nonnegative),
        dict(
            model=binary("helped", "request capacity familiar familiar*request familiar*capacity @person"),
            reported=binary("helped", "request capacity warmth familiar warmth*familiar @person"),
            costly=binary("costly", "request capacity warmth familiar warmth*familiar @person"),
            cost=E("cost", "request capacity warmth familiar warmth*familiar @person"),
        ),
        "familiar request",
        derive=helping,
        demo=lambda r, i, g: r.update(cost=r["cost"] * r["helped"]),
    ),
    "A01": panel(
        "A01",
        "One domain per person-day. Review was assigned the prior evening.",
        dict(domain=Label, review=Bit, opportunities=Count, reported=Count, verified=Count),
        {
            k: binary(k, "review domain review*domain @person", total="opportunities")
            for k in ("reported", "verified")
        },
        "domain review",
        demo=checks,
    ),
    "A02": panel(
        "A02",
        "One risk interval while interrupted. Split at changes in protection. Exposure excludes unavailable time.",
        dict(minutes=Positive, protected=Bit, load=Count, resumed=Bit),
        dict(
            stable=count("resumed", "@person", exposure="minutes"),
            resumption=count("resumed", "protected load @person", exposure="minutes"),
        ),
        "protected",
        extra=lambda rows, f: dict(
            available_minutes=[sum(r["minutes"] for r in rows if r["protected"] == z) for z in range(2)]
        ),
    ),
    "A03": panel(
        "A03",
        "One performance measurement per repetition. Hold out novel tasks after guidance ends.",
        dict(live=Bit, repetitions=Count, demonstrations=Count, feedback=Count, performance=float, novel=Bit),
        dict(
            common=E("performance", "log_practice live @person"),
            differential=E("performance", "log_practice live live*log_practice @person"),
            adjusted=E("performance", "log_practice demonstrations feedback live live*log_practice @person"),
        ),
        "live novel",
        lambda r: dict(log_practice=np.log1p(r["repetitions"])),
        demo=lambda r, i, g: r.update(novel=int(r["holdout"])),
    ),
    "A07": panel(
        "A07",
        "Immediate reply and recurrence after removing the cue are separate outcomes.",
        dict(
            arm=Literal["pause", "goodwill", "distraction"],
            irritation=Nonnegative,
            recalled=Bit,
            reply=Bit,
            recurrence=Bit,
        ),
        {k: E(k, "arm irritation") for k in ("reply", "recurrence", "recalled")},
        "arm",
    ),
    "A08": panel(
        "A08",
        "One reply opportunity. Verification assignment versus matched delay.",
        dict(verify=Bit, pressure=float, reply=Literal["correct", "wrong", "withheld"], corrected=Bit),
        dict(
            responses=multi("reply", "verify pressure verify*pressure"),
            corrections=E("corrected", "verify pressure"),
        ),
        "verify",
        extra=budget,
    ),
    "A09": panel(
        "A09",
        "Measure feasibility before assignment.",
        dict(
            feasible=Bit,
            discomfort=float,
            reminder=Bit,
            start=Bit,
            complete=Bit,
            burden=float,
            later_discomfort=float,
        ),
        dict(
            start=binary("start", "reminder discomfort reminder*discomfort @person", subset=(("feasible", 1),)),
            activity=E("complete", "reminder discomfort @person"),
            relief=E("later_discomfort", "reminder discomfort @person"),
            burden=E("burden", "reminder discomfort @person"),
        ),
        "feasible reminder",
        demo=lapse,
    ),
    "A10": panel(
        "A10",
        "One scheduled day, including skipped diary days, paired with an independent check.",
        dict(format=Bit, verified=Bit, recorded=Bit, review=Bit),
        dict(
            independent=E("verified", "format"),
            diary=E("recorded", "format"),
            detection=binary("recorded", "verified format verified*format @person"),
        ),
        "format verified",
    ),
    "W02": panel(
        "W02",
        "Use only prior repetitions as predictors. Hold out independent actions in a new setting.",
        dict(prompts=Count, independent=Count, support=Bit, enjoyment=float, action=Bit, setting=Label),
        dict(
            total=binary("action", "total support @person"),
            separate=binary("action", "prompts independent support @person"),
            enjoyment=E("enjoyment", "prompts independent support @person"),
        ),
        "support setting",
        lambda r: dict(total=r["prompts"] + r["independent"]),
    ),
    "W03": panel(
        "W03",
        "Use current and previous randomized schedule. Measure same-day interruptions before review.",
        dict(today=Label, previous=Label, reviewed=Bit, disagreements=Count, interruptions=Count),
        dict(
            distributed=count("interruptions", "today previous @person", exposure="disagreements"),
            compliance=E("reviewed", "today previous"),
        ),
        "today previous",
    ),
    "W04": panel(
        "W04",
        "Elicit both forecasts before choice and measure experienced satisfaction later.",
        dict(
            arm=Literal["immediate", "wait", "imagine"],
            appeal=float,
            expected_yes=float,
            expected_no=float,
            accept=Bit,
            realized=float,
            latency=Positive,
        ),
        dict(choice=binary("accept", "appeal advantage"), assigned=E("accept", "arm"), time=E("latency", "arm")),
        "arm",
        lambda r: dict(advantage=r["expected_yes"] - r["expected_no"]),
        extra=projected,
    ),
    "W07": panel(
        "W07",
        "One random time sample within available hours. Include rest and obligations as categories.",
        dict(morning=Bit, available_hours=Positive, plan=Label, actual=Label),
        dict(
            assignment=multi("actual", "morning available_hours morning*available_hours"),
            adherence=E("matched", "morning available_hours"),
        ),
        "morning",
        lambda r: dict(matched=int(r["plan"] == r["actual"])),
    ),
    "W11": panel(
        "W11",
        "One interval including missed entries. Use independent event counts on the same denominator.",
        dict(
            twice=Bit,
            interval=Count,
            day=Count,
            opportunities=Count,
            reported=Count,
            verified=Count,
            missed=Bit,
            burden=Nonnegative,
        ),
        dict(
            recall=binary("reported", "interval day twice @person", total="opportunities", subset=(("missed", 0),)),
            independent=binary("verified", "interval day twice @person", total="opportunities"),
            missed=E("missed", "twice"),
            burden=E("burden", "twice"),
        ),
        "twice",
        demo=checks,
    ),
    "W12": panel(
        "W12",
        "Paired versus separate rehearsal, tested on familiar and novel cues.",
        dict(paired=Bit, familiar=Bit, recall=Bit, latency=Positive, constructive=Bit, anger_duration=Positive),
        {
            k: E(
                k,
                "paired familiar paired*familiar @person",
                "binary" if k in ("constructive", "recall") else "linear",
            )
            for k in ("constructive", "recall", "latency", "anger_duration")
        },
        "paired familiar",
    ),
}


def _clusters(rows, group, assignment):
    result = {}
    for rs in groups(rows, lambda r: r[group]).values():
        require(len({r[assignment] for r in rs}) == 1, "Assignment must be shared within cluster")
        key = str(rs[0][assignment])
        result[key] = result.get(key, 0) + 1
    return result


def bct_effect(rows, fits):
    return dict(
        phase_risks=[
            dict(arm=k, phase=p, **rate([r["action"] for r in rs]))
            for (k, p), rs in groups(rows, lambda r: (r["autonomy"], r["withdrawn"])).items()
        ]
    )


def gates(rows, fits):
    require(all(r["action"] <= r["access"] * r["permission"] for r in rows), "Actions require opportunity")
    return dict(
        factorization=[
            dict(
                skill_training=s,
                barrier_removed=b,
                opportunity=np.mean([r["gate"] for r in rs]),
                conditional=ratio(sum(r["action"] for r in rs), sum(r["gate"] for r in rs)),
                marginal=np.mean([r["action"] for r in rs]),
            )
            for (s, b), rs in groups(rows, lambda r: (r["training"], r["removed"])).items()
        ]
    )


def empathy(rows, fits):
    require(
        all(r["given"] <= r["available"] and (r["opportunity"] or r["given"] == 0) for r in rows),
        "Check endowments and opportunities",
    )
    return dict(
        donation=[
            dict(
                arm=a,
                retest=t,
                mean=np.mean([r["given"] for r in rs]),
                probability=np.mean([r["gave"] for r in rs]),
                donor_mean=ratio(sum(r["given"] for r in rs), sum(r["gave"] for r in rs)),
            )
            for (a, t), rs in groups(rows, lambda r: (r["arm"], r["retest"])).items()
        ]
    )


def calibration(rows, fits):
    from .policies import summary

    return dict(
        reference=0.42 * 0.174 + 0.58 * 0.696,
        cohort=summary([r["enacted"] for r in rows], [r["person"] for r in rows]),
        conditional=[
            dict(
                resisted=v,
                benchmark=(0.696, 0.174)[v],
                **summary([r["enacted"] for r in rs], [r["person"] for r in rs]),
            )
            for v, rs in groups(rows, lambda r: r["resisted"]).items()
        ],
    )


def cohorts(rows, fits):
    require(
        not {r["course"] for r in rows if r["holdout"]} & {r["course"] for r in rows if not r["holdout"]},
        "Hold out complete courses",
    )
    return dict(
        wording={k: rate([r["enacted"] for r in rs]) for k, rs in groups(rows, lambda r: r["version"]).items()}
    )


def availability(rows, fits):
    out = []
    for arm, rs in groups(rows, lambda r: r["arm"]).items():
        require(all(r["completed"] <= r["available"] <= r["eligible"] for r in rs), "Invalid service counts")
        n, a, c = [sum(r[key] for r in rs) for key in ("eligible", "available", "completed")]
        require(n, "Empty population")
        budget = sum(r["cost"] for r in rs)
        out.append(
            dict(
                arm=arm,
                population=n,
                availability=a / n,
                conditional=ratio(c, a),
                expected=n * (a / n) * (ratio(c, a) or 0),
                completions_per_cost=ratio(c, budget),
            )
        )
    return dict(funnel=out)


def stage_check(rows, fits):
    limits = sorted({r["boundary"] for r in rows})
    require(len(limits) == 1, "Specify a common readiness boundary")
    return dict(cutpoint=limits[0], discordant=sum(r["stage"] != r["above"] for r in rows))


METHODS.update(
    {
        "I02": panel(
            "I02",
            "One scheduled window per row. Both permission and access are required.",
            dict(
                training=Bit,
                removed=Bit,
                skill=float,
                access=Bit,
                permission=Bit,
                aim=float,
                impulse=float,
                action=Bit,
            ),
            dict(
                opportunity=E("gate", "training removed training*removed"),
                overall=E("action", "training removed training*removed"),
                response=binary("action", "skill aim impulse", subset=(("gate", 1),)),
            ),
            "training removed",
            lambda r: dict(gate=r["permission"] * r["access"]),
            extra=gates,
            demo=lambda r, i, g: r.update(action=r["action"] * r["permission"] * r["access"]),
        ),
        "I05": panel(
            "I05",
            "One ordered trial pair. Confidence precedes current performance. Hold out later trials.",
            dict(
                trial=Count,
                previous=float,
                prior_confidence=float,
                feedback=float,
                difficulty=float,
                confidence=float,
                performance=float,
            ),
            dict(
                confidence=E("confidence", "prior_confidence previous trial feedback @person"),
                baseline=E("performance", "trial difficulty previous @person"),
                performance=E("performance", "trial difficulty previous confidence @person"),
            ),
        ),
        "I06": panel(
            "I06",
            "Assigned support versus directive contact, during and after withdrawal.",
            dict(autonomy=Bit, withdrawn=Bit, reasons=float, pressure=float, competence=float, action=Bit),
            {
                k: E(k, "autonomy withdrawn autonomy*withdrawn")
                for k in ("action", "reasons", "pressure", "competence")
            },
            "autonomy withdrawn",
            extra=bct_effect,
        ),
        "I07": panel(
            "I07",
            "Use common units for target, prior capacity and actual output.",
            dict(
                goal=Bit,
                target=float,
                prior_capacity=float,
                baseline=float,
                output=float,
                quality=float,
                abandoned=Bit,
            ),
            dict(
                assigned=E("change", "baseline goal"),
                difficulty=E("change", "baseline goal stretch"),
                quality=E("quality", "baseline goal stretch"),
                abandonment=binary("abandoned", "goal stretch"),
            ),
            "goal",
            lambda r: dict(change=r["output"] - r["baseline"], stretch=r["target"] - r["prior_capacity"]),
        ),
        "I08": panel(
            "I08",
            "Feedback assigned after an independent baseline measurement.",
            dict(current=float, target=float, feedback=Bit, checks=Count, later=float, reported=float),
            dict(
                verified=E("change", "gap feedback feedback*gap"),
                claimed=E("claimed", "gap feedback feedback*gap"),
                checks=E("checks", "feedback"),
            ),
            "feedback",
            lambda r: dict(
                change=r["later"] - r["current"],
                claimed=r["reported"] - r["current"],
                gap=r["target"] - r["current"],
            ),
        ),
        "I10": panel(
            "I10",
            "One interval at risk until first response or timeout, including missed cues.",
            dict(plan=Bit, rehearsal=Bit, matched=Bit, interval=Count, recognized=Bit, responded=Bit),
            dict(
                hazard=binary(
                    "responded",
                    "interval plan rehearsal matched plan*rehearsal plan*matched rehearsal*matched plan*rehearsal*matched @person",
                ),
                recognition=E("recognized", "matched rehearsal plan"),
            ),
            "plan rehearsal matched",
        ),
        "I12": panel(
            "I12",
            "Signed deviation is baseline minus the neighborhood reference.",
            dict(
                baseline=Nonnegative,
                reference=Nonnegative,
                weather=float,
                message=Literal["none", "descriptive", "approval"],
                followup=Nonnegative,
            ),
            dict(adjusted=E("followup", "baseline message weather deviation deviation*message")),
            "message above",
            lambda r: dict(deviation=r["baseline"] - r["reference"], above=int(r["baseline"] > r["reference"])),
        ),
        "I14": panel(
            "I14",
            "One eligible population per site. Record total cost in common units.",
            dict(
                eligible=Count,
                available=Count,
                completed=Count,
                travel=Nonnegative,
                fee=Nonnegative,
                hours=Positive,
                slots=Count,
                delivered=Bit,
                arm=Label,
                cost=Positive,
            ),
            dict(
                access=binary("available", "arm travel fee hours slots", total="eligible"),
                take_up=binary("completed", "arm delivered travel fee", total="available"),
            ),
            "arm",
            extra=availability,
            demo=lambda r, i, g: r.update(eligible=12, available=7),
        ),
        "I20": panel(
            "I20",
            "One reported desire per observation in an independent cohort.",
            dict(resisted=Bit, conflict=float, enacted=Bit),
            dict(conditional=E("enacted", "resisted conflict")),
            "resisted",
            extra=calibration,
        ),
        "C05": panel(
            "C05",
            "Common passive endpoint in all assigned arms, including no probes.",
            dict(
                schedule=Literal["passive", "sparse", "dense"],
                logged=Bit,
                sent=Count,
                answered=Count,
                burden=Nonnegative,
            ),
            dict(
                assigned=E("logged", "schedule"),
                burden=E("burden", "schedule"),
                response=binary("answered", "schedule", total="sent"),
            ),
            "schedule",
            demo=lambda r, i, g: r.update(
                sent=0 if r["schedule"] == "passive" else 6,
                answered=0 if r["schedule"] == "passive" else r["answered"],
            ),
        ),
        "C06": panel(
            "C06",
            "One predeclared boundary on the readiness scale and an independent stage declaration.",
            dict(readiness=float, stage=Bit, boundary=float, tailored=Bit, sustained=Bit),
            dict(
                smooth=binary(
                    "sustained",
                    "tailored readiness readiness*readiness tailored*readiness tailored*readiness*readiness",
                ),
                declared=binary("sustained", "tailored stage tailored*stage"),
                boundary=binary("sustained", "tailored above tailored*above"),
            ),
            "tailored stage",
            lambda r: dict(above=int(r["readiness"] >= r["boundary"])),
            extra=stage_check,
            demo=lambda r, i, g: r.update(boundary=0.0),
        ),
        "C11": panel(
            "C11",
            "One scheduled day per student. Hold out entire courses.",
            dict(
                course=Label,
                version=Label,
                day=Count,
                intended=Bit,
                enacted=Bit,
                motivation=float,
                consistency=float,
            ),
            dict(
                intention=binary("intended", "day ~motivation ~consistency version @person"),
                execution=binary("enacted", "day intended ~motivation ~consistency version @person"),
                intended_days=binary(
                    "enacted", "day ~motivation ~consistency version @person", subset=(("intended", 1),)
                ),
            ),
            "version intended",
            extra=cohorts,
            demo=lambda r, i, g: r.update(
                course="later" if r["holdout"] else "earlier", person=str(i % 10 + 10 * int(r["holdout"]))
            ),
        ),
        "P14": panel(
            "P14",
            "Assigned practice, ethics and comparator groups. Retest uses a different recipient.",
            dict(arm=Label, empathy=float, opportunity=Bit, given=Nonnegative, available=Positive, retest=Bit),
            dict(
                mean=E("given", "arm empathy arm*empathy retest arm*retest"),
                probability=binary("gave", "arm empathy arm*empathy retest", subset=(("opportunity", 1),)),
                amount=E("given", "arm empathy arm*empathy retest", subset=(("gave", 1),)),
            ),
            "arm retest",
            lambda r: dict(gave=int(r["given"] > 0)),
            extra=empathy,
            demo=lambda r, i, g: r.update(
                available=10, given=0 if i % 3 == 0 or not r["opportunity"] else r["given"]
            ),
        ),
        "P03": panel(
            "P03",
            "Repeated counts. Reference arm is monitoring alone. Baseline precedes post and optional follow-up.",
            dict(
                monitor=Bit,
                acceptance=Bit,
                period=Literal["baseline", "post", "later"],
                interactions=Count,
                people=Count,
                loneliness=float,
            ),
            {
                k: E(
                    k,
                    "arm period arm*period @person",
                    "negative_binomial" if k != "loneliness" else "linear",
                )
                for k in ("interactions", "people", "loneliness")
            },
            "monitor acceptance period",
            derive=lambda r: dict(
                arm={(1, 0): "0-monitor", (1, 1): "combined", (0, 0): "control", (0, 1): "acceptance"}[
                    r["monitor"], r["acceptance"]
                ]
            ),
            extra=acceptance,
            demo=lambda r, i, g: r.update(
                person=str(i % 20),
                monitor=i % 2,
                acceptance=(i // 2) % 2,
                interactions=int(g.negative_binomial(1, 0.2)),
            ),
        ),
        "A14": panel(
            "A14",
            "One half-hour per household. Train on summer and mark winter as holdout. New interval offsets use zero.",
            dict(
                interval=Label,
                demand=Nonnegative,
                price=float,
                temp=float,
                arm=Bit,
                exposures=Count,
                gap=Nonnegative,
            ),
            {
                k: E("demand", "price temp arm @person @interval " + extra)
                for k, extra in [
                    ("constant", ""),
                    ("decay", "arm*log_exposures"),
                    ("recovery", "arm*log_exposures arm*gap"),
                ]
            },
            "arm holdout",
            lambda r: dict(log_exposures=np.log1p(r["exposures"])),
        ),
    }
)
