import {number} from "./plot.js";

// Keep the desk and the standalone experiment on the same decision evidence.
export function causalEvidence(result,write,detail) {
  const choice=result.worlds?.decision, study=result.design;
  if (result.worlds && !choice && study?.conflict)
    write("p","Conflicting observations prevent an action recommendation.");
  if(choice) {
    write("h3","Choosing an action · "+result.worlds.basis);
    write("p",result.worlds.outcome);
    const labels=actions=>actions.map(id=>id.replaceAll("_"," ")).join(", ");
    write("p",choice.robust.length ?
      "Best or tied in every remaining world · "+labels(choice.robust) :
      "Smallest worst-case regret · "+labels(choice.minimax_regret));
    if(choice.best_expected) {
      if(new Set(Object.values(study.prior)).size===1)
        write("p","The model starts with equal weight on each world.");
      write("p","Highest expected chance of success · "+labels(choice.best_expected));
      if(choice.next_test) {
        const probe=study.tests[choice.next_test];
        const gain=choice.ranking.find(r=>r.test===choice.next_test);
        write("p","Most decision value per cost · "+labels([probe.readout])+" · "+
          number(100*gain.value)+" percentage points of expected improvement for "+probe.cost+" "+study.cost_unit);
        write("p","After success, choose "+labels(gain.best_if_1)+". After failure, choose "+labels(gain.best_if_0)+".");
      } else write("p","No remaining single test improves the expected choice.");
    }
    if(choice.sensitivity) {
      write("h3","What could change the choice?");
      const rate=t=>"success rate for "+labels([t.assumption])+" on other occasions "+
        (t.direction==="below"?"falls below ":"rises above ")+number(100*t.boundary)+"%";
      for(const [action,check] of Object.entries(choice.sensitivity)) {
        const first=check.robustness[0], average=check.expected?.[0];
        if(first) write("p",labels([action])+" loses to "+labels([first.rival])+
          (first.assumption ? " in one scenario if the "+rate(first)+"." : " in an existing world."));
        if(average) write("p",labels([average.rival])+" beats "+labels([action])+
          " on average if the mean "+rate(average)+", holding world weights fixed.");
      }
      const top=choice.assumption_values?.[0];
      if(top?.value>0) write("p","Most valuable rates to learn · "+
        labels(choice.assumption_values.filter(v=>v.value===top.value).map(v=>v.assumption))+
        " · "+number(100*top.value)+" percentage points each");
      else if(top) write("p","Learning any one rate exactly has zero decision value within these worlds.");
    }
    detail("Regret and value of information",choice);
  }
}
