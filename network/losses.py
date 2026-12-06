"""Compare historical drug targets with networks having identical vertex degrees."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

DATA = Path(__file__).resolve().parent / "data"
SERIES = {"Primary": 200, "Long chain": 40, "Index exclusion": 200, "Index and graph exclusion": 200}


def table(name):
    return pd.read_csv(DATA / (name + ".csv"), float_precision="round_trip")


def save(output, name, records):
    pd.DataFrame(records).to_csv(output / (name + ".csv"), index=False)


def weights(quarters, seed):
    """Resample quarters and then assessments inside each sampled quarter."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(quarters == q) for q in sorted(set(quarters))]
    result = np.zeros((2000, len(quarters)), dtype=int)
    for b in range(len(result)):
        chosen = rng.integers(0, len(groups), len(groups))
        selected = np.concatenate([rng.choice(groups[j], len(groups[j]), replace=True) for j in chosen])
        result[b] = np.bincount(selected, minlength=len(quarters))
    return result


def concordance(y, scores):
    positives = y == 1
    n = positives.sum()
    return (rankdata(scores)[positives].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def pairScores(scores, positive):
    differences = scores[..., positive, None] - scores[..., None, ~positive]
    return (differences > 0).astype(float) + 0.5 * (differences == 0)


def contrast(name, frame, draws, groups):
    intervals = weights(frame["Quarter end"].to_numpy(), 918320)
    records = []
    for group, mask in groups.items():
        y = frame["Monthly recommendation"].to_numpy()[mask]
        p = frame["Observed probability"].to_numpy()[mask]
        random = draws[mask].T
        positive = y == 1
        selected = intervals[:, mask]
        den = selected.sum(axis=1)
        counts = selected[:, positive].sum(axis=1) * selected[:, ~positive].sum(axis=1)
        win = pairScores(p, positive) - pairScores(random, positive).mean(axis=0)
        sampleAuc = np.einsum("bi,ij,bj->b", selected[:, positive], win, selected[:, ~positive], optimize=True)
        sampleAuc = sampleAuc[counts > 0] / counts[counts > 0]
        individual = (p - y) ** 2 - ((random - y) ** 2).mean(axis=0)
        sampleLoss = (selected[den > 0] @ individual) / den[den > 0]
        measures = [
            ("AUROC", concordance(y, p), np.array([concordance(y, v) for v in random]), sampleAuc),
            ("Brier", np.mean((p - y) ** 2), ((random - y) ** 2).mean(axis=1), sampleLoss)
        ]
        for metric, observed, null, sample in measures:
            difference = observed - null
            low, high = np.quantile(sample, [0.025,0.975])
            records.append({"Analysis":name,"Coverage":group,"Measure":metric,"Assessments":len(y),
                            "Recommendations":int(y.sum()),"Observed":observed,"Mean rewired":null.mean(),
                            "Observed minus rewired":difference.mean(),"Lower bound":low,"Upper bound":high,
                            "Observed better":int(np.sum(difference > 0 if metric == "AUROC" else difference < 0)),
                            "Equal":int(np.sum(difference == 0)),"Rewirings":len(null),
                            "Rewiring lower quantile":np.quantile(null,0.025),"Rewiring upper quantile":np.quantile(null,0.975),
                            "Valid bootstrap samples":len(sample)})
    return records


def analyze(output):
    ledger = table("Reference scores").set_index("EPITT")["Additional outcome"]
    comparison, assessment, strata, rescored = [], [], [], []
    quarters, replications = [], []
    for name, repetitions in SERIES.items():
        frame = table(name)
        f = frame["Log reports for target neighbours"].to_numpy()
        direct = frame["Direct target"].to_numpy() == 1
        allRows = np.ones(len(frame), dtype=bool)
        columns = ["Rewiring " + str(i) for i in range(1, repetitions + 1)]
        draws = frame[columns].to_numpy()
        assert np.isfinite(draws).all() and ((draws >= 0) & (draws <= 1)).all()
        masks = {"All":allRows, "Direct target":direct, "Same event neighbour":np.isfinite(f)}
        comparison.extend(contrast(name, frame, draws, masks))
        if name not in ("Primary","Long chain"):
            continue
        frame = frame.sort_values("EPITT").reset_index(drop=True)
        draws = frame[columns].to_numpy()
        real = frame["Observed probability"].to_numpy()
        y = frame["Monthly recommendation"].to_numpy()
        nullMean = draws.mean(axis=1)
        loss = (real-y)**2
        differences = (draws-y[:,None])**2-loss[:,None]
        gains = differences.mean(axis=1)
        variance = draws.var(axis=1)
        fixedGain = (y - nullMean)**2 - (y - real)**2
        assert np.max(np.abs(gains - variance - fixedGain)) < 1e-13
        details = pd.DataFrame({"Analysis":name, "EPITT":frame.EPITT, "Quarter end":frame["Quarter end"],
                                "Monthly recommendation":y, "Observed probability":real,"Mean rewired probability":nullMean,
                                "Brier gain":gains,"Rewiring variance":variance,"Gain against averaged probabilities":fixedGain,
                                "Observed loss":loss,"Mean rewired loss":((draws-y[:,None])**2).mean(axis=1),
                                "Rewirings with greater loss":(differences>1e-14).sum(axis=1),
                                "Rewirings with equal loss":(abs(differences)<=1e-14).sum(axis=1)})
        assessment.extend(details.to_dict("records"))
        direct = frame["Direct target"].to_numpy() == 1
        peer = frame["Log reports for target neighbours"].to_numpy()
        wider = frame.EPITT.map(ledger).to_numpy()
        masks = {"All":allRows,"Monthly recommendation":y==1,"No monthly recommendation":y==0,
                 "Direct target":direct,"No direct target":~direct,"Same event neighbour":np.isfinite(peer),
                 "Positive neighbour reports":peer>0,"Zero neighbour reports":peer==0,
                 "Direct target without measured neighbour":direct & ~np.isfinite(peer),
                 "Additional documented revision":wider=="Documented","Targeted review inconclusive":wider=="Inconclusive",
                 "Outside targeted review":wider=="Outside targeted review"}
        for subset in ("Direct target","Same event neighbour","Positive neighbour reports"):
            mask=masks[subset]
            for endpoint, selected in [("monthly recommendation",y==1),("no monthly recommendation",y==0)]:
                masks[subset + " with " + endpoint] = mask & selected
        samples = weights(frame["Quarter end"].to_numpy(), 20261204)
        for label, m in masks.items():
            w = samples[:,m]; den = w.sum(axis=1); valid = den > 0
            lo,hi = np.quantile((w[valid] @ gains[m]) / den[valid], [0.025,0.975])
            lowerTotal,upperTotal = np.quantile((w @ gains[m])/samples.sum(axis=1),[0.025,0.975])
            for i,mean in enumerate(differences[m].mean(axis=0),1):
                replications.append({"Analysis":name,"Group":label,"Rewiring":i,"Assessments":int(m.sum()),"Mean Brier gain":mean})
            for q in sorted(frame["Quarter end"].unique()):
                inside=frame["Quarter end"].to_numpy()==q
                for selection, mask in [("Quarter",m & inside),("Other quarters",m & ~inside)]:
                    if mask.any():
                        quarters.append({"Analysis":name,"Group":label,"Quarter end":q,"Selection":selection,
                                         "Assessments":int(mask.sum()),"Monthly recommendations":int(y[mask].sum()),
                                         "Mean Brier gain":gains[mask].mean(),"Mean rewiring variance":variance[mask].mean(),
                                         "Gain against averaged probabilities":fixedGain[mask].mean()})
            strata.append({"Analysis":name,"Group":label,"Assessments":int(m.sum()),"Monthly recommendations":int(y[m].sum()),
                           "Mean Brier gain":gains[m].mean(),"Lower bound":lo,"Upper bound":hi,
                           "Contribution to overall gain":gains[m].sum()/len(y),"Share of net gain":gains[m].sum()/gains.sum(),
                           "Mean probability difference":(real[m]-nullMean[m]).mean(),"Mean rewiring variance":variance[m].mean(),
                           "Gain against averaged probabilities":fixedGain[m].mean(),
                           "Contribution lower bound":lowerTotal,"Contribution upper bound":upperTotal,
                           "Assessments with lower loss":int(sum(gains[m]>1e-14)),"Assessments with equal loss":int(sum(abs(gains[m])<=1e-14)),
                           "Assessments with higher probability":int(sum(real[m]-nullMean[m]>1e-14))})
        documented = wider == "Documented"
        for label,m in [("Additional documented revisions",documented),("All documented revisions",documented | (y==1))]:
            newGain=((draws[m]-1)**2).mean(axis=1)-(real[m]-1)**2
            rescored.append({"Analysis":name,"Group":label,"Assessments":int(m.sum()),
                             "Mean gain with monthly labels":gains[m].mean(),"Mean gain with documented revision labels":newGain.mean()})
    save(output,"Quarterly Brier contributions",quarters)
    save(output,"Rewiring Brier contributions",replications)
    save(output,"Network comparisons",comparison)
    save(output,"Assessment losses",assessment)
    save(output,"Brier contributions",strata)
    save(output,"Confirmed outcome scores",rescored)
    return {r["EPITT"]:r["Brier gain"] for r in assessment if r["Analysis"]=="Primary"}
