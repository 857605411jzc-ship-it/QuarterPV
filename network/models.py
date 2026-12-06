"""Refit the two quarterly logistic models and measure the effect of training range limits."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from losses import table, save

PEER = "Log reports for target neighbours"


def design(training, test, terms):
    """Use medians and population standard deviations from eligible training rows."""
    trainColumns, testColumns, metadata = [], [], []
    for row in terms.to_dict("records"):
        name = row["Predictor"]
        values = training[name].to_numpy(dtype=float)
        held = test[name].to_numpy(dtype=float)
        median = np.nanmedian(values)
        indicator = bool(row["Missing indicator"])
        if indicator:
            values, held = np.isnan(values).astype(float), np.isnan(held).astype(float)
        else:
            values, held = np.where(np.isnan(values),median,values), np.where(np.isnan(held),median,held)
        center, spread = values.mean(), values.std()
        if not np.isfinite(spread) or spread <= 1e-12:
            raise ValueError("An included predictor has no training variation.")
        trainColumns.append((values-center)/spread)
        testColumns.append((held-center)/spread)
        metadata.append({"Predictor":name,"Missing indicator":int(indicator),"Training median":median,
                         "Training mean":center,"Training standard deviation":spread})
    return np.column_stack(trainColumns), np.column_stack(testColumns), metadata


def ridge(features, outcomes):
    x = np.column_stack([np.ones(len(features)),features])
    def objective(coefficients):
        logits = x @ coefficients
        slope = coefficients[1:]
        loss = np.logaddexp(0,logits).sum() - outcomes @ logits + 0.5 * (slope @ slope)
        gradient = x.T @ (expit(logits)-outcomes)
        gradient[1:] += slope
        return loss,gradient
    start = np.zeros(x.shape[1])
    frequency = outcomes.mean()
    start[0] = np.log(frequency/(1-frequency))
    fit = minimize(objective,start,jac=True,method="L-BFGS-B",
                   options={"maxiter":2000,"ftol":1e-12,"gtol":1e-8})
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def ranks(probabilities, order):
    index = np.lexsort((order,-probabilities))
    positions = np.empty(len(order),dtype=int)
    positions[index] = np.arange(1,len(order)+1)
    return positions


def topFive(probabilities, outcomes, positions):
    slots = min(5,len(probabilities))
    cutoff = np.partition(probabilities,len(probabilities)-slots)[len(probabilities)-slots]
    above, tied = probabilities>cutoff, probabilities==cutoff
    selection = above.astype(float)+tied*((slots-above.sum())/tied.sum())
    return {"Assessments":len(outcomes),"Monthly recommendations":sum(outcomes),"Places":slots,
            "Brier":np.mean((probabilities-outcomes)**2),"Recommendations selected":sum(outcomes[positions<=slots]),
            "Recommendations selected with shared ties":outcomes@selection}


def fitModels(output):
    cohort = table("Model inputs")
    terms = table("Model terms")
    reference = table("Reference scores")
    coefficients, components, support, ranking, performance = [], [], [], [], []
    for quarter, part in reference.groupby("Quarter end"):
        test = part.merge(cohort,on=["EPITT","Quarter end","Monthly recommendation"],validate="one_to_one")
        train = cohort[cohort["Follow up ends"]<=quarter]
        assert (train["Quarter end"]<quarter).all() and (test["Follow up ends"]>quarter).all()
        values = test[PEER].to_numpy()
        measured = train[PEER].dropna()
        bounded = np.clip(values,measured.min(),measured.max()) if len(measured) else values.copy()
        change = np.zeros(len(part))
        logits = {}
        for model, original in [("M2","Parent probability"),("M3","Observed probability")]:
            selected = terms[(terms["Model"]==model)&(terms["Quarter end"]==quarter)]
            actual = selected["Fitted model"].unique().item()
            features, held, columns = design(train,test,selected)
            beta = ridge(features,train["Monthly recommendation"].to_numpy(dtype=float))
            assert len(beta)==len(columns)+1
            matrix = np.column_stack([np.ones(len(held)),held])*beta
            logits[model] = matrix.sum(axis=1)
            delta = abs(expit(logits[model])-test[original].to_numpy())
            assert delta.max()<2e-5
            columns = [{"Predictor":"Intercept","Missing indicator":0},*columns]
            for j,meta in enumerate(columns):
                coefficients.append({"Quarter end":quarter,"Model":model,"Fitted model":actual,"Coefficient":beta[j],**meta})
                if model=="M3" and meta["Predictor"]==PEER and not meta["Missing indicator"]:
                    slope = beta[j]/meta["Training standard deviation"]
                    change = np.nan_to_num(bounded-values,nan=0)*slope
                for i,epitt in enumerate(test.EPITT):
                    components.append({"Quarter end":quarter,"EPITT":epitt,"Model":model,"Predictor":meta["Predictor"],
                                       "Missing indicator":meta["Missing indicator"],"Log odds contribution":matrix[i,j]})
            support.append({"Quarter end":quarter,"Model":model,"Fitted model":actual,"Training assessments":len(train),
                            "Test assessments":len(part),"Measured in training":len(measured),"Training minimum":measured.min(),
                            "Training maximum":measured.max(),"Measured in test":sum(np.isfinite(values)),
                            "Test values outside training range":sum(np.isfinite(values)&(values!=bounded)),
                            "Largest absolute probability difference":max(delta)})
        observed = test["Observed probability"].to_numpy()
        parent = test["Parent probability"].to_numpy()
        boundedScores = np.where(change!=0,expit(logits["M3"]+change),observed)
        order = test["Tie order"].to_numpy()
        outcomes = test["Monthly recommendation"].to_numpy()
        rankParent,rankObserved,rankBounded = [ranks(ps,order) for ps in (parent,observed,boundedScores)]
        for label,ps,rk in [("M2",parent,rankParent),("M3",observed,rankObserved),("M3 with training range limit",boundedScores,rankBounded)]:
            performance.append({"Quarter end":quarter,"Model":label,**topFive(ps,outcomes,rk)})
        for i,epitt in enumerate(test.EPITT):
            ranking.append({"Quarter end":quarter,"EPITT":epitt,"Monthly recommendation":outcomes[i],
                            "M2 probability":parent[i],"M3 probability":observed[i],"Range limited probability":boundedScores[i],
                            "M2 rank":rankParent[i],"M3 rank":rankObserved[i],"Range limited rank":rankBounded[i],
                            "Peer value":values[i],"Range limited peer value":bounded[i],"Change in log odds from range limit":change[i]})
    totals=[]
    for model, frame in pd.DataFrame(performance).groupby("Model"):
        counts = ["Assessments","Monthly recommendations","Places","Recommendations selected","Recommendations selected with shared ties"]
        totals.append({"Quarter end":"All quarters","Model":model,"Brier":np.average(frame["Brier"],weights=frame["Assessments"]),
                       **{k:frame[k].sum() for k in counts}})
    save(output,"Quarterly coefficients",coefficients)
    detail=pd.DataFrame(components)
    detail=detail.pivot(index=["Quarter end","EPITT","Predictor","Missing indicator"],columns="Model",values="Log odds contribution").fillna(0).reset_index()
    detail["Change in log odds"]=detail["M3"]-detail["M2"]
    save(output,"Predictor contributions",detail)
    save(output,"Training ranges",support)
    save(output,"Quarterly ranks",ranking)
    save(output,"Quarterly selection",performance+totals)
