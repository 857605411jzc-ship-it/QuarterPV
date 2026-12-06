"""Allocate observed gains across historical protein and pathway memberships."""
from collections import defaultdict
import math
import re
import numpy as np
from losses import table, save


def memberships():
    proteins=table("Protein records")
    families={}
    for _, row in proteins.iterrows():
        text=" ".join(str(row["Family statement"]).split())
        match=re.match(r"Belongs to the (.+?)\.",text)
        families[row["UniProt"]]=[match[1] if match else "No archived family"]
    groups={r["UniProt"]:[r["Target group"]] for _,r in table("Target groups").iterrows()}
    single={p:[p] for p in groups}
    paths=table("Pathway membership")
    def subset(field):
        return paths.loc[paths[field]==1].groupby("UniProt")["Pathway"].apply(lambda x:sorted(set(x))).to_dict()
    return {"Target group":groups,"Protein family":families,"Protein":single,"Top level pathway":subset("Top level"),
            "Direct reaction parent":subset("Direct reaction parent")}


def proteinWeights(file):
    rows=table(file)
    if file=="Direct protein weights":
        assert not rows.duplicated(["EPITT","UniProt"]).any()
        masses=1/rows.groupby("EPITT")["UniProt"].transform("count")
    else:
        pair=["EPITT","Neighbour"]
        assert not rows.duplicated(pair+["UniProt"]).any()
        count=rows.groupby(pair)["UniProt"].transform("count")
        np.testing.assert_array_equal(count,rows["Shared targets"])
        numerator=rows["Target overlap"]*np.log1p(rows["Recent reports"])
        np.testing.assert_allclose(numerator,rows["Weighted log reports"],atol=1e-14,rtol=0)
        mass=numerator/count
        masses=mass/mass.groupby(rows["EPITT"]).transform("sum")
    np.testing.assert_allclose(masses,rows["Weight"],rtol=0,atol=1e-14)
    rows["Weight"]=masses
    sums=rows.groupby("EPITT")["Weight"].sum()
    np.testing.assert_allclose(sums,1.0,rtol=0,atol=1e-14)
    return rows.groupby(["EPITT","UniProt"])["Weight"].sum()


def allocate(output, gains):
    levels=memberships()
    outcomes=table("Primary").set_index("EPITT")["Monthly recommendation"].to_dict()
    labels=table("Pathway labels").set_index("Pathway")["Display name"].fillna("").to_dict()
    summaries=[]; assigned=[]; balances=[]
    for name,file in [("Direct targets","Direct protein weights"),("Positive neighbour reports","Shared protein weights")]:
        weights=proteinWeights(file)
        ids=set(weights.index.get_level_values("EPITT"))
        for level, membership in levels.items():
            groups=defaultdict(lambda:defaultdict(float))
            for (epitt, protein),w in weights.items():
                members=membership.get(protein,["Unmapped"])
                for m in members:
                    groups[m][epitt]+=w/len(members)
            total=0.0
            for key, entries in sorted(groups.items()):
                values=[w*gains[epitt] for epitt,w in entries.items()]
                amount=math.fsum(values);total+=amount
                summaries.append({"Coverage":name,"Classification":level,"Identifier":key,
                                  "Display name":labels.get(key,key),"Assessments":len(entries),
                                  "Monthly recommendations":sum(outcomes[k] for k in entries),
                                  "Effective assessment count":sum(entries.values()),"Allocated Brier gain":amount,
                                  "Gain per assessment in subset":amount/len(ids),
                                  "Gain on monthly recommendations":sum(w*gains[k] for k,w in entries.items() if outcomes[k]),
                                  "Gain on other assessments":sum(w*gains[k] for k,w in entries.items() if not outcomes[k]),
                                  "Sum of losses in performance":sum(v for v in values if v<0),"Largest assessment gain":max(values)})
                for k,w in sorted(entries.items()):
                    assigned.append({"Coverage":name,"Classification":level,"Identifier":key,"EPITT":k,"Fraction":w,"Allocated Brier gain":w*gains[k]})
            expected=sum(gains[k] for k in ids)
            assert math.isclose(total,expected,abs_tol=1e-12)
            balances.append({"Coverage":name,"Classification":level,"Assessments":len(ids),"Expected Brier gain":expected,
                             "Allocated Brier gain":total,"Absolute difference":abs(total-expected)})
    save(output,"Pathway allocation totals",balances)
    save(output,"Pathway contributions",summaries)
    save(output,"Assessment pathway contributions",assigned)
