import pandas as pd, numpy as np
from run_pilot import main
out=[]
for s in range(5):
    df,_=main(28,120,250,seed=s); df["seed"]=s; out.append(df)
    pd.concat(out).to_csv("results_pilot_jan2024_5seeds.csv")
r=pd.concat(out); r.index.name="method"
g=r.groupby(level=0)[["objective_usd_per_day","cost_usd_per_day","co2_kg_per_day","sla_violation_pct"]]
print(g.mean().round(2).to_string()); print(g.std().round(2).to_string())
piv=r.reset_index().pivot(index="seed",columns="method",values="objective_usd_per_day")
for b in ["LP (point forecast)","Greedy carbon"]:
    print(b,"MO-CDE better in",int((piv["MO-CDE (ours)"]<piv[b]).sum()),"/5")
