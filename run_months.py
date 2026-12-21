import sys, pandas as pd
from run_pilot import main
start=sys.argv[1]; out=[]
for s in range(5):
    df,_=main(28,120,250,seed=s,start=start); df["seed"]=s; out.append(df)
r=pd.concat(out); r.index.name="method"; r.to_csv(f"results_{start[:7]}_5seeds.csv")
g=r.groupby(level=0)[["objective_usd_per_day","cost_usd_per_day","co2_kg_per_day","sla_violation_pct"]]
print(start); print(g.mean().round(2).to_string()); print("MO-CDE sd", g.std().round(2).loc["MO-CDE (ours)"].to_dict())
