"""Typeset paired language tables directly from archived scenario and seed summaries."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "results" / (name + ".csv")).open() as inp:
        return list(csv.DictReader(inp))


def emit(directory, tag, body):
    (directory / (tag + ".tex")).write_text("\n".join(" & ".join(row) + r" \\" for row in body) + "\n")


def main():
    out = ROOT / "report" / "generated"
    out.mkdir(exist_ok=True)
    snapshot = read("oracle_grid")
    named = {"network":r"\bi{Network}{协作网络}", "locked":r"\bi{Locked}{锁定专家}",
             "A":"A", "B":"B", "large":r"\bi{Large}{大模型}"}
    metrics = ["ratio","success","hard_success","compute","messages","cost"]
    emit(out,"architecture",[[named[r["system"]], *[f'{float(r[k]):.4f}' for k in metrics]] for r in snapshot
                            if float(r["strength"]) == .9 and float(r["price"]) == .15])
    capacity = {(float(r["price"]),r["contract"]):r for r in read("bandwidth_thresholds")
                if float(r["strength"]) == .9}
    rows = []
    for price in (0., .15, .60, .75, .85, .87, .90):
        vals = [capacity[price,k]["min_messages"] for k in ("efficiency","hard","overall","matched")]
        rows.append([f"{price:.2f}", *[f"{float(v):.5f}" if v else "---" for v in vals]])
    emit(out, "bandwidth", rows)
    costs = {(float(r["large_call_cost"]), float(r["strength"])):r for r in read("cost_sensitivity")}
    cost_rows = []
    for c in (.54,.63,.72,.81,.9):
        row = [f"{c:.2f}"]
        for z in (.5,.7,.9,1.):
            case = costs[c,z]
            row.append(f'{float(case["optimal_signed_cutoff"]):.4f}' if case["boundary_type"]=="finite"
                       else r"\bi{none}{无}")
        cost_rows.append(row)
    emit(out, "cost_grid", cost_rows)
    pilots = read("online_pilot")
    pilot_rows = []
    for beta in (.1,.6,1.2):
        for step in (1,10,50):
            pair = []
            for method in ("SC-WNPG","COLD"):
                measurements = [float(r["cumulative_ratio"]) for r in pilots if r["method"]==method
                                and float(r["beta"])==beta and float(r["step_size"])==step]
                assert len(measurements)==4
                pair.append(f"{sum(measurements)/4:.5f}")
            pilot_rows.append([f"{beta:.1f}",str(step),*pair])
    emit(out,"pilot_grid",pilot_rows)
    online = {(r["scenario"],r["method"],r["metric"]):r for r in read("online_summary")
              if r["episodes"] == "8000"}
    rows = []
    for sc,label in [("balanced",r"\bi{Default}{默认}"),("rare_hard",r"\bi{Rare hard}{难题稀少}")]:
        for m in ("SC-WNPG","COLD","SC-local","SC-no-price"):
            vals = [online[sc,m,metric] for metric in ("cumulative_ratio","final_ratio","hard_success")]
            rows.append([label,m,*[f'${float(v["mean"]):.4f}\\pm{float(v["ci95_halfwidth"]):.4f}$' for v in vals]])
    emit(out,"online",rows)


if __name__ == "__main__":
    main()
