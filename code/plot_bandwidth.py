"""Draw the bandwidth/quality distinction from computed LP and Bellman records."""
import matplotlib.pyplot as plt
import plot_results as style

def main():
    style.LANGUAGES = ["en","zh"]
    style.ZH_LABELS.update({
        "Efficiency attainable under a link cap":"通信容量限制下的最高效率",
        "Required capacity by service target":"不同服务要求的最低容量",
        "Allowed messages per task":"允许的每题平均消息数",
        "Minimum messages per task":"每题最少平均消息数",
        "Efficiency parity":"追平效率", "Service parity":"追平服务",
        "Only hard quality":"仅约束难题质量",
        "Optimized generalist":"最优大模型",
    })
    fig,(a,b)=plt.subplots(1,2,figsize=(7.5,3.05),layout="constrained")
    style.panel(a, "Efficiency attainable under a link cap")
    rows=style.read_csv("bandwidth_frontier")
    for price,color in ((.15,style.TEAL),(.85,style.NAVY)):
        branch=sorted((row for row in rows if float(row["price"])==price),key=lambda row:float(row["cap"]))
        a.plot([float(r["cap"]) for r in branch],[float(r["ratio"]) for r in branch],
               color=color,label=rf"$\lambda={price:.2f}$")
    large=float(next(r["ratio"] for r in style.read_csv("oracle_grid") if r["system"]=="large"))
    a.axhline(large,color=style.ORANGE,ls="--",label="Optimized generalist")
    a.set(xlabel="Allowed messages per task",ylabel="Success / total cost",xlim=(0,1))
    a.legend(fontsize=7.8)
    style.panel(b,"Required capacity by service target")
    for contract,label,color,marker in (("efficiency","Efficiency parity",style.NAVY,"o"),
                                        ("hard","Only hard quality",style.GRAY,"+"),
                                        ("matched","Service parity",style.TEAL,"s")):
        branch=[r for r in style.read_csv("bandwidth_thresholds") if r["contract"]==contract
                and float(r["strength"])==.9 and r["feasible"]=="1"]
        b.plot([float(r["price"]) for r in branch],[float(r["min_messages"]) for r in branch],
               color=color,marker=marker,ms=3.3,label=label)
    b.set(xlabel=r"Communication price $\lambda$",ylabel="Minimum messages per task",ylim=(0,.8))
    b.legend(fontsize=7.8)
    style.save(fig,"bandwidth")

if __name__=="__main__":
    main()
