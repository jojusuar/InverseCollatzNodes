import matplotlib.pyplot as plt
import numpy as np


def inverse_collatz(n: int) -> set[int]:
    predecessors = {2 * n}
    if n % 6 == 4:
        predecessors.add((n - 1) // 3)
    return predecessors

max_k = 70
seen = set()
current_level = {1}
nodes_count = []

for k in range(max_k + 1):
    nodes_count.append(len(current_level))
    if k == max_k:
        break
    seen.update(current_level)
    next_level = set()
    for node in current_level:
        next_level.update(inverse_collatz(node))
    current_level = next_level - seen

levels = np.arange(len(nodes_count))
log_counts = np.log(nodes_count)

plt.plot(levels, nodes_count, marker="o", markersize=3)
plt.xlabel("Level (k)")
plt.ylabel("Node count")
plt.title("Inverse Collatz tree: nodes per level")
plt.grid(alpha=0.3)
plt.tight_layout()
if plt.get_backend().lower() == "agg":
    plt.savefig("nodes_per_level.png", dpi=150)
    print("Saved plot to nodes_per_level.png")
else:
    plt.show()
    
plt.clf()
plt.plot(levels, log_counts, marker="o", markersize=3)
plt.xlabel("Level (k)")
plt.ylabel("log(Node count)")
plt.title("Inverse Collatz tree: log-nodes per level")
plt.grid(alpha=0.3)
plt.tight_layout()
if plt.get_backend().lower() == "agg":
    plt.savefig("log_nodes_per_level.png", dpi=150)
    print("Saved plot to log_nodes_per_level.png")
else:
    plt.show()

if len(levels) >= 2:
    slope, intercept = np.polyfit(levels, log_counts, 1)
    print(f"Least squares fit: ln(N(k)) = {slope:.6f} k {intercept:+.6f}")
    print(f"Estimated node count: N(k) ≈ e^({slope:.6f} k {intercept:+.6f})")
    print(f"Growth factor per level: {np.exp(slope):.6f}")
    total = np.sum((log_counts - log_counts.mean()) ** 2)
    if total > 0:
        residuals = log_counts - (slope * levels + intercept)
        print(f"R² (log scale): {1 - np.sum(residuals**2) / total:.6f}")

    curve_levels = np.linspace(levels[0], levels[-1], 500)
    predicted_counts = np.exp(slope * curve_levels + intercept)

    plt.clf()
    plt.plot(levels, nodes_count, "o", markersize=4, label="Observed", zorder=3)
    fit_label = rf"Exponential fit $N(k) = e^{{{slope:.6f}k{intercept:+.6f}}}$"
    plt.plot(curve_levels, predicted_counts, color="tab:orange", label=fit_label)
    plt.xlabel("Level (k)")
    plt.ylabel("Node count")
    plt.title("Inverse Collatz tree: observed and predicted node counts")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if plt.get_backend().lower() == "agg":
        plt.savefig("observed_vs_predicted.png", dpi=150)
        print("Saved plot to observed_vs_predicted.png")
    else:
        plt.show()
