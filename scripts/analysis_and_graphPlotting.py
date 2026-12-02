# ======================= Importing libraries ======================= 
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# ======================= PATHS =======================
DIR_BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # Here I use it two time to get in the top directory
DIR_CSV=os.path.join(DIR_BASE,"results","csv")
DIR_FIGURES=os.path.join(DIR_BASE,"results","plots")

# I check the existing presence of these directories
os.makedirs(DIR_CSV, exist_ok=True)
os.makedirs(DIR_FIGURES, exist_ok=True)

# Assignign the paths where I get the data & creating the summary path of data
CSV_SINGLE=os.path.join(DIR_CSV,"benchmark_single_results.csv")
CSV_MULTI=os.path.join(DIR_CSV,"benchmark_multi_results.csv")
CSV_SUMMARY=os.path.join(DIR_CSV,"summary_results.csv")

# Assignign the paths where I get the data & creating the summary path of data
PLOT_SPEEDUP=os.path.join(DIR_FIGURES,"plot_speedup.png")
PLOT_COST=os.path.join(DIR_FIGURES,"plot_cost.png")
PLOT_WEAK=os.path.join(DIR_FIGURES,"plot_weak_scaling.png")
PLOT_STRONG=os.path.join(DIR_FIGURES,"plot_strong_scaling.png")
PLOT_EFF=os.path.join(DIR_FIGURES,"plot_efficiency.png")
PLOT_BANDWIDTH=os.path.join(DIR_FIGURES,"plot_bandwidth.png")
PLOT_ROOFLINE=os.path.join(DIR_FIGURES,"plot_roofline.png")

# ======================= Plot Specification =================================
plt.rcParams.update({
	"figure.figsize": (10, 5.625),  # To give 16:9 aspect ratio
	"figure.dpi": 300,
	"savefig.dpi": 300,
	"savefig.bbox": "tight",
	"font.size": 11,
	"axes.titlesize": 13,
	"axes.titleweight": "bold",
	"axes.labelsize": 11,
	"legend.fontsize": 9.5,
	"axes.grid": True,
	"grid.alpha": 0.3,
	"grid.linestyle": "--",
})

# Setting the same graph style
GRAPH_STYLE = {
	("single", "openmp"): {"label": "OpenMP (1 node)", "color": "#1f77b4", "marker": "o", "ls": "-"},
	("single", "mpi"):    {"label": "MPI intra-node (1 node)", "color": "#2ca02c", "marker": "s", "ls": "-"},
	("multi",  "mpi"):    {"label": "MPI inter-node (2 nodes)", "color": "#d62728", "marker": "^", "ls": "--"},
}

# ======================= Functions =================================
def suffix(base_path, extension):
	"""
	It insert the specifical case of execution before the .png suffix, like:
	plot_speedup_2048.png -> We refer as the case of the execution of the speedup of N=2048 (N.B. it can be appliyed to other graph cases)
	"""
	return f"{os.path.splitext(base_path)[0]}_{extension}{os.path.splitext(base_path)[1]}"
	
def load_data():
	"""
	It load the dataframe from the 2 CSV file and append from which file they are from and return dataframe with the label of the original source file (also it check the existence of csv     file   
	"""
	df=[]
	if os.path.exists(CSV_SINGLE):
		df.append(pd.read_csv(CSV_SINGLE).assign(node_cfg="single"))
	else:
		raise FileNotFoundError(f"[!] {CSV_SINGLE} non trovato in results/csv/.")
	if os.path.exists(CSV_MULTI):
		df.append(pd.read_csv(CSV_MULTI).assign(node_cfg="multi"))
	else:
		raise FileNotFoundError(f"[!] {CSV_MULTI} non trovato in results/csv/.")
	
	# I attach the two tables together
	df=pd.concat(df,ignore_index=True)
	return df  
		
def amdahl_law(N,P):
	return 1.0/((1.0-P)+P/N)
	
def compute_metrics(df):
	records=[]
	group=df.groupby(["scaling","node_cfg","version","N","workers"], sort=True)

	# Iterate over each benchmark configuration to aggregate repetition statistics
	for (scaling, node_cfg, version, N, workers), grp in group:
		t_mean = grp["time"].mean()
		t_std = grp["time"].std(ddof=1) if len(grp) > 1 else 0.0
		t_min = grp["time"].min()
		iters = grp["iters"].mean()

		# 2D Jacobi Stencil: 6 FLOPs per cell per iteration (4 additions, 1 mult, 1 diff/abs)
		total_flops = 6.0 * (N ** 2) * iters
		gflops = (total_flops / t_mean) * 1e-9

		# Effective memory traffic: 1 read + 1 write double = 16 Bytes/cell/iter (assuming L1/L2 cache reuse)
		bytes_transferred = 16.0 * (N ** 2) * iters
		bandwidth_gbs = (bytes_transferred / t_mean) * 1e-9

		records.append({
			"scaling": scaling,
			"node_cfg": node_cfg,
			"version": version,
			"N": int(N),
			"workers": int(workers),
			"iters": iters,
			"time_mean": t_mean,
			"time_std": t_std,
			"time_min": t_min,
			"gflops": gflops,
			"bandwidth_gbs": bandwidth_gbs,
		})

	summary = pd.DataFrame(records)
	summary["speedup"] = np.nan
	summary["efficiency"] = np.nan
	summary["cost"] = summary["workers"] * summary["time_mean"]

	# Compute Speedup and Parallel Efficiency relative to serial (or 1-worker) baseline
	for (scaling, N), sub in summary.groupby(["scaling", "N"]):
		serial_rows = sub[(sub["version"] == "serial") & (sub["workers"] == 1)]
		if not serial_rows.empty:
			t_base = serial_rows["time_mean"].iloc[0]
		else:
			one_worker = sub[sub["workers"] == 1]
			t_base = one_worker["time_mean"].min() if not one_worker.empty else np.nan

		if not np.isnan(t_base):
			idx = sub.index
			summary.loc[idx, "speedup"] = t_base / summary.loc[idx, "time_mean"]
			summary.loc[idx, "efficiency"] = (summary.loc[idx, "speedup"] / summary.loc[idx, "workers"]) * 100.0

	summary.to_csv(CSV_SUMMARY, index=False)
	return summary
	
# Plot Functions 
def plot_strong_time(df_n, N_val):
	"""Plot 1: Strong Scaling - Execution Time (Log-Log scale)."""
	fig, ax = plt.subplots()
	for (node_cfg, version), style in GRAPH_STYLE.items():
		sub = df_n[(df_n["node_cfg"] == node_cfg) & (df_n["version"] == version)].sort_values("workers")
		if not sub.empty:
			ax.errorbar(sub["workers"], sub["time_mean"], yerr=sub["time_std"],
						label=style["label"], color=style["color"], marker=style["marker"],
						linestyle=style["ls"], capsize=3, linewidth=1.8)
	ax.set_xscale("log", base=2)
	ax.set_yscale("log", base=10)
	ax.set_xlabel("Number of Workers (Threads / MPI Ranks)")
	ax.set_ylabel("Execution Time [s] (log scale)")
	ax.set_title(f"Strong Scaling: Execution Time (Grid N = {N_val}x{N_val})")
	ax.legend()
	fig.savefig(suffix(PLOT_STRONG, N_val))
	plt.close(fig)


def plot_speedup(df_n, N_val):
	"""Plot 2: Strong Scaling - Experimental Speedup + Amdahl's Law curve fit."""
	max_w = df_n["workers"].max()
	w_ideal = np.linspace(1, max_w, 200)

	fig, ax = plt.subplots()
	ax.plot(w_ideal, w_ideal, "k:", linewidth=1.3, label="Ideal Linear Speedup")

	for (node_cfg, version), style in GRAPH_STYLE.items():
		sub = df_n[(df_n["node_cfg"] == node_cfg) & (df_n["version"] == version)].sort_values("workers")
		if not sub.empty:
			ax.plot(sub["workers"], sub["speedup"],
					label=style["label"], color=style["color"], marker=style["marker"],
					linestyle=style["ls"], linewidth=1.8)
			# Fit Amdahl's Law if at least 3 data points are available
			if len(sub) >= 3:
				try:
					popt, _ = curve_fit(amdahl_law, sub["workers"], sub["speedup"], bounds=(0.0, 1.0))
					p_est = popt[0]
					ax.plot(w_ideal, amdahl_law(w_ideal, p_est), color=style["color"],
							linestyle=":", alpha=0.6, label=f"Amdahl fit ({style['label']}, P={p_est*100:.1f}%)")
				except RuntimeError:
					pass

	ax.set_xlabel("Number of Workers (Threads / MPI Ranks)")
	ax.set_ylabel("Speedup $S(N_w) = T_1 / T_{N_w}$")
	ax.set_title(f"Strong Scaling: Speedup vs Workers (Grid N = {N_val}x{N_val})")
	ax.legend()
	fig.savefig(suffix(PLOT_SPEEDUP, N_val))
	plt.close(fig)


def plot_efficiency(df_n, N_val):
	"""Plot 3: Strong Scaling - Parallel Efficiency (%)."""
	fig, ax = plt.subplots()
	ax.axhline(100.0, color="k", linestyle=":", linewidth=1.3, label="Ideal Efficiency (100%)")

	for (node_cfg, version), style in GRAPH_STYLE.items():
		sub = df_n[(df_n["node_cfg"] == node_cfg) & (df_n["version"] == version)].sort_values("workers")
		if not sub.empty:
			ax.plot(sub["workers"], sub["efficiency"],
					label=style["label"], color=style["color"], marker=style["marker"],
					linestyle=style["ls"], linewidth=1.8)

	ax.set_ylim(0, 115)
	ax.set_xlabel("Number of Workers (Threads / MPI Ranks)")
	ax.set_ylabel("Parallel Efficiency $E = S / N_w$ [%]")
	ax.set_title(f"Strong Scaling: Parallel Efficiency (Grid N = {N_val}x{N_val})")
	ax.legend()
	fig.savefig(suffix(PLOT_EFF, N_val))
	plt.close(fig)


def plot_cost(df_n, N_val):
	"""Plot 4: Strong Scaling - Parallel Cost (Workers * Time)."""
	fig, ax = plt.subplots()
	for (node_cfg, version), style in GRAPH_STYLE.items():
		sub = df_n[(df_n["node_cfg"] == node_cfg) & (df_n["version"] == version)].sort_values("workers")
		if not sub.empty:
			ax.plot(sub["workers"], sub["cost"],
					label=style["label"], color=style["color"], marker=style["marker"],
					linestyle=style["ls"], linewidth=1.8)

	ax.set_xlabel("Number of Workers (Threads / MPI Ranks)")
	ax.set_ylabel("Parallel Cost $C = N_w \\cdot T_{N_w}$ [s]")
	ax.set_title(f"Strong Scaling: Parallel Cost (Grid N = {N_val}x{N_val})")
	ax.legend()
	fig.savefig(suffix(PLOT_COST, N_val))
	plt.close(fig)


def plot_bandwidth(df_n, N_val):
	"""Plot 5: Effective Memory Bandwidth (GB/s)."""
	fig, ax = plt.subplots()
	for (node_cfg, version), style in GRAPH_STYLE.items():
		sub = df_n[(df_n["node_cfg"] == node_cfg) & (df_n["version"] == version)].sort_values("workers")
		if not sub.empty:
			ax.plot(sub["workers"], sub["bandwidth_gbs"],
					label=style["label"], color=style["color"], marker=style["marker"],
					linestyle=style["ls"], linewidth=1.8)

	ax.set_xlabel("Number of Workers (Threads / MPI Ranks)")
	ax.set_ylabel("Effective Memory Bandwidth [GB/s]")
	ax.set_title(f"Effective Memory Bandwidth (Grid N = {N_val}x{N_val})")
	ax.legend()
	fig.savefig(suffix(PLOT_BANDWIDTH, N_val))
	plt.close(fig)


def plot_weak_scaling(summary):
	"""Plot 6: Weak Scaling (constant workload per worker)."""
	weak = summary[(summary["scaling"] == "weak") & (summary["version"] != "serial")]
	if weak.empty:
		return

	fig, ax = plt.subplots()
	for (node_cfg, version), style in GRAPH_STYLE.items():
		sub = weak[(weak["node_cfg"] == node_cfg) & (weak["version"] == version)].sort_values("workers")
		if not sub.empty:
			ax.errorbar(sub["workers"], sub["time_mean"], yerr=sub["time_std"],
						label=style["label"], color=style["color"], marker=style["marker"],
						linestyle=style["ls"], capsize=3, linewidth=1.8)
			# Annotate grid size N above each data point
			for _, row in sub.iterrows():
				ax.annotate(f"N={int(row['N'])}", (row["workers"], row["time_mean"]),
							textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

	ax.set_xlabel("Number of Workers (Threads / MPI Ranks)")
	ax.set_ylabel("Execution Time [s]")
	ax.set_title("Weak Scaling: Execution Time (Constant Work per Worker)")
	ax.legend()
	fig.savefig(PLOT_WEAK)
	plt.close(fig)


def plot_roofline(summary, peak_gflops=1000.0, peak_bw_gbs=100.0):
	"""Plot 7: Roofline Model (Memory-Bound regime for 2D Jacobi Stencil)."""
	oi_jacobi = 6.0 / 16.0  # Operational Intensity = 0.375 FLOP/Byte
	oi_axis = np.logspace(-2, 2, 300)
	roof = np.minimum(peak_gflops, peak_bw_gbs * oi_axis)

	fig, ax = plt.subplots()
	ax.loglog(oi_axis, roof, "k-", linewidth=2.2,
			  label=f"Roofline (Peak: {peak_gflops:.0f} GFLOP/s, BW: {peak_bw_gbs:.0f} GB/s)")
	ax.axvline(oi_jacobi, color="gray", linestyle="--", linewidth=1.2,
			   label=f"Jacobi 2D OI = {oi_jacobi:.3f} FLOP/B")

	# Plot configurations at maximum worker count for each grid size N
	strong = summary[(summary["scaling"] == "strong") & (summary["version"] != "serial")]
	for (node_cfg, version), style in GRAPH_STYLE.items():
		sub = strong[(strong["node_cfg"] == node_cfg) & (strong["version"] == version)]
		if not sub.empty:
			best_per_n = sub.loc[sub.groupby("N")["workers"].idxmax()]
			ax.scatter(np.full(len(best_per_n), oi_jacobi), best_per_n["gflops"],
					   label=style["label"], color=style["color"], marker=style["marker"], s=70, zorder=5)
			for _, row in best_per_n.iterrows():
				ax.annotate(f"N={int(row['N'])} (W={int(row['workers'])})",
							(oi_jacobi, row["gflops"]),
							textcoords="offset points", xytext=(8, 0), fontsize=8)

	ax.set_xlabel("Operational Intensity [FLOP / Byte]")
	ax.set_ylabel("Attainable Performance [GFLOP/s]")
	ax.set_title("Roofline Model — 2D Jacobi Stencil (Memory-Bound Regime)")
	ax.legend(loc="lower right")
	fig.savefig(PLOT_ROOFLINE)
	plt.close(fig)
	
# ======================= Main Execution ======================= 
if __name__ == "__main__" :
	print("Loading benchmark data...")
	raw_df = load_data()

	print("Computing HPC metrics...")
	summary_df = compute_metrics(raw_df)

	# Generate strong scaling plots for each grid size N
	strong_df = summary_df[(summary_df["scaling"] == "strong") & (summary_df["version"] != "serial")]
	for N_val, df_n in strong_df.groupby("N"):
		plot_strong_time(df_n, N_val)
		plot_speedup(df_n, N_val)
		plot_efficiency(df_n, N_val)
		plot_cost(df_n, N_val)
		plot_bandwidth(df_n, N_val)

	# Generate weak scaling and roofline plots
	plot_weak_scaling(summary_df)
	plot_roofline(summary_df, peak_gflops=1000.0, peak_bw_gbs=100.0)

	print(f"Summary saved to: {CSV_SUMMARY}")
	print(f"Plots saved to: {DIR_FIGURES}")