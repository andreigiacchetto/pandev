#!/usr/bin/env python3

import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.stats import linregress
import math
import time
import os
import sys
from typing import Dict, Set, List
import multiprocessing as mp

# --- Visual Styling ---
class Color:
    BLUE    = '\033[34m'
    CYAN    = '\033[36m'
    GREEN   = '\033[32m'
    YELLOW  = '\033[33m'
    RED     = '\033[31m'
    RESET   = '\033[0m'

def log_info(msg):  print(f"{Color.BLUE}[INFO]{Color.RESET} {msg}")
def log_step(step, msg): print(f"\n{Color.CYAN}[STEP {step}]{Color.RESET} {msg}")
def log_ok(msg):    print(f"{Color.GREEN}[OK]{Color.RESET} {msg}")
def log_warn(msg):  print(f"{Color.YELLOW}[WARN]{Color.RESET} {msg}")
def log_err(msg):   print(f"{Color.RED}[ERROR]{Color.RESET} {msg}"); sys.exit(1)

def format_duration(start, end):
    seconds = int(end - start)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}h:{m:02d}m:{s:02d}s"

# --- Usage Message  ---
def get_usage():
    return f"""{Color.YELLOW}Usage:{Color.RESET} pandev [options]

Required Parameters:
  -in1 <file>        Orthologous groups file (e.g., Orthogroups.tsv or pangenome_matrix_list.txt)
  -in2 <file>        Unassigned genes file [Optional] (e.g., Orthogroups_UnassignedGenes.tsv)

Options:
  --long             Input file (-in1) is a long-format matrix (Genome \t Group)
  -p, --permutations <int>  Number of bootstrap permutations [Default: 100]
  -t, --threads <int>       Number of threads/processes to use [Default: 8]
  -sc, --softcore <float>   Threshold for soft core genome (e.g., 0.95 for 95%) [Default: 1.0 (strict)]
  -o, --output <dir>        Output directory [Default: current dir]
  -h, --help                Show this help message
"""

# --- Banner ---
def show_banner():
    print(f"{Color.CYAN}============================================================{Color.RESET}")
    print(f"{Color.CYAN}   	Pangenome Development Analysis{Color.RESET}")
    print(f"{Color.CYAN}   (Heaps Law & Exponential Decay Models){Color.RESET}")
    print(f"{Color.CYAN}============================================================{Color.RESET}")

# --- Font configuration ---
FONT_CONFIG = {
    "title": {'family': 'serif', 'color': 'black', 'weight': 'bold', 'size': 22},
    "label": {'family': 'serif', 'color': 'black', 'weight': 'normal', 'size': 18},
    "formula": {'family': 'monospace', 'color': 'black', 'weight': 'normal', 'size': 12}
}

# --- Multiprocessing Setup ---
_global_genome_groups_pan = None
_global_genome_groups_core = None
_global_core_threshold = 1.0

def _init_worker(pan_dict, core_dict, threshold=1.0):
    global _global_genome_groups_pan
    global _global_genome_groups_core
    global _global_core_threshold
    _global_genome_groups_pan = pan_dict
    _global_genome_groups_core = core_dict
    _global_core_threshold = threshold

def _worker_bootstrap(args):
    seed, genome_names = args
    np.random.seed(seed)
    order = np.random.permutation(genome_names)
    
    seen_pan = set()
    
    num_genomes = len(genome_names)
    res_pan = np.zeros(num_genomes)
    res_core = np.zeros(num_genomes)
    
    if _global_core_threshold >= 1.0:
        core_groups = set(_global_genome_groups_core[order[0]])
        for k, gname in enumerate(order):
            seen_pan.update(_global_genome_groups_pan[gname])
            res_pan[k] = len(seen_pan)
            
            if k > 0:
                core_groups.intersection_update(_global_genome_groups_core[gname])
            res_core[k] = len(core_groups)
    else:
        group_counts = {}
        for k, gname in enumerate(order):
            seen_pan.update(_global_genome_groups_pan[gname])
            res_pan[k] = len(seen_pan)
            
            for grp in _global_genome_groups_core[gname]:
                group_counts[grp] = group_counts.get(grp, 0) + 1
                
            threshold_val = _global_core_threshold * (k + 1)
            res_core[k] = sum(1 for v in group_counts.values() if v >= threshold_val)
            
    return res_pan, res_core

# --- Core Logic Functions  ---
def run_bootstrap(pan_matrix, core_matrix, replicas, threads, threshold=1.0):
    num_genomes = pan_matrix.shape[1]
    genomes = pan_matrix.columns.tolist()

    # Pre-calculate to avoid Pandas lookup inside loop
    genome_groups_pan = {g: set(pan_matrix[pan_matrix[g] == 1].index) for g in genomes}
    genome_groups_core = {g: set(core_matrix[core_matrix[g] == 1].index) for g in genomes}

    boot_pan = np.zeros((replicas, num_genomes))
    boot_core = np.zeros((replicas, num_genomes))

    args_list = [(np.random.randint(0, 2**31 - 1), genomes) for _ in range(replicas)]
    
    start_time = time.time()
    with mp.Pool(processes=threads, initializer=_init_worker, initargs=(genome_groups_pan, genome_groups_core, threshold)) as pool:
        for r, (r_pan, r_core) in enumerate(pool.imap_unordered(_worker_bootstrap, args_list)):
            boot_pan[r] = r_pan
            boot_core[r] = r_core
            
            if r > 0 and (r % 10 == 0 or r == replicas - 1):
                elapsed = time.time() - start_time
                avg_time = elapsed / (r + 1)
                rem_reps = replicas - (r + 1)
                eta = avg_time * rem_reps
                sys.stdout.write(f"\r{Color.BLUE}[INFO]{Color.RESET} Bootstrap replicate {r+1}/{replicas} (Remaining: {time.strftime('%M:%S', time.gmtime(eta))})   ")
                sys.stdout.flush()

    print("") # Clear line
    return np.mean(boot_pan, axis=0), np.mean(boot_core, axis=0), np.diff(np.mean(boot_pan, axis=0), prepend=0)

def run_bootstrap_long(genome_groups, replicas, threads, threshold=1.0):
    num_genomes = len(genome_groups)
    genome_names = list(genome_groups.keys())

    boot_pan = np.zeros((replicas, num_genomes))
    boot_core = np.zeros((replicas, num_genomes))

    args_list = [(np.random.randint(0, 2**31 - 1), genome_names) for _ in range(replicas)]
    
    start_time = time.time()
    with mp.Pool(processes=threads, initializer=_init_worker, initargs=(genome_groups, genome_groups, threshold)) as pool:
        for r, (r_pan, r_core) in enumerate(pool.imap_unordered(_worker_bootstrap, args_list)):
            boot_pan[r] = r_pan
            boot_core[r] = r_core
            
            if r > 0 and (r % 10 == 0 or r == replicas - 1):
                elapsed = time.time() - start_time
                avg_time = elapsed / (r + 1)
                rem_reps = replicas - (r + 1)
                eta = avg_time * rem_reps
                sys.stdout.write(f"\r{Color.BLUE}[INFO]{Color.RESET} Bootstrap replicate {r+1}/{replicas} (Remaining: {time.strftime('%M:%S', time.gmtime(eta))})   ")
                sys.stdout.flush()

    print("") # Clear line
    return np.mean(boot_pan, axis=0), np.mean(boot_core, axis=0), np.diff(np.mean(boot_pan, axis=0), prepend=0)

def fit_heaps_law(mean_pan):
    num = len(mean_pan)
    x = np.arange(1, num + 1)
    # Avoid log(0)
    y, x_log = np.log(mean_pan + 1e-9), np.log(x + 1e-9)
    mask = np.isfinite(x_log) & np.isfinite(y)
    if np.sum(mask) < 2: return 0,0
    slope, intercept, _, _, _ = linregress(x_log[mask], y[mask])
    return np.exp(intercept), slope

def fit_exponential_decay_perl_style(y_data):
    y = np.array(y_data, dtype=float)
    ult = y[-1]
    
    # Loop 1: tg
    sumtg = 0; it = 0; limit = len(y) - 2
    for i in range(limit):
        y0, y1, y2 = y[i], y[i+1], y[i+2]
        div = (y1**2) - (y0 * y2)
        den = (2 * y1) - y0 - y2
        if div == 0: div = 1.0
        if den == 0: den = 1.0
        tg = abs(div / den)
        if (ult > tg >= 1): sumtg += tg; it += 1
        elif ult == 0: tg = 1.0; sumtg += tg; it += 1
    mtg = sumtg / it if it > 0 else (ult if ult > 0 else 1.0)

    # Loop 2: t
    sumt = 0; it = 0
    for i in range(limit):
        y0, y1 = y[i], y[i+1]
        div, den = y0 - mtg, y1 - mtg
        if div == 0: div = 0.1
        if den == 0: den = 0.1
        q = abs(div / den)
        if q == 1.0: q = 1.1
        try: t = abs(1 / math.log(q))
        except: t = 0
        sumt += t; it += 1
    mt = sumt / it if it > 0 else 1.0

    # Loop 3: k
    sumk = 0; it = 0; e = 2.718
    for i in range(limit):
        yn, xv = y[i+1], i + 2
        div = yn - mtg
        den = e**(-xv / mt)
        if div == 0: div = 0.1
        if den == 0: den = 0.1
        k = abs(div / den)
        sumk += k; it += 1
    mk = sumk / it if it > 0 else 1.0
    
    return mk, -1.0/mt, mtg

def plot_results(pan, core, sing, models, out_dir):
    sns.set_theme(style="whitegrid", context="paper")
    x = np.arange(1, len(pan) + 1)
    
    if len(pan) >= 1000:
        step = 100
    elif len(pan) >= 100:
        step = 50
    elif len(pan) >= 10:
        step = 10
    else:
        step = 1
    loc = mticker.MultipleLocator(step)
    
    def create_plot(data, model_key, title, color_bar, filename):
        fig, ax = plt.subplots(figsize=(14, 8))
        if model_key == "pan":
            k, a = models[model_key]["params"]
            pred = k * (x ** a)
        else:
            k, l, t = models[model_key]["params"]
            pred = k * np.exp(l * x) + t
            
        needs_broken_axis = False
        if model_key == "singletons" and len(data) > 1:
            max_rest = max(data[1:]) if len(data) > 1 else 0
            if max_rest > 0 and data[0] > 4 * max_rest:
                needs_broken_axis = True
                
        if needs_broken_axis:
            y_limit = max_rest * 1.3
            ax.set_ylim(0, y_limit)
            
            cut_y = y_limit * 0.85
            slope = y_limit * 0.02
            gap = y_limit * 0.025
            capped_height = y_limit * 0.95
            
            for i, val in enumerate(data):
                if val > y_limit:
                    ax.bar(x[i], capped_height, color=color_bar, zorder=3, linewidth=0)
                    
                    # Draw a white diagonal cut across the bar using an exact polygon
                    x_left = x[i] - 0.4  # Default matplotlib bar width is 0.8
                    x_right = x[i] + 0.4
                    
                    poly_x = [x_left, x_right, x_right, x_left]
                    poly_y = [cut_y - slope, cut_y + slope, cut_y + slope + gap, cut_y - slope + gap]
                    ax.fill(poly_x, poly_y, color='white', zorder=4)
                else:
                    ax.bar(x[i], val, color=color_bar, zorder=3, linewidth=0)
                    
            # Plot the fitted curve (it will naturally extend off the top of the plot where pred > y_limit)
            ax.plot(x, pred, color="#C0504D", linestyle='--', linewidth=3.5, label="Fitted Curve", zorder=5)
            
            # Place the broken value on the Y-axis instead of floating above the bar
            locs = ax.get_yticks().tolist()
            valid_locs = [l for l in locs if l < cut_y]
            labels = [str(int(l)) for l in valid_locs]
            
            valid_locs.append(capped_height)
            labels.append(str(int(data[0])))
            
            ax.set_yticks(valid_locs)
            ax.set_yticklabels(labels)
        else:
            ax.bar(x, data, color=color_bar, label=title, zorder=3, linewidth=0)
            ax.plot(x, pred, color="#C0504D", linestyle='--', linewidth=3.5, label="Fitted Curve", zorder=5)

        ax.set_title(title, fontdict=FONT_CONFIG["title"], pad=20)
        ax.set_xlabel("Genomes", fontdict=FONT_CONFIG["label"])
        ax.set_ylabel("Genes", fontdict=FONT_CONFIG["label"])
        
        # Use custom legend patches since we plotted bars individually in the broken axis case
        import matplotlib.patches as mpatches
        import matplotlib.lines as mlines
        custom_lines = [mpatches.Patch(facecolor=color_bar, label=title),
                        mlines.Line2D([0], [0], color="#C0504D", linestyle='--', linewidth=3.5, label="Fitted Curve")]
        ax.legend(handles=custom_lines, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize='large', frameon=False)
        
        ax.xaxis.set_major_locator(loc)
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.set_xlim(0.5, len(data) + 0.5)
        sns.despine(ax=ax, top=True, right=True)
        
        ftxt = models[model_key]["formula_plt"]
        ax.text(1, 1.10, ftxt, transform=ax.transAxes, ha='right', va='top',
                fontdict=FONT_CONFIG["formula"], bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.7))
                
        plt.savefig(os.path.join(out_dir, filename), dpi=300, bbox_inches='tight')
        plt.close(fig)

    create_plot(pan, "pan", "Pangenome Development", "#1F497D", "1_pangenome_development.png")
    create_plot(core, "core", "Core Genome Development", "#1F497D", "2_core_genome_development.png")
    create_plot(sing, "singletons", "Singletons Development", "#1F497D", "3_singletons_development.png")

# --- MAIN ---
def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-in1", dest="ortho")
    parser.add_argument("-in2", dest="unass")
    parser.add_argument("--long", action="store_true", help="Process input as long matrix (Genome\\tGroup)")
    parser.add_argument("-p", "--permutations", type=int, default=100)
    parser.add_argument("-t", "--threads", type=int, default=8)
    parser.add_argument("-sc", "--softcore", type=float, default=1.0)
    parser.add_argument("-o", "--output", default=".")
    parser.add_argument("-h", "--help", action="store_true")
    
    args, unknown = parser.parse_known_args()

    # 2. Check Help
    if args.help:
        show_banner()
        print(get_usage())
        sys.exit(0)

    # 3. Validation
    if not args.ortho:
        print(get_usage())
        log_err("Missing required argument (-in1).")

    # 4. Start Pipeline
    show_banner()
    os.makedirs(args.output, exist_ok=True)
    script_start_time = time.time()
    
    # Step 1
    log_step(1, "Reading input files...")
    load_start = time.time()
    
    if args.long:
        log_info("Using Long-Format Matrix logic...")
        df_long = pd.read_csv(args.ortho, sep='\t', header=None, names=['Genome', 'Group'])
        genomes = sorted(df_long['Genome'].unique())
        groups = df_long['Group'].unique()
        log_info(f"Loaded {len(genomes)} genomes and {len(groups)} gene groups.")
        
        # For long format, we perform bootstrap directly from the list to save memory
        # We simulate the wide matrix behavior
        genome_groups = df_long.groupby('Genome')['Group'].apply(set).to_dict()
        load_end = time.time()
        log_info(f"[TIMING] Reading input files took {format_duration(load_start, load_end)}")
        
        log_step(2, f"Running bootstrap ({args.permutations} permutations on {args.threads} threads, threshold {args.softcore})...")
        boot_start = time.time()
        mean_pan, mean_core, sing = run_bootstrap_long(genome_groups, args.permutations, args.threads, args.softcore)
        boot_end = time.time()
        log_info(f"[TIMING] Bootstrap analysis took {format_duration(boot_start, boot_end)}")
    else:
        try:
            df_pan_raw = pd.read_csv(args.ortho, sep='\t', index_col=0, low_memory=False)
            if args.unass and os.path.exists(args.unass):
                df_sing_raw = pd.read_csv(args.unass, sep='\t', index_col=0, low_memory=False)
                df_pan_raw = pd.concat([df_pan_raw, df_sing_raw])
            
            pan_mat = df_pan_raw.notna().astype('int')
            # Core matrix: in consolidated file, we just use the same matrix.
            # Intersecting will find the core.
            core_mat = pan_mat 
            
            log_info(f"Loaded {pan_mat.shape[1]} genomes and {pan_mat.shape[0]} total gene groups.")
            load_end = time.time()
            log_info(f"[TIMING] Reading input files took {format_duration(load_start, load_end)}")

            log_step(2, f"Running bootstrap ({args.permutations} permutations on {args.threads} threads, threshold {args.softcore})...")
            boot_start = time.time()
            mean_pan, mean_core, sing = run_bootstrap(pan_mat, core_mat, args.permutations, args.threads, args.softcore)
            boot_end = time.time()
            log_info(f"[TIMING] Bootstrap analysis took {format_duration(boot_start, boot_end)}")
        except Exception as e:
            log_err(f"Failed to read input files: {e}")
    
    # Step 3
    log_step(3, "Fitting mathematical models...")
    fit_start = time.time()
    kap, alf = fit_heaps_law(mean_pan)
    kc, lc, tgc = fit_exponential_decay_perl_style(mean_core)
    
    # Fit singletons ignoring the first anomalous point for a much better decay curve
    sing_sorted = np.sort(sing)[::-1]
    if len(sing_sorted) > 2:
        kng2, lng2, tgng2 = fit_exponential_decay_perl_style(sing_sorted[1:])
        kng = kng2 * math.exp(-lng2)
        lng, tgng = lng2, tgng2
    else:
        kng, lng, tgng = fit_exponential_decay_perl_style(sing_sorted)
    fit_end = time.time()
    log_info(f"[TIMING] Fitting models took {format_duration(fit_start, fit_end)}")
    
    models = {
        "pan": {"formula_plt": f"$n = {kap:.2f} \\times N^{{{alf:.4f}}}$", "formula_txt": f"n = {kap:.2f} * N^({alf:.4f})", "params": (kap, alf)},
        "core": {"formula_plt": f"$n = {kc:.2f}e^{{({lc:.4f}k)}} + {tgc:.2f}$", "formula_txt": f"n = {kc:.2f}*exp({lc:.4f}*k) + {tgc:.2f}", "params": (kc, lc, tgc)},
        "singletons": {"formula_plt": f"$n = {kng:.2f}e^{{({lng:.4f}k)}} + {tgng:.2f}$", "formula_txt": f"n = {kng:.2f}*exp({lng:.4f}*k) + {tgng:.2f}", "params": (kng, lng, tgng)}
    }
    
    # Step 4
    log_step(4, "Generating plots and summary...")
    plot_start = time.time()
    plot_results(mean_pan, mean_core, sing, models, args.output)

    out_file = os.path.join(args.output, "pangenome_summary.tsv")
    summ_df = pd.DataFrame({'Genomes': np.arange(1, len(mean_pan)+1), 'Pan': mean_pan, 'Core': mean_core, 'Sing': sing})
    summ_df.to_csv(out_file, sep='\t', index=False, float_format='%.2f')
    
    with open(out_file, 'a') as f:
        f.write("\n#--- Model Parameters ---#\n")
        f.write(f"# Pangenome:   {models['pan']['formula_txt']}\n")
        f.write(f"# Core Genome: {models['core']['formula_txt']}\n")
        f.write(f"# Singletons:  {models['singletons']['formula_txt']}\n")
    
    plot_end = time.time()
    log_info(f"[TIMING] Generating plots took {format_duration(plot_start, plot_end)}")
    
    log_ok(f"Summary saved to: {out_file}")
    
    script_end_time = time.time()
    print(f"\n{Color.GREEN}============================================================{Color.RESET}")
    print(f"{Color.GREEN}   [SUCCESS] Analysis finished.{Color.RESET}")
    print(f"{Color.GREEN}   [TIMING] Total Step 5 time: {format_duration(script_start_time, script_end_time)}{Color.RESET}")
    print(f"{Color.GREEN}============================================================{Color.RESET}")

if __name__ == "__main__":
    main()
