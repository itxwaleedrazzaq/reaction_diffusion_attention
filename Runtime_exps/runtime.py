import gc
import os
import time

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib import colormaps
from tensorflow.keras.layers import (
    GlobalAveragePooling1D,
    GRUCell,
    Input,
    LSTMCell,
    RNN,
)
from tensorflow.keras.models import Model

from baseline_cells import *
from flops_counter import get_flops as _count_flops_impl
from ncps.wirings import AutoNCP
from reaction_diffusion_attention import RDA

# Check GPU
gpus = tf.config.list_physical_devices('GPU')
print("Available GPUs:", gpus)

if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU memory growth enabled.")
    except RuntimeError as e:
        print(e)
else:
    print("No GPU detected. TensorFlow is using CPU.")

# Shared hyperparameters
stat_dir = 'statistics'
plot_dir = 'plots'
sequence_length = 1024
hidden_dim = ncp_units = ff_dim = 64
num_heads = 16
num_unfolds = 5
d_state = 16
d_conv = 4
num_steps = 5
batch_size = 1
num_runs = 5
num_warmup = 3
settle_time = 2.0
seq_lengths = [100, 200, 500, 1000, 2000, 5000, 10000]
np.random.seed(42)

ncp_wiring = AutoNCP(units=ncp_units, output_size=1)

# Plot style matching spiral_with_sequence.py
FIG_WIDTH = 3.68
FIG_HEIGHT = 2.2
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "lines.linewidth": 1.2,
    "lines.markersize": 3,
})


def build_model(cell_type, seq_len=sequence_length, hidden_dim=hidden_dim,
                num_heads=num_heads):
    """Build one sequence model with a single input layer."""
    inp = Input(shape=(seq_len, hidden_dim))

    if cell_type == "LSTM":
        x = RNN(LSTMCell(hidden_dim), return_sequences=False)(inp)
    elif cell_type == "GRU":
        x = RNN(GRUCell(hidden_dim), return_sequences=False)(inp)
    elif cell_type == "SDPA-Transformer":
        x = SPDATransformer(embed_dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "CfC":
        x = CfC(ncp_wiring, return_sequences=False)(inp)
    elif cell_type == "LTC":
        x = RNN(LTCCell(ncp_wiring), return_sequences=False)(inp)
    elif cell_type == "mmRNN":
        x = RNN(ODELSTM(hidden_dim), return_sequences=False)(inp)
    elif cell_type == "PhasedLSTM":
        x = RNN(PhasedLSTM(hidden_dim), return_sequences=False)(inp)
    elif cell_type == "CT-GRU":
        x = RNN(GRUODE(hidden_dim), return_sequences=False)(inp)
    elif cell_type == "CT-RNN":
        x = RNN(CTRNNCell(hidden_dim, num_unfolds=num_unfolds, method='euler'), return_sequences=False)(inp)
    elif cell_type == "NODE":
        x = RNN(NODE(units=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds), return_sequences=False)(inp)
    elif cell_type == "DeepState":
        x = DeepState(dim=hidden_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "S4":
        x = S4(d_model=hidden_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "Mamba":
        x = Mamba(d_model=hidden_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "ODEFormer":
        x = ODEformer(hidden_dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "mTAN":
        x = mTAN(hidden_dim=hidden_dim, num_heads=num_heads)(inp)
    elif cell_type == "ContiFormer":
        x = tf.keras.layers.Dense(hidden_dim)(inp)
        x = ContiFormer(dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "PDE-Attention":
        x = PDEAttention(key_dim=hidden_dim, num_heads=num_heads, nt=num_steps, dt=0.1, alpha=0.1)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "OT-Transformer":
        x = OTTransformer(key_dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim, num_steps=num_steps)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "FLUID":
        x = FLUID(d_model=hidden_dim, num_heads=num_heads, num_layers=1, ff_dim=ff_dim, topk=8, max_len=seq_len)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "LAN":
        x = LAN(d_model=hidden_dim, num_heads=num_heads, topk=8, return_sequences=False)(inp)
    elif cell_type == "NAC":
        x = NAC(d_model=hidden_dim, num_heads=num_heads, topk=8, return_sequences=False)(inp)
    elif cell_type == "HiPPO":
        x = HiPPO(d_model=hidden_dim, state_size=hidden_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "S5":
        x = S5(d_model=hidden_dim, state_size=hidden_dim, num_heads=num_heads)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NCDE":
        x = NCDE(d_model=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NRDE":
        x = NRDE(d_model=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NSDE":
        x = NSDE(d_model=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "S7":
        x = S7(d_model=hidden_dim, d_state=d_state, d_conv=d_conv)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "Jamba":
        x = Jamba(d_model=hidden_dim, num_heads=num_heads, d_state=d_state, d_conv=d_conv)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RetNet":
        x = RetNet(d_model=hidden_dim, num_heads=num_heads)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_main":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, return_sequences=False)(inp)
    else:
        raise ValueError(f"Unknown cell type: {cell_type}")

    return Model(inp, x)


def get_flops(model, batch_size=batch_size, seq_len=sequence_length,
              hidden_dim=hidden_dim):
    """Estimate FLOPs from the frozen graph; return None if untraceable."""
    try:
        return _count_flops_impl(model, batch_size=batch_size, seq_len=seq_len,
                                 input_dim=hidden_dim)
    except Exception as e:
        print(f"    FLOPs estimation failed for {model.name}: "
              f"{type(e).__name__}: {e}")
        return None


def measure_runtime_and_memory(model, num_runs=num_runs, num_warmup=num_warmup,
                               seq_len=sequence_length, hidden_dim=hidden_dim):
    """Benchmark one compiled model on random input after a warm-up phase."""
    dummy_input = np.random.randn(batch_size, seq_len, hidden_dim).astype(np.float32)

    # Warm-up calls let caches, kernels and device clocks settle before timing.
    for _ in range(num_warmup):
        _ = model(dummy_input)

    params = model.count_params()
    flops = get_flops(model, batch_size=batch_size, seq_len=seq_len,
                      hidden_dim=hidden_dim)

    gpu_available = bool(tf.config.list_physical_devices("GPU"))
    runtimes = []
    mem_samples = []

    if gpu_available:
        print("Using GPU")
    else:
        print("Using CPU")
        import psutil
        process = psutil.Process(os.getpid())

    for _ in range(num_runs):
        if gpu_available:
            tf.config.experimental.reset_memory_stats("GPU:0")
        start = time.perf_counter()
        model(dummy_input)
        runtimes.append(time.perf_counter() - start)
        if gpu_available:
            peak = tf.config.experimental.get_memory_info("GPU:0")["peak"]
            mem_samples.append(peak / (1024 ** 2))
        else:
            mem_samples.append(process.memory_info().rss / (1024 ** 2))

    runtimes = np.asarray(runtimes)
    mem_samples = np.asarray(mem_samples)
    mean_rt = runtimes.mean()
    std_rt = runtimes.std()
    mean_mem = mem_samples.mean()
    std_mem = mem_samples.std()
    throughput = 1.0 / mean_rt

    return mean_rt, std_rt, throughput, mean_mem, std_mem, params, flops


model_types = [
    "LSTM", "GRU", "SDPA-Transformer",
    "DeepState", "HiPPO", "S4", "S5",
    "CT-GRU", 
    "CT-RNN", 
    "PhasedLSTM", 
    "LTC", 
    "CfC", 
    "FLUID",
    "LAN",
    "NAC",
    "NODE", "NCDE", "NRDE", "NSDE", "mmRNN",
    "Mamba", "Jamba", "RetNet", "S7",
    "mTAN", "ODEFormer", 
    "ContiFormer", 
    "OT-Transformer", "PDE-Attention",
    "RDA_main",
]


def _empty_row(cell_type, seq_len, hidden_dim):
    return {
        "Model name": cell_type,
        "Sequence Length (n)": seq_len,
        "Hidden Dim (k)": hidden_dim,
        "Mean Runtime (s)": np.nan,
        "Std Dev (s)": np.nan,
        "Throughput (seq/s)": np.nan,
        "Mean Memory (MB)": np.nan,
        "Std Memory (MB)": np.nan,
        "Total FLOPs": np.nan,
        "Parameters": np.nan,
    }


def benchmark(model_types=model_types, seq_len=sequence_length,
              num_runs=num_runs, num_warmup=num_warmup,
              settle_time=settle_time, hidden_dim=hidden_dim):
    """Run the runtime/memory/FLOPs benchmark for each model at one length."""
    results = []
    for cell_type in model_types:
        # Release the previous model and let the device settle before timing.
        tf.keras.backend.clear_session()
        gc.collect()
        if settle_time > 0:
            time.sleep(settle_time)

        print(f"\nBenchmarking {cell_type}...")
        try:
            model = build_model(cell_type, seq_len=seq_len,
                                hidden_dim=hidden_dim)
            (mean_rt, std_rt, throughput, mean_mem, std_mem, params,
             flops) = measure_runtime_and_memory(
                model, num_runs=num_runs, num_warmup=num_warmup,
                seq_len=seq_len, hidden_dim=hidden_dim)
        except Exception as e:
            print(f"    Model '{cell_type}' FAILED: "
                  f"{type(e).__name__}: {e}")
            results.append(_empty_row(cell_type, seq_len, hidden_dim))
            continue

        results.append({
            "Model name": cell_type,
            "Sequence Length (n)": seq_len,
            "Hidden Dim (k)": hidden_dim,
            "Mean Runtime (s)": round(float(mean_rt), 4),
            "Std Dev (s)": round(float(std_rt), 4),
            "Throughput (seq/s)": round(float(throughput), 2),
            "Mean Memory (MB)": round(float(mean_mem), 2),
            "Std Memory (MB)": round(float(std_mem), 2),
            "Total FLOPs": int(flops) if flops is not None else np.nan,
            "Parameters": params,
        })
    return pd.DataFrame(results)


def sweep_sequence_lengths(seq_lengths=seq_lengths, model_types=model_types,
                           hidden_dim=hidden_dim, num_runs=num_runs,
                           num_warmup=num_warmup, settle_time=settle_time):
    """Run the benchmark for every sequence length in ``seq_lengths``."""
    frames = []
    for seq_len in seq_lengths:
        print(f"\n{'=' * 60}\nSequence length: {seq_len}\n{'=' * 60}")
        df = benchmark(model_types=model_types, seq_len=seq_len,
                       num_runs=num_runs, num_warmup=num_warmup,
                       settle_time=settle_time, hidden_dim=hidden_dim)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _plot_metric_sweep(df, metric_col, std_col, ylabel, title, filename,
                       out_dir=plot_dir):
    """Plot one metric (mean +/- std) versus sequence length for all models."""
    os.makedirs(out_dir, exist_ok=True)
    models = list(dict.fromkeys(df["Model name"]))
    colors = (list(colormaps["tab20"].colors)
              + list(colormaps["tab20b"].colors))

    plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
    for i, model in enumerate(models):
        sub = df[df["Model name"] == model].dropna(subset=[metric_col])
        if sub.empty:
            continue
        sub = sub.sort_values("Sequence Length (n)")
        x = sub["Sequence Length (n)"].to_numpy(dtype=float)
        mean = sub[metric_col].to_numpy(dtype=float)
        std = sub[std_col].fillna(0.0).to_numpy(dtype=float)
        color = colors[i % len(colors)]
        plt.plot(x, mean, marker='o', color=color, label=model)
        plt.fill_between(x, np.maximum(mean - std, 1e-3), mean + std,
                         color=color, alpha=0.2, linewidth=0)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Seq Length")
    plt.ylabel(ylabel)
    plt.title(title, pad=2)
    plt.legend(frameon=False, loc="best")
    plt.tight_layout(pad=0.3)

    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {out_path}")
    return out_path


def plot_scalability(df, out_dir=plot_dir):
    """Plot memory and runtime scalability with all models on the same axes."""
    return [
        _plot_metric_sweep(
            df, "Mean Memory (MB)", "Std Memory (MB)",
            "Memory usage (MB)", "Memory vs Seq Length",
            "memory_vs_seqlen_all_models.png", out_dir=out_dir),
        _plot_metric_sweep(
            df, "Mean Runtime (s)", "Std Dev (s)",
            "Runtime (s)", "Runtime vs Seq Length",
            "runtime_vs_seqlen_all_models.png", out_dir=out_dir),
    ]


TABLE_COLUMNS = [
    "Model name",
    "Parameters",
    "Total FLOPs",
    "Mean Runtime (s)",
    "Std Dev (s)",
    "Throughput (seq/s)",
    "Mean Memory (MB)",
    "Std Memory (MB)",
]


def export_metric_tables(df, out_dir=stat_dir):
    """Export per-length metric tables as CSV, Markdown and LaTeX."""
    os.makedirs(out_dir, exist_ok=True)

    def md_num(v, nd=2):
        return "—" if pd.isna(v) else f"{float(v):.{nd}f}"

    def md_int(v):
        return "—" if pd.isna(v) else f"{int(round(float(v))):,}"

    def tex_num(v, nd=2):
        return "--" if pd.isna(v) else f"{float(v):.{nd}f}"

    def tex_int(v):
        return "--" if pd.isna(v) else str(int(round(float(v))))

    def tex_escape(s):
        s = str(s)
        for ch, rep in [("\\", r"\textbackslash{}"), ("_", r"\_"),
                        ("&", r"\&"), ("%", r"\%"), ("#", r"\#")]:
            s = s.replace(ch, rep)
        return s

    seq_lengths = sorted(df["Sequence Length (n)"].dropna().unique())
    md_lines = ["# Runtime, memory and compute metrics by sequence length", ""]
    tex_lines = ["% Generated by runtime.py export_metric_tables", ""]
    csv_paths = []

    for seq_len in seq_lengths:
        sub = df[df["Sequence Length (n)"] == seq_len]
        seq_label = int(seq_len) if float(seq_len).is_integer() else seq_len
        hidden = sub["Hidden Dim (k)"].dropna()
        hidden = int(hidden.iloc[0]) if len(hidden) else hidden_dim
        table = sub[TABLE_COLUMNS]

        csv_path = os.path.join(
            out_dir, f"runtime_memory_table_seq{seq_label}.csv")
        table.to_csv(csv_path, index=False)
        csv_paths.append(csv_path)

        md_lines += [
            f"## Sequence length n = {seq_label}, hidden dim k = {hidden}",
            "",
            "| Model | Parameters | Total FLOPs | Runtime (s) | Std (s) | "
            "Throughput (seq/s) | Memory (MB) | Memory Std (MB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, row in table.iterrows():
            md_lines.append("| " + " | ".join([
                str(row["Model name"]),
                md_int(row["Parameters"]),
                md_int(row["Total FLOPs"]),
                md_num(row["Mean Runtime (s)"], 4),
                md_num(row["Std Dev (s)"], 4),
                md_num(row["Throughput (seq/s)"], 2),
                md_num(row["Mean Memory (MB)"], 2),
                md_num(row["Std Memory (MB)"], 2),
            ]) + " |")
        md_lines.append("")

        tex_lines += [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{Scalability metrics at sequence length $n = {seq_label}$"
            rf" and hidden dimension $k = {hidden}$.}}",
            rf"\label{{tab:scalability_seq{seq_label}}}",
            r"\begin{tabular}{lrrrrrrr}",
            r"\hline",
            r"Model & Params & FLOPs & Runtime (s) & Std (s) & "
            r"Throughput & Mem (MB) & Mem Std (MB) \\",
            r"\hline",
        ]
        for _, row in table.iterrows():
            tex_lines.append(" & ".join([
                tex_escape(row["Model name"]),
                tex_int(row["Parameters"]),
                tex_int(row["Total FLOPs"]),
                tex_num(row["Mean Runtime (s)"], 4),
                tex_num(row["Std Dev (s)"], 4),
                tex_num(row["Throughput (seq/s)"], 2),
                tex_num(row["Mean Memory (MB)"], 2),
                tex_num(row["Std Memory (MB)"], 2),
            ]) + r" \\")
        tex_lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

    md_path = os.path.join(out_dir, "runtime_memory_tables.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    tex_path = os.path.join(out_dir, "runtime_memory_tables.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))
    print(f"Saved metric tables:\n  {md_path}\n  {tex_path}")
    return csv_paths, md_path, tex_path


def main():
    os.makedirs(stat_dir, exist_ok=True)
    sweep_df = sweep_sequence_lengths()
    csv_path = os.path.join(stat_dir, "runtime_memory_seqlen_sweep.csv")
    sweep_df.to_csv(csv_path, index=False)
    print(f"\nSaved sweep results to {csv_path}")
    print("\n=== Sequence-Length Sweep Results ===")
    print(sweep_df.to_string(index=False))
    plot_scalability(sweep_df)
    export_metric_tables(sweep_df)


if __name__ == "__main__":
    main()

