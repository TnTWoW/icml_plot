import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
import datasets
import os
import pickle

# -------------------
# 数据准备
# -------------------
math_data_path = '/ossfs/workspace/dataset/math'
code_data_path = '/ossfs/workspace/dataset/code'
qa_data_path = '/ossfs/workspace/dataset/qa'
gsm = datasets.load_dataset(os.path.join(math_data_path, 'GSM8k'))['test']['question']
math = datasets.load_dataset(os.path.join(math_data_path, 'MATH500'))['test']['problem']
humaneval =  datasets.load_dataset(os.path.join(code_data_path, 'humaneval'))['test']['prompt']
livecodebench = datasets.load_dataset(os.path.join(code_data_path, 'Livecodebench'))['test']['question_content']
mmlu = datasets.load_dataset(os.path.join(qa_data_path, 'mmlu'))['test']['question'][:2000]

all_data = {
  "Math": gsm+math,
  "Code": humaneval+livecodebench,
  "Qa": mmlu
}


import numpy as np
from scipy.spatial.distance import jensenshannon
from itertools import combinations

# -------------------
# 计算每个领域下两个模型分布的 JS divergence
# -------------------
def compute_js_divergence(all_results, domain_list=None):
    if domain_list is None:
        domain_list = list(next(iter(all_results.values())).keys())  # 获取领域名称
    js_matrix = {}
    for domain in domain_list:
        models = list(all_results.keys())
        js_matrix[domain] = {}
        # 找到该领域所有专家ID的全集
        all_experts = sorted(set().union(*[all_results[m][domain].keys() for m in models]))
        # 将每个模型分布转换为概率向量
        prob_vectors = {}
        for m in models:
            counts = all_results[m][domain]
            freqs = np.array([counts.get(e, 0) for e in all_experts], dtype=np.float64)
            if freqs.sum() == 0:
                probs = np.ones_like(freqs) / len(freqs)  # 避免除0
            else:
                probs = freqs / freqs.sum()
            prob_vectors[m] = probs
        
        # 计算两两 JS divergence
        for m1, m2 in combinations(models, 2):
            js = jensenshannon(prob_vectors[m1], prob_vectors[m2], base=2)
            js_matrix[domain][f"{m1} vs {m2}"] = js
    return js_matrix

# -------------------
# 定义函数：收集一个模型的专家分布
# -------------------
def collect_expert_usage(model_path, data_dict, batch_size=8):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="cuda",
        trust_remote_code=True,
        output_router_logits=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    expert_usage = defaultdict(list)

    def router_hook(module, input, output):
        if isinstance(output, tuple) and len(output) > 1:
            router_logits = output[2]  # [batch, seq_len, num_experts]
            topk = torch.argmax(router_logits, dim=-1).detach().cpu().numpy()
            for tok_experts in topk.reshape(-1):
                expert_usage[module].append(int(tok_experts))

    for name, module in model.named_modules():
        if "mlp.gate" in name and 'experts' not in name and 'proj' not in name:
            module.register_forward_hook(router_hook)

    results = {}
    for domain, samples in data_dict.items():
        expert_usage.clear()
        for i in range(0, len(samples), batch_size):
            batch_texts = samples[i:i+batch_size]
            inputs = tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                _ = model(**inputs)
        # 聚合统计
        domain_expert_counts = Counter()
        for k, v in expert_usage.items():
            domain_expert_counts.update(v)
        results[domain] = domain_expert_counts
    return results

# -------------------
# 对多个模型跑
# -------------------
model_list = {
    "all_data": "/ossfs/workspace/all_data_ckpt",
    "wo_code": "/ossfs/workspace/wo_code_ckpt",
    "math_wo_code": "/ossfs/workspace/math_wo_code_ckpt",
    "wo_math": "/ossfs/workspace/wo_math_ckpt"
}

all_results = {}
file_path = "moe_expert_routing_results.pkl"

if os.path.exists(file_path):
    print("Loading existing results...")
    with open(file_path, "rb") as f:
        all_results = pickle.load(f)
    print("Results loaded successfully.")
    
# If the file doesn't exist, or you need to process more data
else:
    print("File not found. Starting a new run...")
    for model_name, model_path in model_list.items():
        print(f"Processing {model_name} ...")
        # Assuming collect_expert_usage is a function you've defined
        all_results[model_name] = collect_expert_usage(model_path, all_data)
    
    # Save the complete results AFTER the loop finishes
    with open(file_path, "wb") as f:
        pickle.dump(all_results, f)
    print("All results saved to file.")




import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from itertools import combinations
from matplotlib import font_manager, ticker
from matplotlib.colors import TwoSlopeNorm

# --------------------
# 2. 可视化设置
# --------------------
MODEL_NAME_MAP = {
    "all_data": "full data",
    "math_wo_code": "w/o cog",
    "wo_code": "w/o code",
    "wo_math": "w/o math",
}
MODEL_ORDER = ["full data", "w/o cog", "w/o code", "w/o math"]
BASELINE_MODEL = "full data"
TOP_SHIFTED_EXPERTS = 20
DOMAIN_TITLES = {
    "Math": "Math",
    "Code": "Code",
    "Qa": "QA",
}

for old_name, display_name in MODEL_NAME_MAP.items():
    if old_name in all_results:
        all_results[display_name] = all_results.pop(old_name)

models = [m for m in MODEL_ORDER if m in all_results]
models.extend([m for m in all_results if m not in models])
all_results = {m: all_results[m] for m in models}
domains = list(all_data.keys())

if BASELINE_MODEL not in all_results:
    raise ValueError(f"Expected baseline model '{BASELINE_MODEL}' in all_results.")

PROJECT_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
FIG_DIR = PROJECT_ROOT / "fig"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def configure_plot_style():
    font_dir = PROJECT_ROOT / "canvas-design" / "canvas-fonts"
    for font_name in [
        "WorkSans-Regular.ttf",
        "WorkSans-Bold.ttf",
        "RedHatMono-Regular.ttf",
        "RedHatMono-Bold.ttf",
    ]:
        font_path = font_dir / font_name
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))

    sns.set_theme(style="white", rc={"axes.grid": False})
    plt.rcParams.update({
        "font.family": ["Work Sans", "DejaVu Sans"],
        "font.sans-serif": ["Work Sans", "DejaVu Sans", "Arial"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#2b2b2b",
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def probability_vector(counts, experts):
    freqs = np.array([counts.get(e, 0) for e in experts], dtype=np.float64)
    total = freqs.sum()
    if total == 0:
        return np.zeros_like(freqs)
    return freqs / total


def domain_probabilities(domain):
    experts = sorted(set().union(*[
        set(res.get(domain, {}).keys()) for res in all_results.values()
    ]))
    probabilities = {
        model_name: probability_vector(all_results[model_name][domain], experts)
        for model_name in models
    }
    return experts, probabilities


def ablation_models():
    return [m for m in models if m != BASELINE_MODEL]


def shifted_experts(domain, top_k=None):
    experts, probabilities = domain_probabilities(domain)
    rows = ablation_models()
    delta = np.vstack([
        probabilities[m] - probabilities[BASELINE_MODEL] for m in rows
    ])
    shift_score = np.max(np.abs(delta), axis=0)
    ranked_idx = np.argsort(-shift_score)
    if top_k is not None:
        ranked_idx = ranked_idx[:top_k]
    return [experts[i] for i in ranked_idx]


def delta_matrix(domain, selected_experts):
    experts, probabilities = domain_probabilities(domain)
    expert_to_idx = {expert_id: i for i, expert_id in enumerate(experts)}
    selected_idx = [expert_to_idx[e] for e in selected_experts]
    rows = ablation_models()
    matrix = np.vstack([
        (probabilities[m] - probabilities[BASELINE_MODEL])[selected_idx]
        for m in rows
    ])
    return rows, selected_experts, matrix


def selected_delta_values(selected_by_domain):
    values = []
    for domain, selected_experts in selected_by_domain.items():
        _, _, matrix = delta_matrix(domain, selected_experts)
        values.append(np.abs(matrix).ravel())
    values = np.concatenate(values) if values else np.array([0.0])
    return max(float(values.max()), 1e-6)


def js_matrix_for_domain(domain):
    matrix = np.zeros((len(models), len(models)))
    for i, m1 in enumerate(models):
        for j, m2 in enumerate(models):
            if i == j:
                continue
            pair_name = f"{m1} vs {m2}"
            pair_name_rev = f"{m2} vs {m1}"
            matrix[i, j] = js_results[domain].get(
                pair_name,
                js_results[domain].get(pair_name_rev, 0.0),
            )
    return matrix


def format_expert_labels(experts, tick_every=1):
    labels = []
    for i, expert_id in enumerate(experts):
        labels.append(f"E{expert_id}" if i % tick_every == 0 else "")
    return labels


def draw_delta_heatmap(
    ax,
    domain,
    selected_experts,
    norm,
    cmap,
    show_ylabels=True,
    tick_every=1,
):
    rows, experts, matrix = delta_matrix(domain, selected_experts)
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=cmap,
        norm=norm,
        cbar=False,
        linewidths=0.35,
        linecolor="#f6f3ec",
        xticklabels=format_expert_labels(experts, tick_every=tick_every),
        yticklabels=rows if show_ylabels else False,
        rasterized=True,
    )
    ax.set_title(DOMAIN_TITLES.get(domain, domain), fontweight="bold", pad=6)
    ax.set_xlabel("Shift-ranked experts", labelpad=4)
    ax.set_ylabel("Ablation" if show_ylabels else "")
    ax.tick_params(axis="both", length=0)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha="center")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_edgecolor("#d8d2c5")


def draw_js_heatmap(ax, domain, js_cmap, show_ylabels=True):
    matrix = js_matrix_for_domain(domain)
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=js_cmap,
        vmin=0,
        vmax=max(float(matrix.max()), 1e-6),
        annot=True,
        fmt=".3f",
        cbar=False,
        square=True,
        linewidths=0.55,
        linecolor="#f6f3ec",
        xticklabels=models,
        yticklabels=models if show_ylabels else False,
        annot_kws={"size": 6.7, "fontfamily": "Red Hat Mono"},
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="both", length=0)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_edgecolor("#d8d2c5")


def add_delta_colorbar(fig, axes, norm, cmap, pad=0.08):
    scalar_mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar_mappable.set_array([])
    cbar = fig.colorbar(
        scalar_mappable,
        ax=np.ravel(axes).tolist(),
        orientation="horizontal",
        fraction=0.045,
        pad=pad,
        aspect=42,
    )
    cbar.set_label("Routing shift vs full data (percentage points)", labelpad=3)
    cbar.ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{x * 100:+.1f}")
    )
    cbar.outline.set_linewidth(0.4)
    cbar.ax.tick_params(length=2, width=0.4, labelsize=6.5)
    return cbar


def save_figure(fig, output_path):
    fig.savefig(output_path, bbox_inches="tight")
    print(f"Saved figure to {output_path}")
    plt.close(fig)


configure_plot_style()

js_results = compute_js_divergence(all_results, domains)
for domain, v in js_results.items():
    print(f"Domain: {domain}")
    for pair, js in v.items():
        print(f"  {pair}: {js:.4f}")

delta_cmap = sns.diverging_palette(230, 18, s=88, l=55, center="light", as_cmap=True)
js_cmap = sns.light_palette("#315f72", as_cmap=True)

# --------------------
# 3. 主图：top-20 shifted experts + JS divergence
# --------------------
top20_by_domain = {
    domain: shifted_experts(domain, top_k=TOP_SHIFTED_EXPERTS)
    for domain in domains
}
top20_vmax = selected_delta_values(top20_by_domain)
top20_norm = TwoSlopeNorm(vcenter=0.0, vmin=-top20_vmax, vmax=top20_vmax)

fig, axes = plt.subplots(
    2,
    len(domains),
    figsize=(7.2, 4.75),
    constrained_layout=True,
    gridspec_kw={"height_ratios": [1.0, 1.05]},
)

for col, domain in enumerate(domains):
    draw_delta_heatmap(
        axes[0, col],
        domain,
        top20_by_domain[domain],
        top20_norm,
        delta_cmap,
        show_ylabels=(col == 0),
        tick_every=1,
    )
    draw_js_heatmap(
        axes[1, col],
        domain,
        js_cmap,
        show_ylabels=(col == 0),
    )

axes[0, 0].text(
    -0.28,
    1.14,
    "A  Top-20 expert shifts",
    transform=axes[0, 0].transAxes,
    fontsize=8.5,
    fontweight="bold",
    ha="left",
    va="bottom",
)
axes[1, 0].text(
    -0.28,
    1.13,
    "B  Distributional divergence",
    transform=axes[1, 0].transAxes,
    fontsize=8.5,
    fontweight="bold",
    ha="left",
    va="bottom",
)
add_delta_colorbar(fig, axes[0, :], top20_norm, delta_cmap, pad=0.10)
save_figure(fig, FIG_DIR / "moe_expert_distribution_and_js.pdf")

# --------------------
# 4. 附录图：all-64 shifted experts
# --------------------
all64_by_domain = {
    domain: shifted_experts(domain, top_k=None)
    for domain in domains
}
all64_vmax = selected_delta_values(all64_by_domain)
all64_norm = TwoSlopeNorm(vcenter=0.0, vmin=-all64_vmax, vmax=all64_vmax)

fig, axes = plt.subplots(
    1,
    len(domains),
    figsize=(8.2, 2.25),
    constrained_layout=True,
)
if len(domains) == 1:
    axes = np.array([axes])

for col, domain in enumerate(domains):
    draw_delta_heatmap(
        axes[col],
        domain,
        all64_by_domain[domain],
        all64_norm,
        delta_cmap,
        show_ylabels=(col == 0),
        tick_every=4,
    )

fig.suptitle(
    "All 64 experts sorted by maximum routing shift within each domain",
    fontsize=8.8,
    fontweight="bold",
    y=1.02,
)
add_delta_colorbar(fig, axes, all64_norm, delta_cmap, pad=0.18)
save_figure(fig, FIG_DIR / "moe_expert_shift_all64_appendix.pdf")
