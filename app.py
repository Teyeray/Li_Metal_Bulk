"""
Electrolyte Agent - Streamlit Frontend
锂离子电池电解质研究平台
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import subprocess
import threading
import time
import warnings
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Electrolyte Agent | 电解质研究平台",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LIBRARY_PATH = os.path.join(BASE_DIR, "electrolytes_library.json")
MSD_PATH = os.path.join(BASE_DIR, "msd_results.json")
SUMMARY_PATH = os.path.join(BASE_DIR, "final_summary.json")
DATASET_PATH = os.path.join(BASE_DIR, "results", "electrolyte_ml_dataset.csv")
REPORT_PATH = os.path.join(BASE_DIR, "results", "analysis_report.md")


# ── Data loaders (cached) ─────────────────────────────────────────────────────
@st.cache_data
def load_library():
    with open(LIBRARY_PATH) as f:
        return json.load(f)


@st.cache_data
def load_msd():
    with open(MSD_PATH) as f:
        return json.load(f)


@st.cache_data
def load_summary():
    with open(SUMMARY_PATH) as f:
        return json.load(f)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATASET_PATH)


@st.cache_data
def build_results_df():
    """Merge transport + structural data into one flat DataFrame."""
    msd = load_msd()
    summary = load_summary()
    library = load_library()

    # Build density / CN lookup from summary
    density_map = {}
    cn_map = {}
    for item in summary:
        run_id = item["Run"]
        density_map[run_id] = item["Density"]
        cn_flat = {}
        for pair, vals in item.get("CN_Results", {}).items():
            cn_flat[pair] = vals.get("CN_first_shell", np.nan)
        cn_map[run_id] = cn_flat

    formulations = library["formulations"]

    rows = []
    for i, (run_id, transport) in enumerate(msd.items()):
        run_num = int(run_id.split("_")[1])
        name = formulations[run_num]["name"] if run_num < len(formulations) else run_id
        f_data = formulations[run_num] if run_num < len(formulations) else {}
        components = f_data.get("composition_weight_percent", f_data.get("molar_ratio", {}))

        row = {
            "run_id": run_id,
            "run_num": run_num,
            "name": name,
            "components": ", ".join(components.keys()),
            "density_g_mL": density_map.get(run_id, np.nan),
            "D_Li_cm2s": transport["D_Li"],
            "D_anion_cm2s": transport["D_anion"],
            "t_Li": transport["t_Li"],
        }
        # Add CN values
        for pair, cn in cn_map.get(run_id, {}).items():
            row[f"CN_{pair}"] = cn

        rows.append(row)

    df = pd.DataFrame(rows).sort_values("run_num").reset_index(drop=True)
    df["D_Li_1e7"] = df["D_Li_cm2s"] * 1e7
    df["D_anion_1e7"] = df["D_anion_cm2s"] * 1e7
    return df


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔋 Electrolyte Agent")
    st.caption("锂离子电池电解质研究平台")
    st.divider()

    tab_choice = st.radio(
        "导航 Navigation",
        [
            "📚 电解质库",
            "🖥️ MD 运行管理",
            "📊 模拟结果",
            "🧠 代理模型预测",
            "⚗️ 溶剂化结构",
            "📄 分析报告",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("HKRI-SciComp | Electrolyte Agent")


# ══════════════════════════════════════════════════════════════════════════════
# Tab 1 — 电解质库
# ══════════════════════════════════════════════════════════════════════════════
if tab_choice == "📚 电解质库":
    st.title("📚 电解质配方库")
    st.caption("浏览所有 25 种电解质配方及其成分信息")

    library = load_library()
    formulations = library["formulations"]
    metadata = library["components_metadata"]

    # ── Filter bar
    col_search, col_filter = st.columns([3, 1])
    with col_search:
        query = st.text_input("🔍 搜索配方名称或成分", placeholder="e.g. LiFSI, S5, HCE...")
    with col_filter:
        salt_filter = st.selectbox("按盐筛选", ["全部", "LiFSI", "LiPF6", "LiBF4"])

    # Build table
    rows = []
    for i, f in enumerate(formulations):
        comps = list(f.get("composition_weight_percent", f.get("molar_ratio", {})).keys())
        rows.append(
            {
                "编号": f"run_{i:02d}",
                "配方名称": f["name"],
                "成分": " / ".join(comps),
                "摩尔数/100g": round(f["total_moles_per_100g"], 4) if "total_moles_per_100g" in f else "—",
                "成分数": len(comps),
            }
        )
    table_df = pd.DataFrame(rows)

    if query:
        mask = (
            table_df["配方名称"].str.contains(query, case=False, na=False)
            | table_df["成分"].str.contains(query, case=False, na=False)
        )
        table_df = table_df[mask]
    if salt_filter != "全部":
        table_df = table_df[table_df["成分"].str.contains(salt_filter)]

    st.dataframe(table_df, width="stretch", hide_index=True)
    st.caption(f"显示 {len(table_df)} / 25 条配方")

    # ── Component detail
    st.divider()
    st.subheader("🔬 成分详情")
    selected_idx = st.selectbox(
        "选择配方查看详情",
        range(len(formulations)),
        format_func=lambda i: f"run_{i:02d} — {formulations[i]['name']}",
    )
    f = formulations[selected_idx]

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**配方名称**: `{f['name']}`")
        total_moles = f.get("total_moles_per_100g")
        if total_moles:
            st.markdown(f"**总摩尔量 (per 100g)**: `{total_moles:.4f}`")

        wt_pct = f.get("composition_weight_percent", {})
        molar = f.get("molar_ratio", {})
        all_comps = list(wt_pct.keys()) if wt_pct else list(molar.keys())
        wt_df = pd.DataFrame(
            {
                "成分": all_comps,
                "重量百分比 (%)": [wt_pct.get(k, "—") for k in all_comps],
                "摩尔比": [molar.get(k, 0) for k in all_comps],
            }
        )
        st.dataframe(wt_df, width="stretch", hide_index=True)

    with col_b:
        # Pie chart of molar ratio
        fig = px.pie(
            values=list(f["molar_ratio"].values()),
            names=list(f["molar_ratio"].keys()),
            title="摩尔比组成",
            hole=0.35,
            color_discrete_sequence=px.colors.qualitative.Set3,
        )
        fig.update_layout(margin=dict(t=40, b=0, l=0, r=0), height=300)
        st.plotly_chart(fig, width="stretch")

    # SMILES
    st.subheader("🧬 SMILES 字符串")
    smiles_data = []
    for comp in all_comps:
        smiles_data.append(
            {
                "成分": comp,
                "SMILES": metadata["smiles"].get(comp, "—"),
                "分子量 (g/mol)": metadata["mw"].get(comp, "—"),
            }
        )
    st.dataframe(pd.DataFrame(smiles_data), width="stretch", hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# Tab MD — MD 运行管理
# ══════════════════════════════════════════════════════════════════════════════
elif tab_choice == "🖥️ MD 运行管理":
    st.title("🖥️ MD 运行管理")
    st.caption("配置生成 → MD 模拟 → 结果分析 → 数据集构建 完整 Pipeline")

    CONDA_ENV = "omm"  # conda 环境名
    PYTHON = f"/Users/ray/miniforge3/envs/{CONDA_ENV}/bin/python"

    # ── Helper: run script and stream output ─────────────────────────────────
    def run_script(script_path: str, output_box, extra_env: dict = None):
        """Run a Python script in BASE_DIR, stream stdout/stderr to output_box."""
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        proc = subprocess.Popen(
            [PYTHON, script_path],
            cwd=BASE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        collected = []
        for line in proc.stdout:
            collected.append(line)
            output_box.code("".join(collected), language="bash")
        proc.wait()
        return proc.returncode, "".join(collected)

    # ── Helper: scan run directories status ──────────────────────────────────
    def scan_runs():
        rows = []
        library = load_library()
        formulations = library["formulations"]
        for i, form in enumerate(formulations):
            name = form["name"]
            run_name = f"run_{i:02d}_{name.replace('/', '_').replace(':', '_').replace(' ', '_').replace('?', '')}"
            run_path = os.path.join(BASE_DIR, run_name)
            config_path = os.path.join(run_path, "config.json")
            params_dir = os.path.join(run_path, "params")
            nvt_path = os.path.join(run_path, "transport_results", "nvt.dcd")
            npt_path = os.path.join(run_path, "transport_results", "npt.dcd")
            npt_state = os.path.join(run_path, "transport_results", "npt_state.csv")

            rows.append({
                "编号": f"run_{i:02d}",
                "配方名称": name,
                "配置文件 config.json": "✅" if os.path.exists(config_path) else "❌",
                "力场参数 params/": "✅" if os.path.exists(params_dir) else "❌",
                "NVT 轨迹": "✅" if os.path.exists(nvt_path) else "❌",
                "NPT 轨迹": "✅" if os.path.exists(npt_path) else "❌",
                "NPT 状态 CSV": "✅" if os.path.exists(npt_state) else "❌",
            })
        return pd.DataFrame(rows)

    # ══ Pipeline 状态总览 ═════════════════════════════════════════════════════
    st.subheader("📋 Pipeline 状态总览")
    status_df = scan_runs()

    # Summary metrics
    n_config = (status_df["配置文件 config.json"] == "✅").sum()
    n_params = (status_df["力场参数 params/"] == "✅").sum()
    n_nvt   = (status_df["NVT 轨迹"] == "✅").sum()
    n_npt   = (status_df["NPT 轨迹"] == "✅").sum()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("配置已生成", f"{n_config}/25")
    m2.metric("力场参数就绪", f"{n_params}/25")
    m3.metric("NVT 轨迹", f"{n_nvt}/25")
    m4.metric("NPT 轨迹", f"{n_npt}/25")

    with st.expander("查看各 run 详细状态", expanded=False):
        st.dataframe(status_df, width="stretch", hide_index=True)

    st.divider()

    # ══ Step 1: 生成配置 ══════════════════════════════════════════════════════
    st.subheader("Step 1 — 生成 MD 配置文件")
    st.markdown("""
运行 `setup_md_runs.py`，为所有 25 个配方生成 `run_XX/config.json`。

**可调参数**（修改后点击生成）：
""")

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        target_atoms = st.number_input("目标原子数 TARGET_ATOMS", min_value=1000, max_value=50000,
                                       value=10000, step=1000,
                                       help="每个模拟盒子的目标原子总数，越大越精确但越慢")
        temperature = st.number_input("模拟温度 (K)", min_value=200, max_value=400,
                                      value=298, step=1)

    with col_s2:
        st.info("""
**setup_md_runs.py 做什么？**
- 读取 `electrolytes_library.json` 中的 25 个配方
- 根据摩尔比和 SMILES 计算各分子数量
- 自动平衡阴阳离子电荷
- 为每个 run 写入 `config.json`
        """)

    if st.button("🚀 生成配置文件", type="primary"):
        # Patch TARGET_ATOMS and temperature if different from default
        setup_script = os.path.join(BASE_DIR, "setup_md_runs.py")
        output_area = st.empty()
        with st.spinner("正在生成配置..."):
            # Write a temp wrapper that overrides the constants
            tmp_script = os.path.join(BASE_DIR, "_tmp_setup.py")
            with open(setup_script) as fs:
                src = fs.read()
            src = src.replace("TARGET_ATOMS = 10000", f"TARGET_ATOMS = {target_atoms}")
            src = src.replace('"temperature": 298', f'"temperature": {temperature}')
            with open(tmp_script, "w") as ft:
                ft.write(src)
            rc, out = run_script(tmp_script, output_area)
            os.remove(tmp_script)
        if rc == 0:
            st.success("✅ 配置文件生成完成！")
        else:
            st.error(f"❌ 生成失败 (exit code {rc})，请检查环境依赖（bytemol 等）")
        st.rerun()

    st.divider()

    # ══ Step 2: MD 模拟提示 ═══════════════════════════════════════════════════
    st.subheader("Step 2 — 运行 OpenMM MD 模拟")

    st.info("""
**此步骤在 Streamlit 外部运行**，需要在终端手动执行（通常耗时数小时）：

```bash
conda activate omm
# 对每个 run_XX 目录运行你的 OpenMM 模拟脚本，例如：
python run_simulation.py run_00_LiFSI_DME_TTE/
```

模拟完成后，每个 `run_XX/transport_results/` 下应生成：
- `nvt.dcd` — NVT 轨迹（用于扩散系数计算）
- `npt.dcd` + `npt_state.csv` — NPT 轨迹（用于密度计算）
""")

    if n_nvt > 0 or n_npt > 0:
        st.success(f"检测到 {n_nvt} 个 NVT 轨迹 / {n_npt} 个 NPT 轨迹已就绪，可进行 Step 3 分析。")

    st.divider()

    # ══ Step 3: 分析脚本 ══════════════════════════════════════════════════════
    st.subheader("Step 3 — 运行分析脚本")

    script_cards = [
        {
            "label": "3a — 计算扩散系数 & t_Li⁺",
            "desc": "运行 `calc_msd.py`：读取 NVT/NPT 轨迹，计算 D_Li、D_anion、t_Li，写入 `msd_results.json`。\n\n**依赖**：MDAnalysis、轨迹文件 nvt.dcd",
            "script": "calc_msd.py",
            "key": "run_msd",
            "needs_traj": True,
        },
        {
            "label": "3b — 提取 NPT 密度",
            "desc": "运行 `analyze_results.py`：从 `npt_state.csv` 提取平均密度，写入 `summary_results.csv`。\n\n**依赖**：npt_state.csv 文件",
            "script": "analyze_results.py",
            "key": "run_density",
            "needs_traj": False,
        },
        {
            "label": "3c — 构建 ML 数据集",
            "desc": "运行 `build_training_dataset.py`：合并结构 + 传输数据，生成 `results/electrolyte_ml_dataset.csv`。\n\n**依赖**：final_summary.json、msd_results.json",
            "script": "build_training_dataset.py",
            "key": "run_dataset",
            "needs_traj": False,
        },
        {
            "label": "3d — 训练代理模型",
            "desc": "运行 `train_surrogate_model.py`：训练随机森林，生成 `results/surrogate_model_analysis.png`。\n\n**依赖**：electrolyte_ml_dataset.csv",
            "script": "train_surrogate_model.py",
            "key": "run_model",
            "needs_traj": False,
        },
        {
            "label": "3e — 生成分析报告",
            "desc": "运行 `generate_report.py`：生成 `results/analysis_report.md` Markdown 报告。\n\n**依赖**：final_summary.json、msd_results.json",
            "script": "generate_report.py",
            "key": "run_report",
            "needs_traj": False,
        },
    ]

    for card in script_cards:
        with st.expander(f"**{card['label']}**", expanded=False):
            st.markdown(card["desc"])
            script_path = os.path.join(BASE_DIR, card["script"])
            if not os.path.exists(script_path):
                st.warning(f"脚本不存在: `{card['script']}`")
                continue

            if card["needs_traj"] and n_nvt == 0:
                st.warning("⚠️ 未检测到 NVT 轨迹文件，请先完成 Step 2。")

            btn_col, _ = st.columns([1, 3])
            if btn_col.button(f"▶ 运行 {card['script']}", key=card["key"]):
                out_box = st.empty()
                with st.spinner(f"正在运行 {card['script']}..."):
                    rc, output = run_script(script_path, out_box)
                if rc == 0:
                    st.success(f"✅ {card['script']} 完成！")
                    # Clear model cache so results reload
                    st.cache_resource.clear()
                    st.cache_data.clear()
                else:
                    st.error(f"❌ 运行失败 (exit code {rc})")

    st.divider()

    # ══ 单独运行某个 run ══════════════════════════════════════════════════════
    st.subheader("🎯 单独分析指定 Run")
    st.markdown("若只需对某个 run 重新计算 MSD，可在此单独运行。")

    run_dirs_exist = sorted([
        d for d in os.listdir(BASE_DIR)
        if d.startswith("run_") and os.path.isdir(os.path.join(BASE_DIR, d))
    ])

    if run_dirs_exist:
        selected_run_dir = st.selectbox("选择 Run 目录", run_dirs_exist)
        run_full_path = os.path.join(BASE_DIR, selected_run_dir)

        # Show files in this run
        files_info = []
        for fname in ["config.json", "params/solvent_salt.gro",
                      "transport_results/nvt.dcd", "transport_results/npt.dcd",
                      "transport_results/npt_state.csv"]:
            fpath = os.path.join(run_full_path, fname)
            size = f"{os.path.getsize(fpath) / 1024:.1f} KB" if os.path.exists(fpath) else "—"
            files_info.append({"文件": fname, "状态": "✅" if os.path.exists(fpath) else "❌", "大小": size})
        st.dataframe(pd.DataFrame(files_info), width="stretch", hide_index=True)

        # Show config if exists
        config_p = os.path.join(run_full_path, "config.json")
        if os.path.exists(config_p):
            with st.expander("查看 config.json"):
                with open(config_p) as cf:
                    st.json(json.load(cf))
    else:
        st.info("尚未生成任何 run 目录，请先执行 Step 1。")

# ══════════════════════════════════════════════════════════════════════════════
# Tab 2 — 模拟结果
# ══════════════════════════════════════════════════════════════════════════════
elif tab_choice == "📊 模拟结果":
    st.title("📊 MD 模拟结果")
    st.caption("密度、扩散系数与锂离子迁移数综合展示")

    df = build_results_df()

    # ── KPI cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("最高 t_Li⁺", f"{df['t_Li'].max():.3f}", f"run_{df.loc[df['t_Li'].idxmax(),'run_num']:02d}")
    c2.metric("平均 t_Li⁺", f"{df['t_Li'].mean():.3f}")
    c3.metric("最高密度 (g/mL)", f"{df['density_g_mL'].max():.3f}")
    c4.metric("最高 D_Li (×10⁻⁷)", f"{df['D_Li_1e7'].max():.2f}")

    st.divider()

    # ── Overview table
    with st.expander("📋 查看完整数据表", expanded=False):
        show_cols = ["run_id", "name", "density_g_mL", "D_Li_1e7", "D_anion_1e7", "t_Li"]
        display_df = df[show_cols].copy()
        display_df.columns = ["Run ID", "配方名称", "密度 (g/mL)", "D_Li (×10⁻⁷ cm²/s)", "D_anion (×10⁻⁷ cm²/s)", "t_Li⁺"]
        st.dataframe(display_df, width="stretch", hide_index=True)

    # ── Interactive charts
    chart_col, ctrl_col = st.columns([4, 1])
    with ctrl_col:
        st.markdown("**图表选项**")
        color_by = st.selectbox("着色依据", ["t_Li", "density_g_mL", "D_Li_1e7"])
        highlight_run = st.multiselect(
            "高亮配方",
            df["name"].tolist(),
            default=[],
        )
        show_names = st.checkbox("显示标签", value=False)

    with chart_col:
        # Scatter: D_Li vs D_anion, colored by t_Li
        fig = px.scatter(
            df,
            x="D_Li_1e7",
            y="D_anion_1e7",
            color=color_by,
            hover_name="name",
            hover_data={"t_Li": ":.3f", "density_g_mL": ":.3f", "run_id": True},
            size="density_g_mL",
            size_max=20,
            color_continuous_scale="RdYlGn",
            labels={
                "D_Li_1e7": "D_Li (×10⁻⁷ cm²/s)",
                "D_anion_1e7": "D_anion (×10⁻⁷ cm²/s)",
                "color": color_by,
            },
            title="离子扩散系数散点图 (气泡大小 = 密度)",
        )
        # Highlight selected
        if highlight_run:
            sub = df[df["name"].isin(highlight_run)]
            fig.add_scatter(
                x=sub["D_Li_1e7"],
                y=sub["D_anion_1e7"],
                mode="markers+text" if show_names else "markers",
                text=sub["name"],
                marker=dict(color="red", size=14, symbol="star"),
                name="高亮",
                textposition="top center",
            )
        if show_names:
            for _, row in df.iterrows():
                fig.add_annotation(
                    x=row["D_Li_1e7"], y=row["D_anion_1e7"],
                    text=row["run_id"].split("_")[1],
                    showarrow=False, font=dict(size=9), yshift=8,
                )
        st.plotly_chart(fig, width="stretch")

    # ── Bar charts row
    col_bar1, col_bar2 = st.columns(2)
    with col_bar1:
        fig2 = px.bar(
            df.sort_values("t_Li", ascending=True),
            x="t_Li",
            y="name",
            orientation="h",
            color="t_Li",
            color_continuous_scale="RdYlGn",
            title="锂离子迁移数 t_Li⁺ 排名",
            labels={"t_Li": "t_Li⁺", "name": "配方"},
        )
        fig2.add_vline(x=0.5, line_dash="dash", line_color="gray", annotation_text="t=0.5")
        fig2.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig2, width="stretch")

    with col_bar2:
        fig3 = px.bar(
            df.sort_values("density_g_mL", ascending=True),
            x="density_g_mL",
            y="name",
            orientation="h",
            color="density_g_mL",
            color_continuous_scale="Blues",
            title="电解质密度 (g/mL)",
            labels={"density_g_mL": "密度 (g/mL)", "name": "配方"},
        )
        fig3.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig3, width="stretch")

    # ── Correlation heatmap
    st.subheader("相关性分析")
    corr_cols = ["density_g_mL", "D_Li_1e7", "D_anion_1e7", "t_Li"]
    corr = df[corr_cols].corr()
    fig4 = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="物性相关性热图",
    )
    st.plotly_chart(fig4, width="stretch")


# ══════════════════════════════════════════════════════════════════════════════
# Tab 3 — 代理模型预测
# ══════════════════════════════════════════════════════════════════════════════
elif tab_choice == "🧠 代理模型预测":
    st.title("🧠 代理模型 — t_Li⁺ 预测")
    st.caption("基于随机森林代理模型，输入新配方摩尔分数，预测锂离子迁移数 t_Li⁺")

    df_ml = load_dataset()

    target_col = "t_Li"
    exclude_cols = ["run_id", "density_g_mL", "D_Li_10-7", "D_anion_10-7", "t_Li"]
    cn_cols = [c for c in df_ml.columns if c.startswith("CN_")]
    feature_cols = [c for c in df_ml.columns if c not in exclude_cols + cn_cols]

    X = df_ml[feature_cols].fillna(0)
    y = df_ml[target_col].fillna(df_ml[target_col].mean())

    # Train model
    @st.cache_resource
    def train_model():
        df_train = load_dataset()
        _exclude = ["run_id", "density_g_mL", "D_Li_10-7", "D_anion_10-7", "t_Li"]
        _cn = [c for c in df_train.columns if c.startswith("CN_")]
        _feats = [c for c in df_train.columns if c not in _exclude + _cn]
        X_tr = df_train[_feats].fillna(0).values
        y_tr = df_train["t_Li"].fillna(df_train["t_Li"].mean()).values
        m = RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=1)
        m.fit(X_tr, y_tr)
        cv = cross_val_score(m, X_tr, y_tr, cv=5, scoring="r2")
        return m, cv, _feats

    model, cv_scores, feature_cols = train_model()

    # ── Model info
    col_info1, col_info2, col_info3 = st.columns(3)
    col_info1.metric("训练样本数", len(X))
    col_info2.metric("特征维度", len(feature_cols))
    col_info3.metric("5-折 CV R²", f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    st.divider()

    # ── Two column layout
    left_col, right_col = st.columns([1, 1])

    # ── Feature Importance
    with left_col:
        st.subheader("🏆 特征重要性")
        importances = model.feature_importances_
        feat_imp_df = pd.DataFrame({
            "成分": feature_cols,
            "重要性": importances,
        }).sort_values("重要性", ascending=False).head(15)

        fig_fi = px.bar(
            feat_imp_df,
            x="重要性",
            y="成分",
            orientation="h",
            color="重要性",
            color_continuous_scale="Viridis",
            title="Top 15 成分对 t_Li⁺ 的影响权重",
        )
        fig_fi.update_layout(showlegend=False, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_fi, width="stretch")

    # ── Parity plot
    with right_col:
        st.subheader("📈 模型验证（拟合图）")
        y_pred = model.predict(X)
        fig_par = go.Figure()
        fig_par.add_trace(go.Scatter(
            x=y, y=y_pred,
            mode="markers+text",
            text=df_ml["run_id"].str.extract(r"run_(\d+)")[0].apply(lambda x: f"run_{x}"),
            textposition="top center",
            marker=dict(size=10, color=y, colorscale="RdYlGn", showscale=True,
                        colorbar=dict(title="MD t_Li")),
            name="模拟数据点",
        ))
        min_v = min(y.min(), y_pred.min()) - 0.02
        max_v = max(y.max(), y_pred.max()) + 0.02
        fig_par.add_trace(go.Scatter(
            x=[min_v, max_v], y=[min_v, max_v],
            mode="lines", line=dict(dash="dash", color="gray"), name="理想线 y=x"
        ))
        fig_par.update_layout(
            xaxis_title="MD 模拟 t_Li⁺",
            yaxis_title="模型预测 t_Li⁺",
            title="模型拟合精度（Parity Plot）",
        )
        st.plotly_chart(fig_par, width="stretch")

    # ── Prediction panel
    st.divider()
    st.subheader("🔮 输入新配方 → 预测 t_Li⁺")

    with st.form("prediction_form"):
        st.markdown("**输入各成分摩尔分数**（总和应约等于 1.0，未填写默认为 0）")

        # Group components for better UI
        salt_comps = ["LI", "FSI", "BF4", "PF6"]
        solvent_comps = ["DME", "DMC", "TTE", "DMSF", "DEE", "BDE", "EC", "EMC", "FEC", "BDEE", "ISDN"]
        fluoro_comps = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10"]

        st.markdown("**🧂 盐/离子组分**")
        salt_vals = {}
        cols_s = st.columns(len(salt_comps))
        for i, comp in enumerate(salt_comps):
            if comp in feature_cols:
                salt_vals[comp] = cols_s[i].number_input(comp, 0.0, 1.0, 0.0, 0.01, key=f"s_{comp}")

        st.markdown("**🧪 有机溶剂**")
        sol_in_features = [c for c in solvent_comps if c in feature_cols]
        cols_per_row = 4
        for row_start in range(0, len(sol_in_features), cols_per_row):
            row_comps = sol_in_features[row_start : row_start + cols_per_row]
            cols_sol = st.columns(cols_per_row)
            for i, comp in enumerate(row_comps):
                salt_vals[comp] = cols_sol[i].number_input(comp, 0.0, 1.0, 0.0, 0.01, key=f"sol_{comp}")

        st.markdown("**🔬 氟化溶剂系列 (S1–S10)**")
        fluoro_in_features = [c for c in fluoro_comps if c in feature_cols]
        cols_f = st.columns(5)
        for i, comp in enumerate(fluoro_in_features):
            salt_vals[comp] = cols_f[i % 5].number_input(comp, 0.0, 1.0, 0.0, 0.01, key=f"f_{comp}")

        submitted = st.form_submit_button("🚀 预测 t_Li⁺", type="primary", width="stretch")

    if submitted:
        # Build feature vector
        input_vec = np.array([[salt_vals.get(c, 0.0) for c in feature_cols]])
        total = input_vec.sum()

        if total < 0.01:
            st.warning("请至少输入一个成分的摩尔分数！")
        else:
            # Normalize
            input_norm = input_vec / total
            pred = model.predict(input_norm)[0]

            # Get prediction uncertainty from individual trees
            tree_preds = np.array([tree.predict(input_norm)[0] for tree in model.estimators_])
            uncertainty = tree_preds.std()

            col_pred1, col_pred2, col_pred3 = st.columns(3)
            col_pred1.metric("预测 t_Li⁺", f"{pred:.4f}", delta=f"±{uncertainty:.4f} (标准差)")
            col_pred2.metric("总摩尔分数 (归一化前)", f"{total:.3f}")

            # Compare with database
            rank = (df_ml["t_Li"] < pred).sum() + 1
            col_pred3.metric("在 25 个已知系统中排名", f"第 {rank} 名")

            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=pred,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "预测 t_Li⁺"},
                delta={"reference": df_ml["t_Li"].mean(), "valueformat": ".3f"},
                gauge={
                    "axis": {"range": [0.2, 0.75]},
                    "bar": {"color": "darkblue"},
                    "steps": [
                        {"range": [0.2, 0.4], "color": "#ff6b6b"},
                        {"range": [0.4, 0.5], "color": "#ffd93d"},
                        {"range": [0.5, 0.75], "color": "#6bcb77"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": 0.5,
                    },
                },
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, width="stretch")

            # Show non-zero components
            st.markdown("**📝 输入配方（归一化后）**")
            input_comp_df = pd.DataFrame({
                "成分": feature_cols,
                "摩尔分数 (归一化)": input_norm[0],
            })
            input_comp_df = input_comp_df[input_comp_df["摩尔分数 (归一化)"] > 1e-6]
            fig_input = px.pie(
                input_comp_df,
                values="摩尔分数 (归一化)",
                names="成分",
                title="输入配方组成",
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            st.plotly_chart(fig_input, width="stretch")


# ══════════════════════════════════════════════════════════════════════════════
# Tab 4 — 溶剂化结构
# ══════════════════════════════════════════════════════════════════════════════
elif tab_choice == "⚗️ 溶剂化结构":
    st.title("⚗️ 溶剂化壳层结构分析")
    st.caption("各体系 Li⁺ 第一溶剂化壳层配位数 (CN) 分析")

    summary = load_summary()

    # Build CN table
    cn_rows = []
    for item in summary:
        run_id = item["Run"]
        density = item["Density"]
        for pair, vals in item.get("CN_Results", {}).items():
            cn_rows.append({
                "Run": run_id,
                "离子对": pair,
                "CN (第一壳层)": round(vals.get("CN_first_shell", np.nan), 3),
                "r_min (Å)": vals.get("rmin", np.nan),
                "密度 (g/mL)": round(density, 4),
            })

    cn_df = pd.DataFrame(cn_rows)

    # ── Run selector
    runs = [item["Run"] for item in summary]
    selected_run = st.selectbox(
        "选择体系",
        runs,
        format_func=lambda r: r.replace("_", " "),
    )

    run_data = next(item for item in summary if item["Run"] == selected_run)

    col_cn1, col_cn2 = st.columns([1, 1])
    with col_cn1:
        st.markdown(f"**体系**: `{selected_run}`")
        st.metric("密度", f"{run_data['Density']:.4f} g/mL")
        st.markdown("**配位数详情**")
        cn_detail = []
        for pair, vals in run_data.get("CN_Results", {}).items():
            cn_detail.append({
                "离子对": pair,
                "CN 第一壳层": round(vals.get("CN_first_shell", np.nan), 4),
                "r_min (Å)": vals.get("rmin", np.nan),
            })
        if cn_detail:
            st.dataframe(pd.DataFrame(cn_detail), width="stretch", hide_index=True)
        else:
            st.info("无 CN 数据")

    with col_cn2:
        if cn_detail:
            fig_cn = px.bar(
                pd.DataFrame(cn_detail),
                x="离子对",
                y="CN 第一壳层",
                color="CN 第一壳层",
                color_continuous_scale="Teal",
                title=f"{selected_run} 溶剂化壳层 CN",
            )
            fig_cn.update_layout(showlegend=False)
            st.plotly_chart(fig_cn, width="stretch")

    # ── Heatmap across all systems
    st.divider()
    st.subheader("🗺️ 全系统 CN 热图")

    cn_pivot = cn_df.pivot_table(index="Run", columns="离子对", values="CN (第一壳层)")
    cn_pivot.index = [r.split("_", 2)[-1][:30] for r in cn_pivot.index]

    fig_heat = px.imshow(
        cn_pivot,
        text_auto=".1f",
        color_continuous_scale="YlOrRd",
        title="Li⁺ 配位数热图（各体系 × 各溶剂）",
        aspect="auto",
    )
    fig_heat.update_layout(height=600)
    st.plotly_chart(fig_heat, width="stretch")

    # ── LI-FSI vs LI-solvent scatter
    st.subheader("🔗 LI-FSI 与溶剂 CN 竞争关系")

    fsi_df = cn_df[cn_df["离子对"] == "LI-FSI"][["Run", "CN (第一壳层)"]].rename(
        columns={"CN (第一壳层)": "CN_FSI"}
    )
    solvent_pairs = cn_df[cn_df["离子对"] != "LI-FSI"].copy()

    if not fsi_df.empty and not solvent_pairs.empty:
        merged = solvent_pairs.merge(fsi_df, on="Run", how="inner")
        fig_comp = px.scatter(
            merged,
            x="CN_FSI",
            y="CN (第一壳层)",
            color="离子对",
            hover_data=["Run"],
            title="LI-FSI CN vs 溶剂 CN（竞争关系）",
            labels={"CN_FSI": "LI-FSI 配位数", "CN (第一壳层)": "溶剂配位数"},
        )
        st.plotly_chart(fig_comp, width="stretch")


# ══════════════════════════════════════════════════════════════════════════════
# Tab 5 — 分析报告
# ══════════════════════════════════════════════════════════════════════════════
elif tab_choice == "📄 分析报告":
    st.title("📄 综合分析报告")

    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH) as f:
            report_text = f.read()
        st.markdown(report_text, unsafe_allow_html=True)
    else:
        st.warning(f"报告文件未找到: `{REPORT_PATH}`")
        st.info("请先运行 `generate_report.py` 生成报告文件。")

    # Also show surrogate model plot if available
    st.divider()
    st.subheader("📊 代理模型分析图")
    img_path = os.path.join(BASE_DIR, "results", "surrogate_model_analysis.png")
    if os.path.exists(img_path):
        st.image(img_path, caption="随机森林代理模型：特征重要性 & 拟合精度", width="stretch")
    else:
        st.info("代理模型图像未找到，请先运行 `train_surrogate_model.py`。")
