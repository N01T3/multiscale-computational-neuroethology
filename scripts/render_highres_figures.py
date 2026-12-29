"""
ULTRA-HD (300 DPI) Zero-Visual-Crowding Neuroimaging & Multi-Scale Figure Suite (Portuguese Academic Norm)
==========================================================================================================
Generates 4 spacious, publication-grade 300 DPI figures from scratch/gpu_frontier_results.json &
gpu_frontier_arrays.npz:
  - Fig 7 (fig7_cortical_surface_heatmap.png): 300 DPI High-Density fsaverage6 (40,962 vertices/hemi)
    3D Inflated Cortical Surface ΔBOLD Heatmap (clean 2x2 grid, smooth cortical painting, zero visual crowding,
    precise anatomical callouts).
  - Fig 8 (fig8_subcortical_mri_and_circuits.png): 300 DPI 1 mm Ultra-HD ICBM152 Anatomical MRI
    Slices (Anterior Striatum/Insula + Posterior Midbrain VTA/Habenula) + Spacious 13-System Quantitative
    Heatmap & Mechanistic UX/QoL Interpretive Matrix.
  - Fig 9 (fig9_biophysical_adex_stdp_and_meso.png): 300 DPI Dale's-Law 10k-Neuron AdEx + True Per-Synapse
    3-Factor DA-STDP (M=128) & N=10,000 Meso Circuits (OpAL + Bayesian POMDP Active Inference + Expectile RL).
  - Fig 10 (fig10_survival_playtime_convergence_ablation.png): 300 DPI Kaplan-Meier Session Gameplay Survival
    (0-60 min, N=10,000), 4-Scale Convergence vs. Sham Control, 6-Arm Factorial/Pure-CSV UX Ablation, &
    5x5 GPU Parameter Sensitivity Heatmap (250,000 brains).

EPISTEMIC DISCLOSURE embedded directly on Figures 7 & 8: all brain maps are computational forward-model
predictions projected onto standard human anatomical atlases — NOT measured human fMRI.
"""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import nibabel as nib
import numpy as np
from nilearn import datasets, image, plotting, surface

OUT_DIR = Path(os.environ.get(
    "GENESIS_PAPER_OUT_DIR",
    "./outputs",
))
SCRATCH_DIR = OUT_DIR / "scratch"
JSON_PATH = SCRATCH_DIR / "gpu_frontier_results.json"
NPZ_PATH = SCRATCH_DIR / "gpu_frontier_arrays.npz"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "savefig.dpi": 300,
})


def pt(v, dec=2, signed=False):
    fmt = f"{v:+.{dec}f}" if signed else f"{v:.{dec}f}"
    return fmt.replace(".", ",")


def pt_int(n):
    return f"{int(n):,}".replace(",", ".")


def build_ultrahd_116_volumes(parcel_pre, parcel_post, parcel_diff):
    """
    Constructs high-resolution 1 mm MNI-152 volumetric heatmaps (resampled cleanly onto the 1 mm
    ICBM152 anatomical T1 grid, masked normalized FWHM = 4.0 mm smoothing) fusing:
      - 100 cortical parcels from Schaefer-2018 (Yeo 7 networks)
      - 16 subcortical nuclei from Pauli-2018 CIT168
    """
    sch = datasets.fetch_atlas_schaefer_2018(n_rois=100, yeo_networks=7, resolution_mm=2)
    pauli = datasets.fetch_atlas_pauli_2017("deterministic")
    mni_1mm = datasets.load_mni152_template(resolution=1)

    sch_img = nib.load(sch.maps)
    pauli_img = image.resample_to_img(nib.load(pauli.maps), sch_img, interpolation="nearest", force_resample=True, copy_header=True)
    sch_d = np.rint(sch_img.get_fdata()).astype(np.int32)
    pau_d = np.rint(pauli_img.get_fdata()).astype(np.int32)
    aff = sch_img.affine
    union_mask = (sch_d > 0) | (pau_d > 0)
    sm_den_2mm = image.smooth_img(nib.Nifti1Image(union_mask.astype(np.float32), aff), fwhm=4.0).get_fdata()

    def make_vol(vals_116, cort_only=False):
        raw = np.zeros(sch_d.shape, dtype=np.float32)
        for i in range(100):
            raw[sch_d == (i + 1)] = float(vals_116[i])
        if not cort_only:
            for j in range(16):
                raw[pau_d == (j + 1)] = float(vals_116[100 + j])
        img_raw = nib.Nifti1Image(raw, aff)
        if cort_only:
            # Smooth cortical field slightly inside cortical ribbon for silky surface projection!
            c_mask = (sch_d > 0).astype(np.float32)
            c_den = image.smooth_img(nib.Nifti1Image(c_mask, aff), fwhm=3.5).get_fdata()
            c_num = image.smooth_img(img_raw, fwhm=3.5).get_fdata()
            c_out = np.zeros_like(raw)
            cv = (sch_d > 0) & (c_den > 0.15)
            c_out[cv] = (c_num[cv] / c_den[cv]).astype(np.float32)
            return nib.Nifti1Image(c_out, aff)
        sm_num = image.smooth_img(img_raw, fwhm=4.0).get_fdata()
        out = np.zeros_like(raw)
        valid = union_mask & (sm_den_2mm > 0.15)
        out[valid] = (sm_num[valid] / sm_den_2mm[valid]).astype(np.float32)
        vol_2mm = nib.Nifti1Image(out, aff)
        # Upsample smoothly onto 1 mm Ultra-HD ICBM152 grid for razor-sharp MRI slices!
        return image.resample_to_img(vol_2mm, mni_1mm, interpolation="continuous", force_resample=True, copy_header=True)

    return (
        mni_1mm,
        make_vol(parcel_pre, cort_only=False),
        make_vol(parcel_post, cort_only=False),
        make_vol(parcel_diff, cort_only=False),
        make_vol(parcel_diff, cort_only=True),
    )


def render_fig7_cortical_surface(report, arrs, dest_path):
    """ULTRA-HD 300 DPI 2x2 Inflated Human Cortical Surface Heatmap (fsaverage6, zero visual crowding)."""
    _, _, _, _, vol_cort_diff = build_ultrahd_116_volumes(
        arrs["l3_parcel_pre"], arrs["l3_parcel_post"], arrs["l3_parcel_diff"]
    )
    try:
        fs = datasets.fetch_surf_fsaverage("fsaverage6")
        mesh_tag = "fsaverage6 (40.962 vértices/hemisfério)"
    except Exception:
        fs = datasets.fetch_surf_fsaverage("fsaverage5")
        mesh_tag = "fsaverage5 (10.242 vértices/hemisfério)"

    surf_lh = surface.vol_to_surf(vol_cort_diff, fs.pial_left, radius=4.5, interpolation="linear")
    surf_rh = surface.vol_to_surf(vol_cort_diff, fs.pial_right, radius=4.5, interpolation="linear")
    vmax = float(np.nanpercentile(np.abs(np.concatenate([surf_lh, surf_rh])), 99.6)) * 1.05

    fig = plt.figure(figsize=(16.5, 13.6), dpi=300, facecolor="white")
    fig.suptitle(
        "Figura 7. Mapa de Calor Cortical 3D em Ultra-HD (ΔBOLD: Planejamento Neurobiológico − Funcional Convencional)",
        fontsize=15.0, fontweight="bold", y=0.972, color="#0F172A"
    )
    fig.text(
        0.5, 0.942,
        f"Malha cortical inflada {mesh_tag} | 100 parcelas Schaefer-2018 (7 redes de Yeo) | Modelo Balloon-Windkessel 3T não linear (TR = 1,0 s, N = 1.000 cérebros em GPU).\n"
        "DECLARAÇÃO EPISTÊMICA: Predição computacional in-silico (forward model) acoplada à telemetria do instrumento experimental — NÃO corresponde a fMRI humano medido.",
        ha="center", va="top", fontsize=9.5, color="#B91C1C", fontweight="bold"
    )

    gs = gridspec.GridSpec(2, 2, hspace=0.20, wspace=0.06, left=0.04, right=0.96, top=0.865, bottom=0.120)
    views = [
        (fs.infl_left,  surf_lh, fs.sulc_left,  "left",  "lateral",
         "A. Hemisfério Esquerdo — Vista Lateral",
         "Quente: dlPFC (+Fluxo), FEF/IPS (+Atenção Seletiva), V1–V4 (+Fluência)  |  Azul: aINS (−Frustração)"),
        (fs.infl_left,  surf_lh, fs.sulc_left,  "left",  "medial",
         "B. Hemisfério Esquerdo — Vista Medial",
         "Quente: vmPFC/OFC (+Valor Subjetivo), PCC (+Nostalgia)  |  Azul: dACC (−Conflito Decisório)"),
        (fs.infl_right, surf_rh, fs.sulc_right, "right", "lateral",
         "C. Hemisfério Direito — Vista Lateral",
         "Quente: Controle Executivo Bilateral e Córtex Sensório-Motor  |  Azul: Ínsula/Opérculo (−Saliência Aversiva)"),
        (fs.infl_right, surf_rh, fs.sulc_right, "right", "medial",
         "D. Hemisfério Direito — Vista Medial",
         "Quente: Córtex Orbitofrontal e Precúneo  |  Azul: Cíngulo Anterior Dorsal (−Sobrecarga de Hick-Hyman)"),
    ]

    for idx, (mesh, smap, bgm, hemi, view, ttl, sub) in enumerate(views):
        r, c = divmod(idx, 2)
        ax = fig.add_subplot(gs[r, c], projection="3d")
        plotting.plot_surf_stat_map(
            surf_mesh=mesh, stat_map=smap, bg_map=bgm, hemi=hemi, view=view,
            cmap="RdBu_r", symmetric_cbar=True, vmax=vmax, threshold=0.04,
            colorbar=False, bg_on_data=True, axes=ax, engine="matplotlib"
        )
        # Clean centered title & subtle interpretive subtitle cleanly above each 3D brain (zero overlap!)
        ax.set_title(f"{ttl}\n", fontsize=11.6, fontweight="bold", pad=2, color="#0F172A")
        ax.text2D(0.5, 0.995, sub, transform=ax.transAxes, ha="center", va="top", fontsize=8.3, color="#334155")

    # Single spacious horizontal colorbar at the bottom
    cax = fig.add_axes([0.18, 0.062, 0.64, 0.024])
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label(
        "Contraste Cortical Predito ΔBOLD (%) — [C_NEURO − C_CONV]   |   Azul: Redução de Frustração/Conflito   •   Vermelho: Ganho de Fluxo/Atenção/Valor",
        fontsize=9.6, fontweight="bold", labelpad=8, color="#0F172A"
    )
    cb.ax.tick_params(labelsize=9.2)

    fig.savefig(dest_path, dpi=300, facecolor="white")
    plt.close(fig)


def render_fig8_subcortical_and_circuits(report, arrs, dest_path):
    """ULTRA-HD 300 DPI 1 mm ICBM152 Subcortical Slices + Uncrowded 13-System Interpretive Heatmap Matrix."""
    l3 = report["level3_gpu_wholebrain_116_balloon"]
    mni_1mm, vol_pre, _, vol_diff, _ = build_ultrahd_116_volumes(
        arrs["l3_parcel_pre"], arrs["l3_parcel_post"], arrs["l3_parcel_diff"]
    )
    vmax_vol = float(max(
        np.max(np.abs(arrs["l3_parcel_pre"])),
        np.max(np.abs(arrs["l3_parcel_post"])),
        np.max(np.abs(arrs["l3_parcel_diff"])),
    )) * 1.05

    fig = plt.figure(figsize=(18.6, 14.2), dpi=300, facecolor="white")
    fig.suptitle(
        "Figura 8. Cortes Anatômicos Subcorticais em Ultra-HD (ICBM152 1 mm + Pauli CIT168) e Matriz Interpretativa de 13 Sistemas",
        fontsize=14.8, fontweight="bold", y=0.978, color="#0F172A"
    )
    fig.text(
        0.5, 0.948,
        "Conectoma de 116 regiões (100 Schaefer-2018 + 16 Pauli-2018 CIT168) em modelo Balloon-Windkessel 3T (TR = 1,0 s, CV = 15%, N = 1.000 cérebros em GPU).\n"
        "DECLARAÇÃO EPISTÊMICA: Predição computacional in-silico (forward model) sobre templates anatômicos padrão — NÃO corresponde a fMRI humano medido.",
        ha="center", va="top", fontsize=9.4, color="#B91C1C", fontweight="bold"
    )

    # Spacious top row for 1 mm MRI slices + generous bottom row for 13-circuit heatmap & UX mapping
    gs_top = gridspec.GridSpec(1, 3, wspace=0.12, left=0.025, right=0.975, top=0.885, bottom=0.555)
    gs_bot = gridspec.GridSpec(1, 2, width_ratios=[0.95, 1.42], wspace=0.14, left=0.235, right=0.98, top=0.475, bottom=0.055)

    vol_specs = [
        (vol_pre,  (-8, 12, -6), 0.12,
         "A. Paradigma Convencional C_CONV (x=-8, y=12, z=-6)\nHiperativação aversiva em aINS e dACC; estriado atenuado"),
        (vol_diff, (-8, 12, -6), 0.10,
         "B. Contraste ΔBOLD Anterior (x=-8, y=12, z=-6)\nQuente: +NAcc, Caudado, vmPFC, dlPFC  |  Azul: −aINS, −dACC"),
        (vol_diff, (-4, -22, -4), 0.10,
         "C. Contraste ΔBOLD Posterior (x=-4, y=-22, z=-4)\nIntersecta Mesencéfalo VTA/SNc (+Quente) e Habênula HN (−Azul)"),
    ]
    for idx_v, (vimg, coords, thr, ttl) in enumerate(vol_specs):
        ax_v = fig.add_subplot(gs_top[0, idx_v])
        plotting.plot_stat_map(
            vimg, bg_img=mni_1mm, cut_coords=coords, display_mode="ortho",
            threshold=thr, vmax=vmax_vol, symmetric_cbar=True, cmap="RdBu_r",
            colorbar=True, black_bg=True, annotate=True, draw_cross=True, axes=ax_v
        )
        ax_v.set_title(ttl, fontsize=9.8, fontweight="bold", pad=10, color="#0F172A")

    # Anatomically corrected 13-system quantitative matrix (exact Pauli-16 grouping!)
    circuit_order = [
        ("Sub_Striatum_Reward",   "Estriado (NAC, Ca, Pu)",              "RPE + antecipação + fluência motora → maior aproximação e retenção"),
        ("Sub_Midbrain_DA",       "Mesencéfalo DA (VTA, SNc, PBP)",      "Disparos dopaminérgicos fásicos em pistas preditivas e domínio tático"),
        ("Cort_Control_FPN",      "Controle Frontoparietal (dlPFC/IPS)", "Telegrafia de 600 ms e agência estratégica sustentam estado de Flow"),
        ("Cort_Limbic_OFC",       "Límbica / OFC (Valor Subjetivo)",     "Integração hedônica positiva sob paridade de reforço e baixa fricção"),
        ("Cort_Visual",           "Rede Visual (V1–V4, Fluência)",       "Contraste figura-fundo e ausência de artefatos → fluência perceptual"),
        ("Cort_SomMot",           "Rede Somatomotora (Controle)",        "Canal motor dedicado (RMB+ATP) reduz atrito de execução de ações"),
        ("Cort_DorsAttn",         "Atenção Dorsal (FEF / IPS)",          "Atenção seletiva sustentada livre de sequestro por distratores"),
        ("Cort_Default_DMN",      "Rede Default / vmPFC / PCC",          "Sinergia de nostalgia desbloqueada após queda da inibição insular"),
        ("Sub_Pallidum_Motor",    "Pálido (GPe, GPi, VeP, SNr)",         "Desinibição da via direta Go facilita seleção fluente de ações"),
        ("Sub_Homeostatic_Relay", "Relé Homeostático (HTH, MN, RN)",     "Núcleos diencefálicos/rubroespinais (modulação secundária discreta)"),
        ("Sub_STN_Conflict",      "Núcleo Subtalâmico (STH — Freio)",    "Queda do freio hiperdireto de conflito após reduzir sobrecarga"),
        ("Cort_Salience",         "Rede de Saliência (aINS e dACC)",     "Forte supressão de Frustração de Necessidades (BANGS) e conflito"),
        ("Sub_Habenula_Aversion", "Habênula e Amígdala Est. (HN, EXA)",  "Zerar golpes injustos (79,7% → 0%) desliga gerador de RPE negativo"),
    ]

    nets = l3["networks"]
    mat_bold = np.zeros((len(circuit_order), 3), dtype=np.float64)
    dz_col = np.zeros(len(circuit_order), dtype=np.float64)
    row_labels = []
    for i, (ckey, clbl, _) in enumerate(circuit_order):
        ns = nets[ckey]
        mat_bold[i, 0] = ns["pre_mean"]
        mat_bold[i, 1] = ns["post_mean"]
        mat_bold[i, 2] = ns["delta_mean"]
        dz_col[i] = ns["dz"]
        row_labels.append(f"{clbl} ({ns['n_parcels']})")

    ax_hm = fig.add_subplot(gs_bot[0, 0])
    v_hm = max(np.max(np.abs(mat_bold)), 1.0)
    im = ax_hm.imshow(mat_bold, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-v_hm, vcenter=0.0, vmax=v_hm))
    ax_hm.set_xticks([0, 1, 2])
    ax_hm.set_xticklabels(["C_CONV\n(% BOLD)", "C_NEURO\n(% BOLD)", "ΔBOLD\n(B − A)"], fontsize=9.5, fontweight="bold")
    ax_hm.set_yticks(np.arange(len(circuit_order)))
    ax_hm.set_yticklabels(row_labels, fontsize=8.8, fontweight="bold")
    ax_hm.set_title("D. Matriz Quantitativa dos 13 Sistemas (116 Regiões)", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    for r in range(len(circuit_order)):
        for c in range(3):
            v = mat_bold[r, c]
            txt_col = "white" if abs(v) > 0.55 * v_hm else "#0F172A"
            ax_hm.text(c, r, f"{pt(v, 2, signed=True)}%", ha="center", va="center", fontsize=8.6, fontweight="bold", color=txt_col)
    cb_hm = plt.colorbar(im, ax=ax_hm, fraction=0.048, pad=0.03)
    cb_hm.set_label("% BOLD", fontsize=8.8, fontweight="bold")

    ax_tbl = fig.add_subplot(gs_bot[0, 1])
    ax_tbl.axis("off")
    ax_tbl.set_title("E. Interpretação Translacional (Imageamento → UX/QoL → Aceitação e Retenção)", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    y_coords = np.linspace(0.96, 0.04, len(circuit_order))
    for i, (ckey, _, interp) in enumerate(circuit_order):
        dz_v = dz_col[i]
        bg_c = "#ECFDF5" if dz_v > 0 else "#FEF2F2"
        edge_c = "#059669" if dz_v > 0 else "#DC2626"
        ax_tbl.text(
            0.00, y_coords[i], f"dz = {pt(dz_v, 2, signed=True)}", fontsize=8.4, fontweight="bold", va="center", ha="left", color=edge_c,
            bbox=dict(boxstyle="round,pad=0.24", facecolor=bg_c, edgecolor=edge_c, lw=0.9),
            transform=ax_tbl.transAxes
        )
        ax_tbl.text(
            0.165, y_coords[i], interp, fontsize=8.6, va="center", ha="left", color="#1E293B",
            transform=ax_tbl.transAxes
        )

    fig.savefig(dest_path, dpi=300, facecolor="white")
    plt.close(fig)


def render_fig9_adex_and_meso(report, arrs, dest_path):
    """300 DPI Spacious 2x2: Dale's-Law 10k AdEx + True Per-Synapse STDP & N=10,000 Meso Circuits."""
    l1 = report["level1_gpu_adex_stdp"]
    l2 = report["level2_gpu_meso_10k"]
    xval = report["step0_brian2_cuda_xval"]

    fig = plt.figure(figsize=(17.5, 11.8), dpi=300, facecolor="white")
    fig.suptitle(
        f"Figura 9. Microcircuito Biofísico AdEx ({pt_int(l1['neurons_per_brain'])} Neurônios × {l1['n_brains']} Cérebros) e Circuitos Mesoscópicos (N = {pt_int(l2['n_agents'])})",
        fontsize=14.4, fontweight="bold", y=0.976, color="#0F172A"
    )
    fig.text(
        0.5, 0.942,
        f"RTX 4050 CUDA: Lei de Dale 80/20 verificada ({pt_int(l1['synapses_per_brain'])} sinapses/cérebro; {pt_int(l1['plastic_synapses_per_brain'])} arestas STDP individuais; GPCR DA 150 ms unificado; Brian 2 erro = {pt(xval['max_rel_err_pct'], 1)}%) | POMDP Bayesiano",
        ha="center", fontsize=9.4, color="#475569"
    )

    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.28, left=0.095, right=0.965, top=0.892, bottom=0.075)
    col_pre, col_post, col_teal, col_amber = "#D55E00", "#0072B2", "#009E73", "#E69F00"

    # Separate pyramidal (_E) and subcortical populations — 100% consistent between Fig 9A rasters & Fig 9B bars (resolves C1!)
    hub_order = ["VTA_DA", "LHb", "VS_D1", "VS_D2", "vmPFC_E", "dlPFC_E", "aINS_dACC_E", "aHPC_E"]
    hub_labels = ["VTA/SNc\n(DA)", "LHb\n(RMTg)", "VS D1\n(Go)", "VS D2\n(NoGo)", "vmPFC\n(Pir. E)", "dlPFC\n(Pir. E)", "aINS/dACC\n(Pir. E)", "aHPC\n(Pir. E)"]

    # Panel A: Raster de Disparos AdEx
    axA = fig.add_subplot(gs[0, 0])
    y_off = 0
    hub_cols = ["#0284C7", "#B91C1C", "#059669", "#EA580C", "#7C3AED", "#0D9488", "#DC2626", "#2563EB"]
    for idx_h, h in enumerate(hub_order):
        t_pre, i_pre = arrs[f"r1_goodhart_{h}_t"], arrs[f"r1_goodhart_{h}_i"]
        m_pre = (i_pre < 14) & (t_pre <= 12.0)
        axA.scatter(t_pre[m_pre], i_pre[m_pre] + y_off, s=1.6, color=col_pre, alpha=0.55)
        t_po, i_po = arrs[f"r1_neuroux_{h}_t"], arrs[f"r1_neuroux_{h}_i"]
        m_po = (i_po < 14) & (t_po <= 12.0)
        axA.scatter(t_po[m_po], i_po[m_po] + y_off + 16, s=1.6, color=col_post, alpha=0.65)
        axA.axhline(y_off + 31.5, color="#E2E8F0", lw=0.7)
        axA.text(-0.24, y_off + 15, hub_labels[idx_h].replace("\n", " "), ha="right", va="center", fontsize=8.2, fontweight="bold", color=hub_cols[idx_h])
        y_off += 33
    axA.set_xlim(0, 12.0)
    axA.set_ylim(-2, y_off)
    axA.set_yticks([])
    axA.set_xlabel("Tempo de Simulação (s) — EDOs AdEx em Condutâncias (dt = 0,5 ms)", fontsize=9.8, fontweight="bold")
    axA.set_title("A. Rasters de Disparos AdEx (Laranja = C_CONV, Azul = C_NEURO)", fontsize=11.0, fontweight="bold", loc="left")
    axA.spines[["top", "right", "left"]].set_visible(False)

    # Panel B: Taxas Populacionais + Plasticidade STDP por Sinapse
    axB = fig.add_subplot(gs[0, 1])
    x = np.arange(len(hub_order))
    w = 0.37
    pre_m = [l1["hubs"][h]["pre_mean"] for h in hub_order]
    pre_s = [l1["hubs"][h]["pre_sd"] for h in hub_order]
    post_m = [l1["hubs"][h]["post_mean"] for h in hub_order]
    post_s = [l1["hubs"][h]["post_sd"] for h in hub_order]
    axB.bar(x - w / 2, pre_m, w, yerr=pre_s, capsize=2.5, color=col_pre, label="C_CONV (Funcional Convencional)", edgecolor="#7C2D12")
    axB.bar(x + w / 2, post_m, w, yerr=post_s, capsize=2.5, color=col_post, label="C_NEURO (Planejamento Neurobiológico)", edgecolor="#0C4A6E")
    axB.set_xticks(x)
    axB.set_xticklabels(hub_labels, fontsize=8.2)
    axB.set_ylim(0, max(max(pre_m), max(post_m)) * 1.54)
    axB.set_ylabel("Taxa Média de Disparo Populacional (Hz ± DP)", fontsize=9.8, fontweight="bold")
    axB.set_title(f"B. Taxas Piramidais/Subcorticais (Sem Pooling E+I) e STDP (M = {l1['n_brains']})", fontsize=10.8, fontweight="bold", loc="left")
    axB.grid(axis="y", color="#E2E8F0", linestyle="--", alpha=0.8)
    axB.legend(frameon=True, facecolor="white", fontsize=8.1, loc="upper left")
    axB.text(
        0.985, 0.965,
        f"Balanço D1/D2 Emergente: {pt(l1['d1_d2_balance']['pre_mean'], 2, True)} → {pt(l1['d1_d2_balance']['post_mean'], 2, True)} (dz={pt(l1['d1_d2_balance']['dz'], 2, True)})\n"
        f"STDP por Sinapse Córtex→D1: {pt(l1['stdp_cortico_d1_pct']['pre_mean'], 2, True)}% → {pt(l1['stdp_cortico_d1_pct']['post_mean'], 2, True)}%\n"
        f"STDP por Sinapse Sal.→D2: {pt(l1['stdp_salience_d2_pct']['pre_mean'], 2, True)}% → {pt(l1['stdp_salience_d2_pct']['post_mean'], 2, True)}%\n"
        f"aHPC Piramidal (E): {pt(l1['hubs']['aHPC_E']['pre_mean'], 2)} → {pt(l1['hubs']['aHPC_E']['post_mean'], 2)} Hz (dz={pt(l1['hubs']['aHPC_E']['dz'], 2, True)})",
        transform=axB.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor=col_teal, lw=1.2)
    )

    # Panel C: OpAL D1/D2 + POMDP Bayesiano G_EFE
    axC = fig.add_subplot(gs[1, 0])
    t = arrs["l2_t"]
    axC.plot(t, arrs["l2_g_post"], color=col_teal, lw=2.5, label="C_NEURO: Via D1 Go (Aproximação)")
    axC.plot(t, arrs["l2_n_post"], color=col_post, lw=2.0, linestyle="--", label="C_NEURO: Via D2 NoGo (Evitação)")
    axC.plot(t, arrs["l2_g_pre"], color=col_amber, lw=2.1, label="C_CONV: Via D1 Go")
    axC.plot(t, arrs["l2_n_pre"], color=col_pre, lw=2.5, linestyle="--", label="C_CONV: Via D2 NoGo (Abandono)")
    ymax_c = max(np.max(arrs["l2_g_post"]), np.max(arrs["l2_n_pre"])) * 1.28
    ymin_c = min(np.min(arrs["l2_g_pre"]), np.min(arrs["l2_n_post"])) * 0.84
    axC.set_ylim(ymin_c, ymax_c)
    axC.set_xlabel("Tempo de Sessão (s) — 1.200 Ticks @ 20 TPS (Sem Viés de Borda)", fontsize=9.6, fontweight="bold")
    axC.set_ylabel(r"Peso Sináptico Estriatal Médio ($G_t$ / $N_t$)", fontsize=9.8, fontweight="bold")
    axC.set_title("C. OpAL (D1/D2) e Filtragem POMDP Bayesiana (N = 10.000)", fontsize=11.0, fontweight="bold", loc="left")
    axC.grid(True, color="#E2E8F0", linestyle="--", alpha=0.8)
    axC.legend(frameon=True, facecolor="white", fontsize=8.0, ncol=2, loc="upper center")
    efe = l2["pomdp_efe_nats"]
    rk = l2["pomdp_pragmatic_risk_nats"]
    am = l2["pomdp_epistemic_amb_nats"]
    axC.text(
        0.985, 0.05,
        f"Energia Livre Esperada POMDP (nats):\n"
        f"  G_EFE Total: {pt(efe['pre_mean'], 2)} → {pt(efe['post_mean'], 2)} (dz = {pt(efe['dz'], 2, True)})\n"
        f"  Risco D_KL: {pt(rk['pre_mean'], 2)}→{pt(rk['post_mean'], 2)}  |  Ambiguidade H: {pt(am['pre_mean'], 2)}→{pt(am['post_mean'], 2)}",
        transform=axC.transAxes, ha="right", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#FFFBEB", edgecolor=col_amber, lw=1.2)
    )

    # Panel D: Dabney et al. (2020) 21-Channel Expectile RL
    axD = fig.add_subplot(gs[1, 1])
    taus = arrs["l2_taus"]
    axD.fill_between(taus, arrs["l2_dist_pre_mean"] - arrs["l2_dist_pre_sd"], arrs["l2_dist_pre_mean"] + arrs["l2_dist_pre_sd"], color=col_pre, alpha=0.18)
    axD.plot(taus, arrs["l2_dist_pre_mean"], "o--", color=col_pre, lw=2.3, ms=4, label="C_CONV: Colapso Pessimista (±1 DP)")
    axD.fill_between(taus, arrs["l2_dist_post_mean"] - arrs["l2_dist_post_sd"], arrs["l2_dist_post_mean"] + arrs["l2_dist_post_sd"], color=col_teal, alpha=0.20)
    axD.plot(taus, arrs["l2_dist_post_mean"], "o-", color=col_teal, lw=2.5, ms=4, label="C_NEURO: Deslocamento Positivo (±1 DP)")
    axD.axhline(0.0, color="#1E293B", lw=1.1, linestyle=":")
    axD.set_xlabel(r"Ponto de Reversão do Expectil $\tau_k = \alpha^+/(\alpha^+ + \alpha^-)$ (Pessimista $\rightarrow$ Otimista)", fontsize=9.6, fontweight="bold")
    axD.set_ylabel(r"Valor de Expectil Aprendido $\hat{V}^{(k)}$ ($\gamma = 0$)", fontsize=9.8, fontweight="bold")
    axD.set_title("D. Código Dopaminérgico Distribucional (Dabney et al., 2020; N = 10.000)", fontsize=11.0, fontweight="bold", loc="left")
    axD.grid(True, color="#E2E8F0", linestyle="--", alpha=0.8)
    axD.legend(frameon=True, facecolor="white", fontsize=8.4, loc="upper left")

    fig.savefig(dest_path, dpi=300, facecolor="white")
    plt.close(fig)


def render_fig10_survival_convergence_ablation_sensitivity(report, arrs, dest_path):
    """300 DPI Spacious 2x2: Kaplan-Meier Playtime Survival, 4-Scale Convergence vs Sham, 6-Arm Ablation, & 5x5 Sensitivity Heatmap."""
    l1 = report["level1_gpu_adex_stdp"]
    l2 = report["level2_gpu_meso_10k"]
    l3 = report["level3_gpu_wholebrain_116_balloon"]
    l4 = report.get("level4_population_sdt_pens_10k", report.get("level4_population_bangs_10k"))
    ret = report["retention_survival_10k"]

    fig = plt.figure(figsize=(18.0, 12.2), dpi=300, facecolor="white")
    fig.suptitle(
        "Figura 10. Retenção e Tempo de Gameplay (Kaplan-Meier), Convergência Trans-Escala, Ablação Fatorial e Análise de Sensibilidade",
        fontsize=14.4, fontweight="bold", y=0.976, color="#0F172A"
    )
    fig.text(
        0.5, 0.942,
        "Comprovação quantitativa de ganho em tempo de sessão (N = 10.000), validade convergente contra controles Sham (dz ≈ 0), atribuição empírica CSV-puro e invariância em 250.000 cérebros",
        ha="center", fontsize=9.6, color="#475569"
    )

    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.34, left=0.07, right=0.965, top=0.892, bottom=0.075)
    col_pre, col_post, col_teal, col_amber, col_purple = "#D55E00", "#0072B2", "#009E73", "#E69F00", "#CC79A7"

    # Panel A: Curvas de Sobrevivência Kaplan-Meier do Tempo de Gameplay (0..60 min, N = 10.000)
    axA = fig.add_subplot(gs[0, 0])
    gm = arrs["km_grid_min"]
    axA.fill_between(gm, (arrs["km_conv_surv"] - arrs["km_conv_ci95"]) * 100, (arrs["km_conv_surv"] + arrs["km_conv_ci95"]) * 100, color=col_pre, alpha=0.18)
    axA.step(gm, arrs["km_conv_surv"] * 100, where="post", color=col_pre, lw=2.5,
             label=f"C_CONV (Med={ret['c_conv']['median_min']:.0f} min, Ret30={pt(ret['c_conv']['ret_30m_pct'], 1)}%)")
    axA.fill_between(gm, (arrs["km_csv_surv"] - arrs["km_csv_ci95"]) * 100, (arrs["km_csv_surv"] + arrs["km_csv_ci95"]) * 100, color=col_post, alpha=0.15)
    axA.step(gm, arrs["km_csv_surv"] * 100, where="post", color=col_post, lw=2.1, linestyle="--",
             label=f"CSV Empírico Puro (Med={ret['pure_csv']['median_min']:.0f} min, Ret30={pt(ret['pure_csv']['ret_30m_pct'], 1)}%)")
    axA.fill_between(gm, (arrs["km_neuro_surv"] - arrs["km_neuro_ci95"]) * 100, (arrs["km_neuro_surv"] + arrs["km_neuro_ci95"]) * 100, color=col_teal, alpha=0.18)
    med_neuro_str = ">60" if ret["c_neuro"].get("median_censored_gt60", False) else f"{ret['c_neuro']['median_min']:.0f}"
    axA.step(gm, arrs["km_neuro_surv"] * 100, where="post", color=col_teal, lw=2.7,
             label=f"C_NEURO Completo (Med={med_neuro_str} min, Ret30={pt(ret['c_neuro']['ret_30m_pct'], 1)}%, Ret60={pt(ret['c_neuro']['ret_60m_pct'], 1)}%)")
    # Phenotype bounds inside C_NEURO showing neurodiversity in retention!
    axA.step(gm, arrs["km_pheno_0_neuro"] * 100, where="post", color="#065F46", lw=1.1, linestyle=":", alpha=0.85, label="C_NEURO: Reward-Seeking (topo)")
    axA.step(gm, arrs["km_pheno_3_neuro"] * 100, where="post", color="#991B1B", lw=1.2, linestyle=":", alpha=0.90, label="C_NEURO: Sensory-Orthogonal (base)")
    axA.axhline(50.0, color="#64748B", lw=0.9, linestyle="-.")
    axA.set_xlim(0, 60)
    axA.set_ylim(0, 104)
    axA.set_xlabel("Tempo Contínuo de Sessão / Gameplay (minutos)", fontsize=9.8, fontweight="bold")
    axA.set_ylabel("Probabilidade de Permanência Ativa S(t) (%)", fontsize=9.8, fontweight="bold")
    axA.set_title("A. Sobrevivência de Sessão Kaplan-Meier (N = 10.000 Cérebros)", fontsize=11.0, fontweight="bold", loc="left")
    axA.grid(True, color="#E2E8F0", linestyle="--", alpha=0.8)
    axA.legend(frameon=True, facecolor="white", fontsize=7.6, loc="upper right")
    pm = ret["playtime_min_paired"]
    axA.text(
        0.02, 0.04,
        f"RMST (0–60 min): {pt(pm['pre_mean'], 1)} → {pt(pm['post_mean'], 1)} min (Δ={pt(pm['delta_mean'], 1, True)} min, dz={pt(pm['dz'], 2, True)})\n"
        f"Cox PH HR = {pt(ret['cox_hr_neuro_vs_conv'], 3)}  |  IRR Pessoa-Min = {pt(ret['irr_neuro_vs_conv'], 3)}",
        transform=axA.transAxes, ha="left", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=col_teal, lw=1.1)
    )

    # Panel B: Convergência Trans-Escala (4 Níveis) vs. Controles Negativos Sham (dz ≈ 0)
    axB = fig.add_subplot(gs[0, 1])
    kr = l3["key_rois"]
    entries = [
        (f"Nível 1: AdEx D1/D2\n(M={l1['n_brains']}, 0,5 ms)", l1["d1_d2_balance"]["dz"], l1["d1_d2_balance"]["dz_ci95"], col_post, l1["sham_control_m32"]["d1_d2_balance"]["dz"]),
        (f"Nível 1: STDP Córtex→D1\n(25,6k arestas/cér.)", l1["stdp_cortico_d1_pct"]["dz"], l1["stdp_cortico_d1_pct"]["dz_ci95"], "#0284C7", l1["sham_control_m32"]["stdp_cortico_d1_pct"]["dz"]),
        ("Nível 2: OpAL Act\n(Aproximação, N=10k)", l2["opal_act"]["dz"], l2["opal_act"]["dz_ci95"], col_purple, l2["sham_control"]["opal_act"]["dz"]),
        ("Nível 2: POMDP −G_EFE\n(Nats, N=10k)", -l2["pomdp_efe_nats"]["dz"], [-l2["pomdp_efe_nats"]["dz_ci95"][1], -l2["pomdp_efe_nats"]["dz_ci95"][0]], "#7C3AED", -l2["sham_control"]["pomdp_efe_nats"]["dz"]),
        ("Nível 3: Balloon 3T\n(NAcc +BOLD, N=1k)", kr["NAC_NucleusAccumbens"]["dz"], kr["NAC_NucleusAccumbens"]["dz_ci95"], col_teal, l3["sham_control"]["NAC_NucleusAccumbens"]["dz"]),
        ("Nível 3: Balloon 3T\n(−aINS BOLD, N=1k)", -kr["aINS_FrOperIns"]["dz"], [-kr["aINS_FrOperIns"]["dz_ci95"][1], -kr["aINS_FrOperIns"]["dz_ci95"][0]], col_amber, -l3["sham_control"]["aINS_FrOperIns"]["dz"]),
        ("Nível 4: SDT/PENS CRN\n(Aceitação Δ, N=10k)", l4["paired_cohens_dz"], l4["dz_ci95"], "#1E293B", None),
    ]
    y_pos = np.arange(len(entries))
    vals = [e[1] for e in entries]
    lo_err = [max(0.0, e[1] - e[2][0]) for e in entries]
    hi_err = [max(0.0, e[2][1] - e[1]) for e in entries]
    bars = axB.barh(y_pos, vals, xerr=[lo_err, hi_err], capsize=2.5, color=[e[3] for e in entries], height=0.58, edgecolor="#0F172A", lw=0.7, label="C_NEURO − C_CONV")
    sham_y = [i for i, e in enumerate(entries) if e[4] is not None]
    sham_x = [e[4] for e in entries if e[4] is not None]
    axB.scatter(sham_x, sham_y, marker="D", s=38, color="#DC2626", zorder=5, edgecolor="white", lw=0.7, label="Controle Sham (A vs. A')")
    axB.axvline(0.0, color="#334155", lw=1.0, linestyle=":")
    axB.invert_yaxis()
    axB.set_yticks(y_pos)
    axB.set_yticklabels([e[0] for e in entries], fontsize=8.2, fontweight="bold")
    axB.set_xlabel("Tamanho de Efeito Pareado Cohen's dz ± IC 95% Bootstrap", fontsize=9.5, fontweight="bold")
    axB.set_title("B. Convergência das 4 Escalas vs. Controle Negativo Sham", fontsize=11.0, fontweight="bold", loc="left")
    axB.grid(axis="x", color="#E2E8F0", linestyle="--", alpha=0.8)
    max_x = max(v + h for v, h in zip(vals, hi_err)) * 1.28
    axB.set_xlim(-max_x * 0.08, max_x)
    for bar, v, h in zip(bars, vals, hi_err):
        axB.text(v + h + max_x * 0.02, bar.get_y() + bar.get_height() / 2, pt(v, 2, True), va="center", fontsize=8.2, fontweight="bold", color="#0F172A")
    axB.legend(frameon=True, facecolor="white", fontsize=8.0, loc="lower right")

    # Panel C: Ablação Fatorial em 6 Braços (N = 10.000 — isolando CSV Empírico Puro!)
    axC = fig.add_subplot(gs[1, 0])
    arms = [
        ("Sham A'\n(Nulo)", l2["sham_control"]["approach_a_prime_pct"], "#94A3B8"),
        ("C_CONV\n(Base)", l2["approach_pre_pct"], col_pre),
        ("+Cache\n384-FIFO", l2["ablation_6arm"]["abl_cache_only"]["approach_pct"], "#64748B"),
        ("+Paridade\nDieta", l2["ablation_6arm"]["abl_diet_only"]["approach_pct"], col_amber),
        ("+Combate\nJusto", l2["ablation_6arm"]["abl_combat_only"]["approach_pct"], col_purple),
        ("CSV Puro\n(0 qual.)", l2["ablation_6arm"]["abl_pure_csv"]["approach_pct"], col_post),
        ("C_NEURO\nCompleto", l2["approach_post_pct"], col_teal),
    ]
    xa = np.arange(len(arms))
    barsC = axC.bar(xa, [a[1] for a in arms], color=[a[2] for a in arms], width=0.62, edgecolor="#0F172A", lw=0.7)
    for b, a in zip(barsC, arms):
        axC.text(b.get_x() + b.get_width() / 2, a[1] + 2.2, f"{pt(a[1], 1)}%", ha="center", fontsize=8.4, fontweight="bold", color="#0F172A")
    axC.set_ylim(0, 108)
    axC.set_xticks(xa)
    axC.set_xticklabels([a[0] for a in arms], fontsize=8.2, fontweight="bold")
    axC.set_ylabel("Cérebros em Aproximação Líquida OpAL (%, N = 10.000)", fontsize=9.6, fontweight="bold")
    axC.set_title("C. Ablação Fatorial em 6 Braços (Isolamento de Telemetria CSV Pura)", fontsize=11.0, fontweight="bold", loc="left")
    axC.grid(axis="y", color="#E2E8F0", linestyle="--", alpha=0.8)

    # Panel D: Mapa de Calor da Análise de Sensibilidade Global 5x5 (250.000 Cérebros em GPU)
    axD = fig.add_subplot(gs[1, 1])
    mat_post = arrs["sens5x5_post_pct"]
    mat_delta = arrs["sens5x5_delta_pp"]
    leaks = arrs["sens5x5_leak_grid"]
    lams = arrs["sens5x5_lam_grid"]
    imD = axD.imshow(mat_post, aspect="auto", cmap="YlGnBu", vmin=65.0, vmax=96.0)
    axD.set_xticks(np.arange(len(lams)))
    axD.set_xticklabels([pt(x, 2) for x in lams], fontsize=8.8, fontweight="bold")
    axD.set_yticks(np.arange(len(leaks)))
    axD.set_yticklabels([pt(x, 3) for x in leaks], fontsize=8.8, fontweight="bold")
    axD.set_xlabel(r"Mediana Populacional de Aversão à Perda ($\lambda_{\mathrm{med}}$)", fontsize=9.6, fontweight="bold")
    axD.set_ylabel("Decaimento do Crítico OpAL (critic_leak)", fontsize=9.6, fontweight="bold")
    axD.set_title("D. Sensibilidade Global 5×5 (250.000 Cérebros): Aprox. C_NEURO & Δpp", fontsize=11.0, fontweight="bold", loc="left")
    for r in range(len(leaks)):
        for c in range(len(lams)):
            v_p = float(mat_post[r, c])
            v_d = float(mat_delta[r, c])
            tc = "white" if v_p > 82.0 else "#0F172A"
            axD.text(c, r, f"{pt(v_p, 1)}%\n({pt(v_d, 1, True)})", ha="center", va="center", fontsize=7.9, fontweight="bold", color=tc)
    cbD = plt.colorbar(imD, ax=axD, fraction=0.048, pad=0.03)
    cbD.set_label("Aproximação C_NEURO (%)", fontsize=8.8, fontweight="bold")

    fig.savefig(dest_path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)
    arrs = np.load(NPZ_PATH)

    print("[Ultra-HD Render 300 DPI] Figura 7: Superfície Cortical 3D fsaverage6 (2×2 sem crowding)...")
    render_fig7_cortical_surface(report, arrs, OUT_DIR / "fig7_cortical_surface_heatmap.png")

    print("[Ultra-HD Render 300 DPI] Figura 8: Cortes ICBM152 1 mm + Matriz Interpretativa de 13 Sistemas...")
    render_fig8_subcortical_and_circuits(report, arrs, OUT_DIR / "fig8_subcortical_mri_and_circuits.png")

    print("[Ultra-HD Render 300 DPI] Figura 9: AdEx Lei de Dale + STDP por Sinapse & Circuitos Mesoscópicos...")
    render_fig9_adex_and_meso(report, arrs, OUT_DIR / "fig9_biophysical_adex_stdp_and_meso.png")

    print("[Ultra-HD Render 300 DPI] Figura 10: Sobrevivência Kaplan-Meier, Convergência vs Sham, Ablação & Sensibilidade 5×5...")
    render_fig10_survival_convergence_ablation_sensitivity(report, arrs, OUT_DIR / "fig10_survival_playtime_convergence_ablation.png")
    print("[Ultra-HD Render 300 DPI] TODAS AS 4 FIGURAS ULTRA-HD CONCLUÍDAS COM SUCESSO!")


if __name__ == "__main__":
    main()
