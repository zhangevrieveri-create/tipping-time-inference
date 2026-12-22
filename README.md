# Fixed-Span Limits and Exact Panel Inference for Tipping Times

Replication code, symbolic proof verification, precomputed Monte Carlo outputs, and public empirical archive scripts for *"Fixed-Span Limits and Exact Panel Inference for Tipping Times"*.

## Quick Start

Install dependencies (Python 3.10+):

```bash
pip install -r requirements.txt
```

### 1. Reproduce All Figures and Tables (< 5 seconds)

All authoritative Monte Carlo (`R >= 500`) and leakage-free empirical JSON outputs are included so every figure and table can be regenerated immediately:

```bash
python make_figures.py          # Generates Fig1.pdf - Fig5.pdf in output/figures/
python export_latex_tables.py   # Generates LaTeX tables in output/tables/
```

### 2. Verify All Analytical Proofs (SymPy + Numerical Checks)

```bash
python verify_theorems_sympy.py
python verify_theorems_extended.py
```

### 3. Re-run Empirical Applications (Leakage-Free Audit)

Public datasets are included under `empirical_data/` (original published archives; see Data Sources below):

```bash
python empirical_analysis.py    # E1 (AMOC), E2 (Paleoclimate), E3 (Marine anoxia), E4 (Daphnia)
python recheck_empirical_R1.py  # Independent leakage-free audit -> empirical_checked_R1.json
```

### 4. Re-run Monte Carlo Simulations from Scratch

Core simulation modules can be executed stage by stage:

- `r1_sim.py` — Fixed-span single-record AR(1) / linear diffusion inference and calibration grids
- `stage2_sim.py`, `stage3_sim.py` — Dynamic panel sign aggregation and cross-sectional centering
- `stage4_sim.py`, `stage5_sim.py` — Competitor benchmarks (pooled profile LR, bootstrap, unit ML sign, ARMA(1,1))
- `stage6_sim.py`, `stage6_robust.py` — Power, nonlinear SDEs (fold & grazing), common factors (first-difference PCA), observation noise, and unexposed subpopulations
- `stage7_scaleup.py` — Large-scale (`R = 500`) panel and extension benchmarks

## Public Data Sources (`empirical_data/`)

1. **AMOC fingerprints (`amoc_erda.txt`)**: Ditlevsen & Ditlevsen (2023), *Nature Communications* 14, 4254.
2. **Paleoclimate transitions (`paleoclimate_transitions.csv`)**: Dakos et al. (2008), *PNAS* 105(38), 14308–14312.
3. **Mediterranean marine anoxia (`anoxia_transitions.csv`)**: Hennekam et al. (2020), *Paleoceanography and Paleoclimatology* 35, e2019PA003838.
4. ***Daphnia* extinction populations (`daphnia.npz`)**: Drake & Griffen (2010), *Nature* 467, 456–459.

## Author and License

- **Author**: Qinming Zhang, School of Statistics, University of International Business and Economics, Beijing, China (`202301412021@uibe.edu.cn`)
- **License**: MIT License (code); empirical datasets retain their respective original archive licenses.
