# State-Dependent Stability-Informed (SDSI) Integrator

Companion code, Lean 4 formal proofs, and reproducible benchmark logs for:

> **Structure-Preserving Damping for Billion-Scale Neural ODEs: A Lean-4-Verified, Memory-Efficient SDSI Framework on Unified Architectures**  
> **Ales Jandera** (ORCID: [0009-0005-6462-7309](https://orcid.org/0009-0005-6462-7309))  
> Institute of Control and Informatization of Production Processes (URaIVP), Faculty of Mining, Ecology, Process Control and Geotechnologies (FBERG), Technical University of Košice (TUKE), Slovakia.

---

## Repository Structure

```text
.
├── lean_proofs/                          # Lean 4 (v4.37.1 + Mathlib) machine-verified proofs
│   ├── LeanProofs/SDSI.lean              # All 12 theorems & counterexample (zero `sorry`)
│   ├── LeanProofs/Basic.lean
│   ├── LeanProofs.lean
│   ├── lakefile.toml
│   ├── lake-manifest.json
│   └── lean-toolchain
├── semi_stoichadtic_sdsi/                # Core SDSI integrator & reproducible experiments
│   ├── sdsi.py                           # Cache-tiled JAX/XLA SDSI integrator (in-place buffer donation)
│   ├── brain.py                          # N = 8 x 10^9 bfloat16 UMA benchmark & T = 100 stiffness ablation
│   ├── plot_stability.py                 # Exact 6-panel complex stability region plotter (Theorem 4)
│   ├── reservoir_benchmarks.py           # 40D Lorenz-96 chaos & leakage-free 8-year Bitcoin benchmarks
│   ├── sdsi_kaggle.py                    # External Kaggle EEG / Delhi Climate CSV benchmark runner
│   ├── sdsi_sequence_mixer.py            # Formalized PyTorch 2 Causal SDSI Sequence Mixer vs. Transformer
│   ├── benchmark_8b_results.json         # Raw Apple M1 Max (64 GB UMA) 8B benchmark log
│   ├── reservoir_benchmark_results.json  # Raw Lorenz-96 & Bitcoin reservoir benchmark log
│   ├── sequence_mixer_results.json       # Raw L = 48..16,384 scaling & Tiny Shakespeare PPL log
│   └── stability.png                     # Generated stability region figure (300 DPI)
├── python/
│   ├── bitcoin.py                        # Standalone leakage-free Bitcoin behavioral forecasting script
│   ├── traffic.py                        # Traffic sensor experiments
│   └── trafic_senfor_clean.py
├── bitcoin_behavioral_dataset.csv        # 8-year daily Bitcoin behavioral/volatility dataset
├── experiment_7_2_traffic.m              # MATLAB traffic reference script
├── requirements.txt
└── LICENSE
```

---

## 1. Machine-Verified Proofs (Lean 4)

All 12 theoretical results—including explicit $\mathcal{O}(\Delta t^2)$ first-order consistency, global Lipschitz stability and $\mathcal{O}(\Delta t)$ convergence on $[0, T]$, unconditional discrete $\ell_2$ energy contractivity for all $\Delta t > 0$ whenever $\alpha \ge 1/2$ (with monotone sign preservation for $\alpha \ge 1$), closed-form complex stability $G_\alpha(z_A, z_L)$, L-stability at $\alpha = 1$, and a counterexample showing activation-only damping fails—are formalized in [`lean_proofs/LeanProofs/SDSI.lean`](lean_proofs/LeanProofs/SDSI.lean) with **zero `sorry` placeholders** and standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).

To verify locally with [elan / Lean 4](https://github.com/leanprover/elan):

```bash
cd lean_proofs
lake exe cache get
lake build LeanProofs
```

---

## 2. Python Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Reproducing Experiments & Figures

### A. 8-Billion-Node (`N = 8 x 10^9`, `bfloat16`) Benchmark & Stiffness Ablation
Runs cache-tiled JAX/XLA SDSI (`8000 x 10^6` tiles, `32 MB` SLC-resident working set, `donate_argnums=(0,)`) against Forward Euler and Midpoint RK2, plus the $T = 100$ $\alpha$-ablation:

```bash
python semi_stoichadtic_sdsi/brain.py
```

### B. Exact Complex Stability Regions (Figure 1 / Theorem 4)
```bash
python semi_stoichadtic_sdsi/plot_stability.py
```

### C. Cross-Domain Reservoir Computing (40D Lorenz-96 & Leakage-Free Bitcoin)
```bash
python semi_stoichadtic_sdsi/reservoir_benchmarks.py
python python/bitcoin.py
```

### D. External Kaggle Datasets (EEG Brainwave / Delhi Climate CSV)
Download the respective Kaggle CSV files locally and run:

```bash
python semi_stoichadtic_sdsi/sdsi_kaggle.py --help
```

### E. Causal SDSI Sequence Mixer vs. Parameter-Matched Transformer (`L = 48..16,384` & Tiny Shakespeare)
```bash
python semi_stoichadtic_sdsi/sdsi_sequence_mixer.py
```
*(Automatically downloads the public Tiny Shakespeare corpus on first run.)*

---

## Funding & Acknowledgments

This research was funded in part by the Slovak Research and Development Agency under contracts No. APVV-22-0508, No. APVV-18-0526, by the Slovak Grant Agency for Science under grant VEGA 1/0674/23, and the Cultural and Educational Grant Agency under grant KEGA 006TUKE-4/2024. Computational experiments on NVIDIA H200 architectures were supported in part by the PERUN HPC cluster under project ID `perun26011495`.

---

## License

This project is released under the [MIT License](LICENSE).
