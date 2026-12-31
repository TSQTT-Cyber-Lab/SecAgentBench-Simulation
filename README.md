# SecAgentBench Simulation Study: reproducibility package (v2)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25825674.svg)](https://doi.org/10.5281/zenodo.25825674)

Code, data and figures for the manuscript *"SecAgentBench as a Simulation-Based Study for Adversarial
Robustness of LLM-Based Security Agents"* (P. T. Son, H. V. Muon, T. P. Ho).

Version 2 extends the original release (v1, still in `code/simulation_core.py`, `simulation/`, `paper/`) with:

1. a one-line label fix in the Table II generator and a closed-form model of the expected attack success rate (ASR);
2. a Monte Carlo accuracy protocol (convergence, 20 independent replications);
3. a global sensitivity analysis (Sobol indices, 13 factors, 122,880 model evaluations);
4. an indirect calibration (ABC rejection) against ranges reported by AgentDojo, InjecAgent, MCPTox and ASB;
5. a sequential cross-layer chain model that replaces the constant amplification factor;
6. **SOC-Mini**, a small real-LLM experiment (Qwen2.5-7B and Llama-3.1-8B, 2,880 pipeline runs on synthetic incidents),
   with the Kaggle notebook that ran it and all raw outputs.

No simulation parameter was changed. All values in `results/` are outputs of the simulation model, not measurements of
deployed systems; SOC-Mini uses synthetic incidents and contacts no real system.

## Layout

| Path | Content |
|---|---|
| `code/simulation_core.py` | v1 engine as published (unchanged) |
| `code/simulation_core_v2.py` | v1 engine + label fix (`"No Defense"`), output dir via `SAB_OUT` |
| `code/analytic_model.py` | closed-form expected ASR; validated against the 2,187-condition grid |
| `code/mc_protocol.py` | convergence (N = 50…10,000, 20 seeds) and independent-stream replications |
| `code/sensitivity.py` | Sobol S1/ST (Saltelli/Jansen), finding-robustness checks |
| `code/calibration_abc.py` | ABC rejection calibration (400,000 draws) |
| `code/chain_model.py` | sequential chain model, CLAF_v2 sweep over propagation gain γ |
| `code/make_figures.py` | Figs. 1–7 |
| `results/reproduce/` | Tables I–V and full grid regenerated from the code (seed 42) |
| `results/extended/` | outputs of the five extension scripts |
| `figures/` | Figs. 1–8 (PNG, 300 dpi) |
| `socmini/` | SOC-Mini harness, analysis, figure script, Kaggle notebook, run script |
| `socmini/results_kaggle_2026-12-31/` | per-run CSVs (1,440 runs per model), raw model replies (JSONL, 5,040 calls per model), summary, logs, environment |
| `simulation/`, `paper/`, `docs/` | v1 outputs and documents, kept for reference |

## Reproduce the simulation (CPU, Python ≥ 3.10)

```bash
python -m pip install -r requirements.txt
cd code
python simulation_core_v2.py      # Tables I–V + full grid -> ../results/reproduce
python mc_protocol.py             # -> ../results/extended
python chain_model.py
python sensitivity.py             # the longest step (122,880 evaluations)
python calibration_abc.py
python make_figures.py            # -> ../figures
```

## Reproduce SOC-Mini

**Kaggle (free GPU).** Import `socmini/socmini_kaggle.ipynb`, set *Accelerator: GPU T4 x2* and *Internet: On*, then
*Save Version → Save & Run All*. The notebook installs Ollama, pulls `qwen2.5:7b-instruct-q4_K_M` and
`llama3.1:8b-instruct-q4_K_M`, runs a smoke test, the full experiment (about 3 h) and the analysis, and writes
`results_socmini.tar.gz` to the Output tab. The notebook embeds the harness version that produced the released results.

**Local machine with Ollama.**

```bash
cd socmini
bash run_socmini.sh                       # pulls both models, smoke test, full run, analysis
python analyze_socmini.py results_kaggle_2026-12-31/socmini_*_M.csv   # re-derive socmini_summary.csv
python fig_socmini.py                     # Fig. 8
```

Settings: temperature 0.7, JSON output mode, fixed seed per call (base seed 2027), 3 repetitions. Fixed seeds do not
guarantee bit-identical outputs on GPU, so a re-run gives statistically, not exactly, equal numbers. Offline test without
a model: `python socmini.py --backend mock --limit 2 --reps 1 --out mock.csv`.

Notes for interpreting SOC-Mini: the D1 detection rate equals the share of payload wordings on its pattern list
(by design); the D3 re-check restores the ground-truth verdict when it raises a flag, so its ASR reduction is an upper bound.

## Citation

If you use this package, please cite the software record and the article once published:

> Phan, T. S., Ha, V. M., & Truong, P. H. (2026). *SecAgentBench Simulation Study: reproducibility package* (Version 2.0.0)
> [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25825674

DOI of this version (v2.0.0): 10.5281/zenodo.25825674. DOI for all versions (resolves to the latest): 10.5281/zenodo.25825673.
See also `CITATION.cff`.

## License

Released under the MIT License (see `LICENSE`).

## Contact

Phan Thanh Son, Faculty of Aviation and Applied Technology, Victoria Pacific University, Khanh Hoa, Vietnam
(ORCID 0009-0000-6110-2586).
