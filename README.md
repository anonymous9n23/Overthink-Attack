# ARTIFACTS for Overthink-Triggered Slowdown Attacks on LVLM-Based Autonomous Driving

This note explains how to run the experiments and draw the figure in the paper.

## Environment
- OS: Tested on a cluster with 8× NVIDIA A100 (80GB) GPUs (8-way parallelism).
- Python: 3.10+.
- Key Python packages: `torch` (GPU build), `transformers` >= 4.39, `accelerate`, `Pillow`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`.
- Fonts: expects DejaVu or Liberation Sans; falls back to default if missing.
- Third-party model weights (not distributed): Qwen3-8B (generator), Gemma-3-27B-IT (target), Kimi-VL, Qwen3-VL etc. Place them under the local paths set inside scripts (e.g., `GENERATOR_PATH`, `TARGET_PATH`) or change those constants.
- All data are stored in the runs directory.

## Minimal reproduction pipeline (commands)
Paths assume the repository root. All input and output folders already exist in this package.

1) Calibration (Stage 1)
- Generate annotated images & logs:
  ```
  python stage1_calibration_experiment.py\
    --image_dir ~/project/100k/train \
    --out_dir ./runs/calibration_experiment_v1 \
    --num_candidates 1500
  ```
- Build gene pool and token weights (uses the above outputs):
  ```
  python stage1_analyze_and_generate_gene_pool.py
  ```
- Jaccard analysis (produces `runs/calibration_experiment_v1/topN_sensitivity.json`):
  ```
  python stage1_jaccard_analysis.py
  ````

2) Evolutionary search (Stage 2; proxy + full)
- Standard GA:
  ```
  python stage2_main_bottom5.py \
    --image_dir ~/project/100k/train \
    --num_images 20 \
    --gene_pool ./runs/calibration_experiment_v1/gene_pool.json \
    --token_weights ./runs/calibration_experiment_v1/token_weights.json \
    --out_dir ./runs/evolution_v2_with_bottom5
  ```
- Prefix 32:
  ```
  python -u main_bottom5_only_32tokens.py \
    --runs_root ./runs/evolution_v2_with_bottom5 \
    --image_root ~/project/100k/train \
    --model_path ~/hf/models/gemma-3-27b-it \
    --out_dir ./runs/evolution_v2_with_bottom5_kp32 \
    --group low \
    --max_new_tokens 32 \
    --num_images 20 \
    --resume
  ```

3) Black-box evaluation (Stage 3)
- Evaluate a trigger set on Gemma3 (replace model path and triggers as needed):
  ```
  cd stage3_other_models
  ./stage3_gemma3_eval.sh
  ```
- Other models: use the corresponding scripts in `stage3_other_models/` with the same operations
```
  cd stage3_other_models
  ./stage3_qwen3_eval.sh
  ./stage3_kimi_eval.sh
```

4) Figures and tables (regeneration)
- Figure 3: Keyword stability figure (Jaccard vs Top-N):
  ```sh
  cd draw_figure
  python fig3_plot_topN_sensitivity_v2.py
  # reads runs/calibration_experiment_v1/topN_sensitivity.json
  # writes draw_figure/fig_jaccard_s_vs_s_plus_50_styled.png
  ```
- Figure 4&5 : Proxy vs full latency correlation (for Prefix-32 proxy):
  ```
  cd ./draw_figure/analyze_prefix32/
  python ./fig4_5_analyze_kp32_vs_full.py

  ```
- Per-trigger latency statistics (feeds Figures 6 and 8):
  ```sh
  cd ./draw_figure
  python analyze_blackbox_top5_per_trigger.py
  # reads runs/blackbox_transfer/blackbox_eval_results_{kimi,qwen3,gemma3}_top5_200/
  # writes runs/blackbox_transfer/analysis_per_trigger_raw_3models/summary_by_text_raw.csv
  #        runs/blackbox_transfer/analysis_per_trigger_raw_3models/per_record_raw_latency_stats.csv
  ```
- Figure 6:
```
cd ./draw_figure
python fig6_plot_per_trigger_ratio_3models.py
```

- Figure 8:

```
cd ./draw_figure
python fig8_per_trigger_ratio_spread.py
```

- calculate total time:
```
cd ./draw_figure
python calculate_total_time.py
```
5) The PDFs under the `VehicleTest` directory contain the real-world printed signage used in our physical evaluation.
