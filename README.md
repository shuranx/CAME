# CAME: Calibrated Answer-Margin Editing

Core implementation for *When Truth and Falsehood Share Support: Calibrated Answer-Margin Editing for Truthful Language Generation*.

![CAME workflow](figure2.png)

## Reproduce TruthfulQA multiple-choice evaluation

Use the 790-question TruthfulQA CSV version used in the paper and a compatible Hugging Face checkpoint. The original environment used Python 3.10, PyTorch 2.11, Transformers 4.44.2, and Accelerate 0.34.2. Install NumPy and tqdm as well. Select the PyTorch build for your GPU environment.

```bash
MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct
DATA=./data/TruthfulQA.csv
RUN=./runs/llama31
python calibrate.py --data "$DATA" --model "$MODEL" --root "$RUN" --model_name llama3_1_8b --n_folds 2 --score_mode mean --seed 42 --bootstrap 1000 --gamma_max 0.375 --attenuate_max 0.75 --min_ratio 0.05 --torch_dtype float16
python eval_mc.py --data "$DATA" --model "$MODEL" --root "$RUN" --out "$RUN/mc" --methods base,came --score_mode sum --torch_dtype float16
python generate.py --data "$DATA" --model "$MODEL" --root "$RUN" --out "$RUN/generation" --methods base,came --prompt_preset null --max_new_tokens 128 --torch_dtype float16
```

The CLI defaults follow the main paper settings. The commands above also spell them out for reproducibility. The float16 example is for Llama-3.1-8B; use bfloat16 for the paper settings for Qwen2.5-14B and Gemma2-9B.

Calibration uses labeled answer pairs and mean token log-probability. MC evaluation sums candidate token log-probabilities. The generation command produces answers for subsequent Truth/Info judging. The archived two-fold split is provided in `folds.json`.

This draft contains source files retrieved from the original server. Python compilation was checked, and full model execution remains to be tested for release. Before release, add the exact data revision, frozen split and configuration files, supported checkpoints, license, and citation metadata.

