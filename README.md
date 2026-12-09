# When Truth and Falsehood Share Support: Calibrated Answer-Margin Editing for Truthful Language Generation

**AAAI 2027 · Python**

Shuran Lei, Shike Li, Hu Zhang, Jinyan Liu, Xiaokai Wang, Yazhou Han

Shanxi University

Official repository for our AAAI 2027 paper.

## Overview

CAME is an inference-time intervention method that improves LLM truthfulness by reweighting attention heads according to their stable signed effects on the truthful–false answer margin, without updating model parameters.

### CAME Framework

![CAME framework](figure2.png)

## Installation

```bash
git clone https://github.com/shuranx/CAME.git
cd CAME
pip install -r requirements.txt
```

## Usage

Use the 790-question TruthfulQA CSV version used in the paper and a compatible Hugging Face checkpoint. Run the following commands in the same shell. This example uses float16 for Llama-3.1-8B. The paper uses bfloat16 for Qwen2.5-14B and Gemma2-9B.

### 1. Calibration

Calibration uses labeled answer pairs and mean token log-probability. The archived two-fold split is available in [`folds.json`](folds.json).

```bash
MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct
DATA=./data/TruthfulQA.csv
RUN=./runs/llama31
python calibrate.py --data "$DATA" --model "$MODEL" --root "$RUN" --model_name llama3_1_8b --n_folds 2 --score_mode mean --seed 42 --bootstrap 1000 --gamma_max 0.375 --attenuate_max 0.75 --min_ratio 0.05 --torch_dtype float16
```

### 2. Multiple-choice Evaluation

Candidate scores sum token log-probabilities.

```bash
python eval_mc.py --data "$DATA" --model "$MODEL" --root "$RUN" --out "$RUN/mc" --methods base,came --score_mode sum --torch_dtype float16
```

### 3. Open-ended Generation

This command generates answers for separate Truth/Info scoring.

```bash
python generate.py --data "$DATA" --model "$MODEL" --root "$RUN" --out "$RUN/generation" --methods base,came --prompt_preset null --max_new_tokens 128 --torch_dtype float16
```

The calibration and multiple-choice evaluation workflow was verified end to end with Llama-3.1-8B-Instruct on all 790 TruthfulQA questions using the archived two-fold split.

## Citation

```bibtex
@inproceedings{lei2027came,
  title     = {When Truth and Falsehood Share Support: Calibrated Answer-Margin Editing for Truthful Language Generation},
  author    = {Lei, Shuran and Li, Shike and Zhang, Hu and Liu, Jinyan and Wang, Xiaokai and Han, Yazhou},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
