# chinese-embedding-cmteb

Lightweight reproduction of Chinese sentence embedding training and C-MTEB evaluation.

The project trains a Sentence-Transformer style dual-encoder from `hfl/chinese-roberta-wwm-ext` on positive LCQMC sentence pairs, then evaluates the resulting embedding model on selected Mandarin Chinese sentence similarity tasks from MTEB.

## Scope

- Base encoder: `hfl/chinese-roberta-wwm-ext`
- Pooling: mean pooling over token embeddings
- Training data: positive pairs from `mteb/LCQMC`
- Loss: `MultipleNegativesRankingLoss`
- Evaluation tasks: `LCQMC`, `BQ`, `ATEC`, `AFQMC`
- Runtime policy: use a temporary venv that inherits `torch_cuda`; do not install packages into `torch_cuda`

This is intentionally a lightweight reproduction, not a full 35-task C-MTEB benchmark run.

## Environment

The local reproduction environment used:

- OS: Windows / PowerShell
- Python base: `C:\Project\anaconda3\envs\torch_cuda\python.exe`
- GPU: NVIDIA GeForce RTX 5070 Ti
- PyTorch: `2.8.0.dev20250317+cu128`, inherited from `torch_cuda`
- sentence-transformers: `5.5.0`
- transformers: `5.8.0`
- datasets: `4.8.5`
- mteb: `2.12.30`

Create and validate the temporary environment:

```powershell
.\scripts\setup_temp_env.ps1
```

Run the complete lightweight reproduction:

```powershell
.\scripts\run_all.ps1
```

Run a quick smoke test:

```powershell
.\scripts\run_all.ps1 -SmokeTest
```

The temporary venv is removed automatically by `run_all.ps1` unless `-KeepEnv` is passed.

## Outputs

- Trained model: `outputs/model/final/`
- MTEB JSON results: `results/**/*.json`
- Summary table: `results/summary.csv`

`outputs/` is ignored by Git because model weights are reproducible artifacts.

## Default Parameters

| Setting | Value |
| --- | --- |
| Max train samples | 10,000 positive LCQMC pairs |
| Epochs | 1 |
| Train batch size | 32 |
| Eval batch size | 64 |
| Learning rate | 2e-5 |
| Max sequence length | 64 |
| Seed | 42 |

## Results

The latest run summary is stored in `results/summary.csv`.

| Task | Split | Metric | Score |
| --- | --- | --- | --- |
| AFQMC | validation | main_score | 0.191321 |
| ATEC | test | main_score | 0.269508 |
| BQ | test | main_score | 0.413216 |
| LCQMC | test | main_score | 0.673416 |

## References

- [MTEB GitHub](https://github.com/embeddings-benchmark/mteb)
- [mteb/LCQMC dataset card](https://huggingface.co/datasets/mteb/LCQMC)
- [Sentence Transformers documentation](https://sbert.net/)
- [C-Pack paper](https://arxiv.org/abs/2309.07597)
- [MTEB paper](https://arxiv.org/abs/2210.07316)
