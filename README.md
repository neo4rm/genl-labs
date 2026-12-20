# Generative AI & LLMs — Practical Hands-On Labs

Six Jupyter notebooks covering the full practical Generative AI & LLM engineering lifecycle — from tokens and attention internals to prompting, agents, RAG, fine-tuning, alignment, data curation, evaluation, inference optimization, deployment, and trustworthy AI.

Each lab has plain-language prerequisites, runnable code, **TODO** exercises with hidden solutions, and scenario-based check questions at the end.

The labs pick the best device automatically: `cuda` (NVIDIA GPU) → `mps` (Apple-Silicon GPU) → `cpu`.
Almost everything runs on a Mac with Apple Silicon. Only two small parts need an NVIDIA GPU (see the table).

## How to run

### Option A — locally on your Mac (default)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
.venv/bin/jupyter lab            # or open the .ipynb in your IDE and pick the .venv interpreter
```
Run cells top to bottom. Try each **TODO** before opening its solution.

### Option B — Google Colab (recommended for GPU / CUDA parts)

1. Go to https://colab.research.google.com → **File → Upload notebook** → pick a lab.
2. **Runtime → Change runtime type → T4 GPU** (free tier is enough for all 6 labs).
3. Run cells top to bottom.

## Study schedule (4-week practical plan)

**New to AI?** Every lab starts with a **section 0: prerequisite** that explains the background in plain language
(Lab 1: attention · Lab 2: how LLMs write text · Lab 3: RAG · Lab 4: how training, LoRA & alignment work ·
Lab 5: data tools, ML hygiene & metrics · Lab 6: memory, speed & safety). Read it before the code, then check the
*What the exam expects* table at its end.

| Week | Lab | Focus domains | Practical topics covered | Where to run |
|---|---|---|---|---|
| 1 | **Lab 1** — Tokens, embeddings, attention & Transformer blocks | Core ML (30%) | WordPiece/BPE/SentencePiece, embeddings, cosine similarity, attention + causal mask, MHA/GQA, LayerNorm/RMSNorm, GELU/SwiGLU, T5 encoder–decoder, contextual embeddings, **Diffusion/VAE/GAN vs. LLMs + PCA/K-Means & scikit-learn/Keras** | ✅ Mac or Colab |
| 2 | **Lab 2** — Prompting, decoding & tool-using agents | Core ML, Experimentation | Chat templates, zero/few-shot, CoT, greedy/beam/temperature/top-k/top-p/repetition penalty, structured JSON + validation retries, **ReAct tool-calling agent**, **prompt injection & context limits**, **chatbot memory, long-doc summarization, streaming & LangChain/LCEL/Gradio** | ✅ Mac (MPS) or Colab |
| 2 | **Lab 3** — RAG from scratch | Software Dev, Core ML | Chunking, FAISS vector search, cross-encoder reranking, grounded generation, Hit@k & MRR, **hybrid search (BM25 + dense + RRF)**, **metadata filtering, abstention & groundedness checks**, **RAGAS 4 metrics, HyDE & indirect prompt injection defense** | ✅ Mac (MPS) or Colab |
| 3 | **Lab 4** — LoRA fine-tuning, training mechanics & alignment | Experimentation (22%), Core ML | Baseline, LoRA/PEFT, training loop, `r`/`lr` sweeps, overfitting, adapter merge, **Cross-Entropy vs MSE, SGD vs AdamW, warmup/cosine LR, gradient accumulation, BF16/FP16**, **SFT → RLHF/DPO preference loss**, **Prefix/Adapters, distillation/pruning/PTQ vs QAT, W&B, A/B testing & RLHF Cohen's κ** | ✅ Mac (MPS) or Colab |
| 3 | **Lab 5** — Data analysis, ML hygiene & evaluation metrics | Data Analysis (14%), Experimentation | pandas EDA, NumPy vectorization, spaCy NER/lemmatization, TF-IDF baseline, precision/recall/F1, BLEU/ROUGE/perplexity, **deduplication, data leakage, k-fold CV, bias–variance tradeoff, drift**, **semantic eval, LLM-as-a-Judge & `pass@k`**, **$R^2$/MAE/RMSE, ROC vs PR-AUC, outliers/confounders, HF `datasets` Arrow/streaming & LM Evaluation Harness**, **§9 RAPIDS cuDF benchmark** | ✅ Mac · §9 cuDF → ☁️ CUDA |
| 3–4 | **Lab 6** — Optimization, deployment & trustworthy AI | Software Dev (24%), Trustworthy AI (10%) | FP32/FP16/INT8/NF4 quantization, KV cache + **KV memory calculator (MHA vs GQA)**, batching & **DP/TP/PP + PagedAttention + speculative decoding**, ONNX Runtime, **input + output guardrails, PII redaction & injection defense**, bias probing, **Prefill/TTFT vs Decode/TPOT, Tensor Cores, FSDP/ZeRO, privacy vs consent, LIME/SHAP XAI, NIST AI RMF, fairness & energy-conscious AI**, **NVIDIA stack drill (incl. NGC/NVAIE/Triton) + NIM client pattern** | ✅ Mac · §1 INT8/4-bit → ☁️ CUDA |

Week 4: re-do the **Check yourself** scenario questions from every lab without looking, then take timed practice tests.

### What needs an NVIDIA GPU, and why

| Part | Why a Mac can't run it | Free option | Paid option |
|---|---|---|---|
| Lab 6 §1: INT8 / NF4 quantization | `bitsandbytes` kernels are CUDA-only | Colab T4 | Colab Pay As You Go |
| Lab 5 §9: RAPIDS cuDF benchmark | RAPIDS is CUDA-only | Colab T4 or Kaggle | — |
| Optional: try NIM / TensorRT-LLM / Triton yourself | NVIDIA GPU serving software | build.nvidia.com (hosted NIM API, free credits) | RunPod / Lambda GPU + NVIDIA containers |

## Where to get an NVIDIA GPU

Prices are approximate. Check the provider's site before paying.

| Service | What you get | Cost | Good for |
|---|---|---|---|
| **Google Colab (free)** | T4 16 GB, sessions disconnect, limited hours | Free | Lab 6 §1, Lab 5 §9 — enough for all 6 labs |
| **Kaggle Notebooks** | T4 ×2 or P100, ~30 GPU-hours/week | Free | Same as above, more reliable quota |
| **Colab Pay As You Go / Colab Pro** | 100 compute units; T4 ≈ 2 units/h, L4 ≈ 5/h, A100 ≈ 12/h | ~$10 (one-off or monthly) | Simplest paid upgrade. No setup, same notebooks |
| **build.nvidia.com** | Hosted NVIDIA NIM endpoints (OpenAI-compatible API) | Free credits | Calling NIM endpoints for real |
| **NVIDIA DLI courses** | Courses with a cloud GPU environment included | Some free, others ~$30–90 | Official NVIDIA hands-on material (NeMo, RAG, TensorRT) |
| **Lightning AI Studios** | Cloud VS Code/Jupyter with GPUs | Free monthly credits, then pay per hour | IDE-style work on a real GPU |
| **RunPod / Vast.ai** | Rent a GPU by the hour (RTX 4090, A100, H100), SSH + Jupyter | ~$0.30–0.70/h (4090), ~$1–2/h (A100) | Bigger fine-tuning, TensorRT-LLM / Triton containers |

**Recommendation:** run Labs 1–6 on Colab T4 (or locally on Mac + free Colab for the CUDA parts).

## Practical study tips

- After each lab, write 5 lines in your own words: what broke or surprised you, and which tool/metric/setting fixed it.
- Practice **diagnosing scenarios**: *"high RAG latency → reranker/top-k"*, *"OOM during inference → quantize + GQA/smaller batch"*, *"train ↑ while val ↓ → overfitting"*, *"paraphrase scores low on BLEU → use semantic similarity / LLM-as-a-Judge"*.
- Drill the NVIDIA stack quiz at the end of Lab 6 until you score 100% — know when to pick **NeMo, NeMo Curator, NeMo Retriever, NeMo Guardrails, NIM, TensorRT-LLM, Triton, RAPIDS, cuVS, NCCL, NGC, NVIDIA AI Enterprise**.
- If a cell fails because of a library version, run `%pip install -U transformers` and restart the kernel.
- On a Mac, if an op is not supported on MPS, set `PYTORCH_ENABLE_MPS_FALLBACK=1` before starting Jupyter.
