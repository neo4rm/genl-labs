# NCA-GENL hands-on labs

Six Jupyter notebooks covering the NVIDIA Generative AI LLMs Associate exam domains.
Each has explanations, **TODO** exercises with hidden solutions, and exam-style check questions at the end.

The labs pick the best device automatically: `cuda` (NVIDIA) → `mps` (Apple-Silicon GPU) → `cpu`.
Almost everything runs on a Mac with Apple Silicon. Only two small parts need an NVIDIA GPU (see the table).

## How to run

### Option A — locally on your Mac (default)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
.venv/bin/jupyter lab            # or open the .ipynb in IntelliJ and pick the .venv interpreter
```
Run cells top to bottom. Try each TODO before opening its solution.

### Option B — Google Colab (for the CUDA-only parts)

1. Go to https://colab.research.google.com → **File → Upload notebook** → pick a lab.
2. **Runtime → Change runtime type → T4 GPU** (free tier is enough).
3. Run cells top to bottom.

## Schedule (fits the 4-week plan)

**New to AI?** Every lab starts with a **section 0: prerequisite** that explains the background in plain language
(Lab 1: attention · Lab 2: how LLMs write text · Lab 3: RAG · Lab 4: how training and LoRA work ·
Lab 5: data tools and metrics · Lab 6: memory, speed and safety). Read it before the code, then check the
*What the exam expects* table at its end.

| Week | Lab | Exam domains | Where to run |
|---|---|---|---|
| 1 | **Lab 1** — Tokens, embeddings, attention from scratch | Core ML (30%) | ✅ Mac |
| 2 | **Lab 2** — Prompting + decoding (greedy, beam, temperature, top-p, JSON output) | Core ML, Experimentation | ✅ Mac (MPS) |
| 2 | **Lab 3** — RAG from scratch (chunking, FAISS, reranking, hit-rate eval) | Software Dev, Core ML | ✅ Mac (MPS) |
| 3 | **Lab 4** — LoRA fine-tuning + hyperparameter experiments | Experimentation (22%) | ✅ Mac (MPS) |
| 3 | **Lab 5** — pandas, spaCy, precision/recall/F1, BLEU, ROUGE, perplexity | Data Analysis (14%) | ✅ Mac · §7 cuDF bonus → ☁️ CUDA |
| 3–4 | **Lab 6** — Quantization, KV cache, batching, ONNX, guardrails, bias, NVIDIA stack map | Software Dev, Trustworthy AI | ✅ Mac · §1 INT8/4-bit → ☁️ CUDA |

Week 4: re-do the "Check yourself" questions from every lab, then take timed practice tests.

### What needs an NVIDIA GPU, and why

| Part | Why the Mac can't do it | Free option | Paid option |
|---|---|---|---|
| Lab 6 §1: INT8 / NF4 quantization | `bitsandbytes` kernels are CUDA-only | Colab T4 | Colab Pay As You Go |
| Lab 5 §7: RAPIDS cuDF (bonus) | RAPIDS is CUDA-only | Colab T4 or Kaggle | — |
| Optional: try NIM / TensorRT-LLM / Triton yourself | NVIDIA software, needs NVIDIA GPU | build.nvidia.com (hosted NIM API, free credits) | RunPod / Lambda GPU + NVIDIA containers |

## Where to get an NVIDIA GPU

Prices are approximate. Check the provider's site before paying.

| Service | What you get | Cost | Good for |
|---|---|---|---|
| **Google Colab (free)** | T4 16 GB, sessions disconnect, limited hours | Free | Lab 6 §1, Lab 5 §7 — enough for this course |
| **Kaggle Notebooks** | T4 ×2 or P100, ~30 GPU-hours/week | Free | Same as above, more reliable quota |
| **Colab Pay As You Go / Colab Pro** | 100 compute units; T4 ≈ 2 units/h, L4 ≈ 5/h, A100 ≈ 12/h | ~$10 (one-off or monthly) | Simplest paid upgrade. No setup, same notebooks |
| **build.nvidia.com** | Hosted NVIDIA NIM endpoints (OpenAI-compatible API) | Free credits | Calling NIM for real, which the exam names a lot |
| **NVIDIA DLI courses** | Courses with a cloud GPU environment included | Some free, others ~$30–90 | Official NVIDIA material (NeMo, RAG, TensorRT) |
| **Lightning AI Studios** | Cloud VS Code/Jupyter with GPUs, SSH from IntelliJ | Free monthly credits, then pay per hour | IDE-style work on a real GPU |
| **RunPod / Vast.ai** | Rent a GPU by the hour (RTX 4090, A100, H100), SSH + Jupyter | ~$0.30–0.70/h (4090), ~$1–2/h (A100) | Bigger fine-tuning, TensorRT-LLM/Triton containers |

**Recommendation:** do Labs 1–6 on the Mac. Run the two CUDA parts on free Colab. If you want to pay for anything,
**Colab Pay As You Go (~$10)** is the easiest. Use **RunPod** only if you want to try TensorRT-LLM / Triton hands-on.

## Tips

- After each lab, write 5 lines in your own words: what surprised you, and the exam terms you met.
- The NVIDIA tool table at the end of Lab 6 is worth memorising. The exam names NeMo, NIM, Triton, TensorRT-LLM and RAPIDS directly.
- If a cell fails because of a library version, run `%pip install -U transformers` and restart the kernel.
- On the Mac, if an operation is not supported on MPS, set `PYTORCH_ENABLE_MPS_FALLBACK=1` before starting Jupyter to fall back to CPU for that op.
