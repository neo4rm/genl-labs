# Lab Study & Teaching Preferences

Follow these guidelines whenever updating or explaining Labs 1–6 in this repository:

## Audience & Explanation Style
- **Software-developer mental models:** Explain ML/LLM concepts using clear engineering analogies (interfaces, loops, static analyzers, compilers, memory budgets) before formulas.
- **Simple everyday English examples:** Keep code examples, prompts, and visual demos in short, everyday English (e.g., `"The cat chased a mouse"`, `"Dog bites man"`, `"Paris is the capital of"`) so domain jargon never adds extra cognitive load while learning core mechanics.
- **Not just chat:** Highlight where Transformers add real backend value (search, classification, NER, translation, structured JSON, RAG) vs. where deterministic code must stay in charge.
- **Exam focus:** Align explanations and check-yourself questions with **NVIDIA Certified Associate: Generative AI LLMs (NCA-GENL)** domains and scenario questions.

## Visuals & Notebook Hygiene (Colab-First)
- **Visual guides:** Put a short, plain-English **"Simple Guide: How to read..."** markdown cell directly above every heatmap or plot.
- **Clean plots:** Use wide spacing (`wspace` + dedicated colorbar axis) so subplot labels never overlap, and scale/design illustrative attention weights so charts are readable instead of saturating to 100%/0%.
- **Embedded diagrams in Colab:** Never rely on inline `data:image/...` inside Markdown cells (Colab blocks them). Display custom diagrams using runnable `IPython.display.Image(data=base64.b64decode(...))` code cells with `#@title Diagram: ...` and `cellView: "form"` so they render natively and persist cleanly.
- **Clean outputs:** Silence benign `transformers` checkpoint load reports (`hf_logging.set_verbosity_error()`) and re-run every edited code cell so the notebook stays green.

## Workflow & Privacy
- **Proactive additions:** When the user asks about something important for learning a lab, add the explanation/improvement directly to the notebook without waiting for approval first.
- **Privacy (strict):** Never include real employer, client, or proprietary company names or data anywhere in notebooks, diagrams, or docs—100% synthetic/public examples only.
