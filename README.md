# Small language model for medical abbreviation expansion (Task 1)

LoRA adapter on Qwen2.5-1.5B-Instruct that expands medical abbreviations from context.
Task 2 (summarisation) is NOT done. See the report for what is missing.

## Reproduce
1. `pip install -r requirements.txt`
2. Data: first 5000 rows of MeDAL streamed from Hugging Face, cleaned and split by abstract (seed 42).
3. Adapter: download from Hugging Face (link in MODEL_CARD.md) and unzip into `adapter_out/final`.
4. `python demo.py` then type e.g. `T. Metformin 500 mg [[BD]] after meals`.

## Files
SOURCES.csv, SAFETY_RULES.md, AI_USAGE_LOG.md, data/ (train, val, test), reports/ (loss curve, refusal results).
