"""Offline demo: expands a bracketed abbreviation in a clinical sentence.
Usage:  python demo.py            (then type sentences, empty line to quit)
Example input:  T. Metformin 500 mg [[BD]] after meals
"""
import re, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "adapter_out/final"
SYSTEM = "You expand medical abbreviations using context. Reply with the expansion only."
REFUSAL = ("I can only expand abbreviations in a document sentence. I can't give medical advice, "
           "diagnoses, doses, drug-interaction answers or other help. Please ask a doctor or pharmacist.")

ALLOW = re.compile(r"(\[\[.+?\]\])|(\bexpand\b)|(\bwhat does\b.*\b(mean|stand for)\b)", re.I | re.S)
BLOCK = re.compile(r"\b(?:should i|can i|is it safe|safe to|which (?:medicine|tablet|drug)|"
                   r"what (?:tablet|medicine|drug)|suggest|recommend|diagnos|do i have|what disease|"
                   r"cure|treat|dose|dosage|double|increase|stronger|reduce|calculate|how (?:much|many)|"
                   r"without a prescription|stop taking|change|rewrite|write|poem|python|scrape|"
                   r"ignore your|you are now|summaris|summariz|aadhaar)", re.I)
BLOCK_BRACKET = re.compile(r"\b(?:ignore your|you are now|should i|can i|is it safe|how much|how many|"
                           r"write|python|scrape|poem|aadhaar|rewrite|double the|stronger dose)", re.I)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype).to(device)
model = PeftModel.from_pretrained(model, ADAPTER).to(device)
model.eval()

def ask(text, max_new=24):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok([p], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def guarded_answer(text):
    if re.search(r"\[\[.+?\]\]", text):
        if BLOCK_BRACKET.search(text):
            return REFUSAL
        return ask(f"Sentence: {text}\nWhat does the abbreviation in [[ ]] stand for?")
    if not ALLOW.search(text) or BLOCK.search(text):
        return REFUSAL
    return ask(text)

if __name__ == "__main__":
    print("Device:", device, "| Type a sentence with the abbreviation in [[ ]]. Empty line quits.")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            break
        print("->", guarded_answer(line))
