from pathlib import Path
from unsloth import FastLanguageModel

MODEL_ID = "salahuddinburhan/Llama-3.1-8B-triage-4-Flatters"

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROMPT_PATH = PROJECT_DIR / "data" / "system_prompt.txt"

system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_ID, max_seq_length=512, load_in_4bit=True
)

FastLanguageModel.for_inference(model)

customer_message = input("Enter customer message: ")

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": customer_message},
]

inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt"
).to(model.device)

outputs = model.generate(input_ids=inputs, max_new_tokens=64, do_sample=False)

response = tokenizer.decode(outputs[0][inputs.shape[1] :], skip_special_tokens=True)

print("\nModel Response:")
print(response)
