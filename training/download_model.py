
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

save_path = "models/qwen2.5-0.5b"

print("Downloading tokenizer...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Downloading model...", flush=True)

model = AutoModelForCausalLM.from_pretrained(model_name)

print("Saving tokenizer locally...", flush=True)

tokenizer.save_pretrained(save_path)

print("Saving model locally...", flush=True)

model.save_pretrained(save_path)

print("\nModel downloaded successfully!")
print("Model saved to:", save_path)
