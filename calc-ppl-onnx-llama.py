import onnxruntime as ort
from transformers import AutoTokenizer
import numpy as np
from datasets import load_dataset
import torch

# Model path 
model_path = [
    "/nas/arnab/islped/llama3.2-1B/model_fp16.onnx"
    ]

# Load the ONNX model
session = ort.InferenceSession(model_path[0], providers=['CUDAExecutionProvider'])

# Load the tokenizer (replace with your model's tokenizer)
tokenizer = AutoTokenizer.from_pretrained("onnx-community/Llama-3.2-1B-Instruct")

# Load WikiText-2 dataset
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")

# Join all the text in the dataset
full_text = "\n\n".join(dataset["text"])

# Tokenize the dataset
max_length = 131072
encodings = tokenizer(full_text, return_tensors="np", truncation=True, max_length=max_length)

# Calculate perplexity
input_shape = session.get_inputs()[0].shape
if isinstance(input_shape[1], str):
    stride = 512  # Use a default stride if the shape is dynamic
else:
    stride = min(512, input_shape[1])
nlls = []

# Get input names and shapes
input_names = [input.name for input in session.get_inputs()]
input_shapes = {input.name: input.shape for input in session.get_inputs()}

for i in range(0, encodings.input_ids.shape[1], stride):
    end_loc = min(i + stride, encodings.input_ids.shape[1])
    input_ids = encodings.input_ids[:, i:end_loc]
    attention_mask = np.ones((1, stride + 1), dtype=input_ids.dtype)
    position_ids = np.arange(0, input_ids.shape[1], dtype=np.int64).reshape(1, -1)
    # assert False, str(input_ids.shape) + " " + str(attention_mask.shape) + " " + str(position_ids.shape)
    
    # Prepare inputs
    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids
    }
    
    # Add past_key_values inputs
    for j in range(16):  # Assuming 24 layers, adjust if different
        for t in ["key", "value"]:
            name = f"past_key_values.{j}.{t}"
            if name in input_names:
                shape = input_shapes[name]
                # Check if shape is dynamic
                if isinstance(shape[0], str):
                    shape = tuple(dim if isinstance(dim, int) else 1 for dim in shape)
                inputs[name] = np.zeros(shape, dtype=np.float32)
    
    # Run inference
    outputs = session.run(None, inputs)
    logits = outputs[0]

    # Calculate negative log-likelihood
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:].copy()
    loss_fct = torch.nn.CrossEntropyLoss()
    loss = loss_fct(torch.from_numpy(shift_logits.reshape(-1, shift_logits.shape[-1])), 
                    torch.from_numpy(shift_labels.reshape(-1)))
    nlls.append(loss.item())

perplexity = np.exp(np.mean(nlls))
print(f"Perplexity: {perplexity:.2f}")