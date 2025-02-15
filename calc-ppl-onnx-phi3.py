import onnxruntime as ort
from transformers import AutoTokenizer
import numpy as np
from datasets import load_dataset
import torch

# Model path 
model_path = [
    "/nas/arnab/islped/phi3/cuda/cuda-fp16/phi3-mini-4k-instruct-cuda-fp16.onnx", 
    "/nas/arnab/models/phi3-mini-4k-instruct/phi3-mini-4k-instruct-cuda-fp16.onnx",
    "/nas/arnab/models/phi3-mini-4k-instruct/phi3-mini-4k-instruct-cuda-fp16-newopset.onnx",
    "/nas/arnab/models/phi3-mini-4k-instruct/phi3-mini-4k-instruct-cuda-fp16-newopset_uint8.onnx",
    "/nas/arnab/models/phi3-mini-4k-instruct/phi3-mini-4k-instruct-cuda-fp16-newopset_uint4-reinflated.onnx"
    ]

# Load the ONNX model
session = ort.InferenceSession(model_path[3], providers=['CUDAExecutionProvider'])

# Load the tokenizer (replace with your model's tokenizer)
tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")

# Load WikiText-2 dataset
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")

# Join all the text in the dataset
full_text = "\n\n".join(dataset["text"])

# Tokenize the dataset
max_length = 4096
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
    attention_mask = np.ones_like(input_ids)
    
    # Prepare inputs
    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask
    }
    
    # Add past_key_values inputs
    for j in range(32):  # Assuming 32 layers, adjust if different
        for t in ["key", "value"]:
            name = f"past_key_values.{j}.{t}"
            if name in input_names:
                shape = input_shapes[name]
                # Convert string shape to tuple of integers
                if isinstance(shape[0], str):
                    shape = tuple(dim if isinstance(dim, int) else 1 for dim in shape)
                inputs[name] = np.zeros(shape, dtype=np.float16)
    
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