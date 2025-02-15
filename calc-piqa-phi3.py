import onnxruntime as ort
from transformers import AutoTokenizer
from datasets import load_dataset
import numpy as np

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

# Load the PIQA dataset
piqa_dataset = load_dataset("piqa", split="validation")

def evaluate_on_piqa(session, tokenizer, dataset):
    correct = 0
    total = 0
    
    # Get model input names
    input_names = [input.name for input in session.get_inputs()]
    input_shapes = {input.name: input.shape for input in session.get_inputs()}

    for example in dataset:
        goal = example["goal"]
        sol1 = example["sol1"]
        sol2 = example["sol2"]
        label = example["label"]

        # Tokenize inputs
        inputs1 = tokenizer(goal + " " + sol1, return_tensors="np", padding=True, truncation=True)
        inputs2 = tokenizer(goal + " " + sol2, return_tensors="np", padding=True, truncation=True)
        
        def prepare_inputs(tokenizer_output):
            feed = {name: tokenizer_output[name] for name in tokenizer_output if name in input_names}
            for j in range(32):  # Assuming 32 layers, adjust if different
                for t in ["key", "value"]:
                    name = f"past_key_values.{j}.{t}"
                    if name in input_names:
                        shape = input_shapes[name]
                        # Convert string shape to tuple of integers
                        if isinstance(shape[0], str):
                            shape = tuple(dim if isinstance(dim, int) else 1 for dim in shape)
                        feed[name] = np.zeros(shape, dtype=np.float16)
            return feed

        # Run inference
        outputs1 = session.run(None, prepare_inputs(inputs1))
        outputs2 = session.run(None, prepare_inputs(inputs2))

        # Get logits and compare
        logits1 = outputs1[0]
        logits2 = outputs2[0]
        
        pred = 0 if logits1.mean() > logits2.mean() else 1
        
        if pred == label:
            correct += 1
        total += 1

    accuracy = correct / total
    return accuracy

# Evaluate the model
accuracy = evaluate_on_piqa(session, tokenizer, piqa_dataset)
print(f"Accuracy on PIQA: {accuracy:.4f}")