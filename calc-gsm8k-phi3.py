import onnxruntime as ort
from transformers import AutoTokenizer
from datasets import load_dataset
import numpy as np
from tqdm import tqdm

# Model path 
model_path = [
    "/nas/arnab/islped/phi3/cuda/cuda-fp16/phi3-mini-4k-instruct-cuda-fp16.onnx", 
    "/nas/arnab/models/phi3-mini-4k-instruct/phi3-mini-4k-instruct-cuda-fp16.onnx",
    "/nas/arnab/models/phi3-mini-4k-instruct/phi3-mini-4k-instruct-cuda-fp16-newopset.onnx",
    "/nas/arnab/models/phi3-mini-4k-instruct/phi3-mini-4k-instruct-cuda-fp16-newopset_uint8.onnx",
    "/nas/arnab/models/phi3-mini-4k-instruct/phi3-mini-4k-instruct-cuda-fp16-newopset_uint4-reinflated.onnx"
    ]

# Load the ONNX model
session = ort.InferenceSession(model_path[0], providers=['CUDAExecutionProvider'])

# Load the tokenizer (replace with your model's tokenizer)
tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")

# Load GSM8K dataset
dataset = load_dataset("gsm8k", "main")
test_data = dataset["test"]
train_data = dataset["train"]

n = len(train_data)
m = len(test_data)
print(n, m)


set1 = {"Janet's", "Roger", "There", "Leah", "Shawn", "There", "John", "A"}
set2 = {"ducks", "has", "are", "had", "has", "are", "has", "restaurant"}
set3 = {"lay", "5", "15", "32", "five", "10", "5", "served"}
set4 = {"16", "tennis", "trees", "chocolates", "toys.", "students", "marbles.", "10"}

for i in range(m):
    q = dataset['test'][i]['question']
    signature = q.split(" ")[:4]
    if signature[0] in set1 and signature[1] in set2 and signature[2] in set3 and signature[3] in set4:
        print(i, ": ", q)
