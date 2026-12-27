import numpy as np
import onnxruntime as ort
import torch
from scripts.transformers_06.model import GheremiahAI

ckpt = torch.load("checkpoints/gheremiah_chat.pt", map_location="cpu")
vocab_size = ckpt["model"]["head.weight"].shape[0]
size = ckpt["cfg"]["block_size"]
model = GheremiahAI(vocab_size, **ckpt["cfg"])
model.load_state_dict(ckpt["model"])
model.eval()

example = torch.randint(vocab_size, (1, 8))
seq = torch.export.Dim("seq", min=1, max=size)  # input length can vary
torch.onnx.export(
    model, (example,), "checkpoints/gheremiah_ai.onnx",

    input_names=["idx"], output_names=["logits"],
    dynamo=True, dynamic_shapes={"idx": {1: seq}}, external_data=False,
)

# check ONNX matches PyTorch, using a different length
test = torch.randint(vocab_size, (1, 20))
with torch.no_grad():
    expected = model(test).numpy()
session = ort.InferenceSession("checkpoints/gheremiah_ai.onnx")
actual = session.run(None, {"idx": test.numpy()})[0]
print("Match:", np.allclose(expected, actual, atol=1e-3))