"""
Turns text into search vectors with all-MiniLM-L6-v2.

Runs the model's ONNX version, which needs no PyTorch and gives the same vectors as
sentence-transformers. Run this file to download the model; Vercel does so on each build.
"""

import hashlib
import os
import shutil
import urllib.request

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_URL = ("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
             "1110a243fdf4706b3f48f1d95db1a4f5529b4d41/")
# Local file name: (path on Hugging Face, SHA-256)
MODEL_FILES = {
    "model.onnx": ("onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
    "tokenizer.json": ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", MODEL_NAME)
MAX_TOKENS = 256  # The model was built for this length; longer text is cut off


def download_model(folder=MODEL_DIR):
    """Download any missing model files and return their folder"""
    os.makedirs(folder, exist_ok=True)
    for name, (remote_path, sha256) in MODEL_FILES.items():
        path = os.path.join(folder, name)
        if os.path.exists(path):
            continue
        print(f"   Downloading {name}...")
        partial = f"{path}.{os.getpid()}.part"
        with urllib.request.urlopen(MODEL_URL + remote_path, timeout=60) as source, open(partial, "wb") as target:
            shutil.copyfileobj(source, target)
        with open(partial, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != sha256:
                raise RuntimeError(f"{name} did not download correctly. Try again.")
        os.replace(partial, path)
    return folder


class Embedder:
    def __init__(self):
        import onnxruntime
        from tokenizers import Tokenizer

        folder = MODEL_DIR
        if os.getenv("VERCEL") and not os.path.exists(os.path.join(folder, "model.onnx")):
            folder = "/tmp/" + MODEL_NAME  # The only folder a running Vercel function can write to
        download_model(folder)

        self.tokenizer = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding()
        self.session = onnxruntime.InferenceSession(
            os.path.join(folder, "model.onnx"), providers=["CPUExecutionProvider"])

    def encode(self, texts, batch_size=32):
        """One unit-length vector per text, as a float32 array"""
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer.encode_batch(list(texts[start:start + batch_size]))
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            tokens = self.session.run(None, {
                "input_ids": np.array([e.ids for e in batch], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(mask),
            })[0]
            # Average the word vectors, ignoring padding, then scale to length 1
            weights = mask[..., None].astype(np.float32)
            mean = (tokens * weights).sum(axis=1) / weights.sum(axis=1)
            vectors.append(mean / np.linalg.norm(mean, axis=1, keepdims=True))
        return np.concatenate(vectors).astype(np.float32)


if __name__ == "__main__":
    print("Model ready in", download_model())
