"""Prompts, model loading and option scores."""
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

LABELS = "ABCD"
INSTRUCTION = "Answer the following multiple-choice question."
REQUEST = "Reply with only one letter: A, B, C or D."
ALONE = "शब्द: "


# ---------- prompts ----------

def build_content(fields):
    """Return the user message and the start position of each of the five fields in it."""
    text, starts = INSTRUCTION + "\n\n", []
    for prefix, field in zip(["Question: ", "\n\nA. ", "\nB. ", "\nC. ", "\nD. "], fields):
        text += prefix
        starts.append(len(text))
        text += field
    return text + "\n\n" + REQUEST, starts


def last_token(offsets, last_char):
    """Index of the last token that covers the character at last_char."""
    hits = [i for i, (a, b) in enumerate(offsets) if a <= last_char < b]
    if not hits:
        raise ValueError(f"No token covers character {last_char}")
    return hits[-1]


def token_count(offsets, start, end):
    """How many tokens overlap the characters start to end."""
    return sum(1 for a, b in offsets if a < end and b > start)


def encode(tokenizer, text):
    """The text already contains the start token, so none is added. Check there is exactly one."""
    out = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if out["input_ids"].count(tokenizer.bos_token_id) != 1 or out["input_ids"][0] != tokenizer.bos_token_id:
        raise ValueError("The prompt must have exactly one start token, at the beginning")
    return out["input_ids"], out["offset_mapping"]


def build_prompt(tokenizer, question, version):
    """Token ids, plus the position and length in tokens of each Devanagari-origin word."""
    fields = question[version]
    content, starts = build_content(fields)
    text = tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)
    base = text.index(content)
    ids, offsets = encode(tokenizer, text)
    positions, lengths = [], []
    if version != "english":
        key = "deva" if version == "devanagari" else "roman"
        for word in question["words"]:
            a, b = (base + starts[word["field"]] + x for x in word[key + "_span"])
            if text[a:b] != word[key]:
                raise ValueError(f"Word position is wrong for {word[key]!r}")
            positions.append(last_token(offsets, b - 1))
            lengths.append(token_count(offsets, a, b))
    return {"ids": ids, "offsets": offsets, "text": text, "positions": positions, "lengths": lengths}


def alone_prompt(tokenizer, word):
    """The word in the fixed prompt, its last position, and its length in tokens."""
    prefix = tokenizer.bos_token + ALONE
    ids, offsets = encode(tokenizer, prefix + word)
    end = len(prefix) + len(word)
    return {"ids": ids, "positions": [last_token(offsets, end - 1)],
            "lengths": [token_count(offsets, len(prefix), end)]}


def label_ids(tokenizer):
    """Token ids of A to D, checked at the place where the answer is read."""
    text = tokenizer.apply_chat_template([{"role": "user", "content": "x"}],
                                         tokenize=False, add_generation_prompt=True)
    base = tokenizer(text, add_special_tokens=False)["input_ids"]
    found = []
    for label in LABELS:
        ids = tokenizer(text + label, add_special_tokens=False)["input_ids"]
        if ids[:-1] != base or len(ids) != len(base) + 1:
            raise ValueError(f"The label {label} is not a single token at the answer position")
        found.append(ids[-1])
    return found


# ---------- model ----------

def find_text_model(model):
    """The module that owns the decoder layers, with or without a multimodal wrapper."""
    for module in model.modules():
        if hasattr(module, "embed_tokens") and isinstance(getattr(module, "layers", None), torch.nn.ModuleList):
            return module
    raise RuntimeError("No decoder layers were found in this model")


class Scorer:
    """A model, its tokenizer, and one method that scores one prompt."""

    def __init__(self, model, tokenizer, precision, revision):
        self.model, self.tokenizer = model.eval(), tokenizer
        self.precision, self.revision = precision, revision
        self.text_model = find_text_model(model)
        self.layers = self.text_model.layers
        self.labels = label_ids(tokenizer)
        self.device = self.text_model.embed_tokens.weight.device
        head = model.get_output_embeddings().weight
        self.head = head[self.labels].detach().float().cpu()
        self.runs, self.seconds = 0, 0.0

    @torch.no_grad()
    def hidden(self, ids, timed=True):
        """Final hidden states after the last normalization: [tokens, width]."""
        start = time.time()
        batch = torch.tensor([ids], device=self.device)
        out = self.text_model(input_ids=batch, use_cache=False).last_hidden_state[0]
        if out.is_cuda:
            torch.cuda.synchronize()
        if timed:
            self.runs, self.seconds = self.runs + 1, self.seconds + time.time() - start
        return out

    def score(self, ids, hooks=None):
        """Scores of A to D at the last position, in float32. hooks: a context manager from patch.py."""
        with hooks or nullcontext():
            last = self.hidden(ids)[-1]
        scores = (self.head @ last.float().cpu()).numpy().astype(np.float64)
        if not np.isfinite(scores).all():
            raise FloatingPointError("A score is not finite")
        return scores


def margin(scores, answer):
    return float(scores[answer] - max(s for i, s in enumerate(scores) if i != answer))


def find_gemma(folder="/kaggle/input"):
    """Locate the attached Gemma files at runtime."""
    for path in sorted(Path(folder).rglob("config.json")) if Path(folder).exists() else []:
        if "gemma-3-4b-it" in path.as_posix() and (path.parent / "tokenizer.json").exists():
            return path.parent
    raise SystemExit("The Gemma 3 files were not found under /kaggle/input. Accept the Gemma licence at "
                     "https://www.kaggle.com/models/google/gemma-3 and attach the model, then run again.")


def model_revision(folder, handle):
    """Kaggle version plus file hashes and sizes: enough to identify the weights exactly."""
    from src.data import file_hash
    folder = Path(folder)
    return {"handle": handle,
            "sha256": {n: file_hash(folder / n) for n in ("config.json", "model.safetensors.index.json",
                                                          "tokenizer.json") if (folder / n).exists()},
            "weight_bytes": {p.name: p.stat().st_size for p in sorted(folder.glob("*.safetensors"))}}


def load_gemma(cfg, precision, folder=None):
    """Load Gemma split over the available GPUs. float16 is refused: it breaks Gemma 3."""
    import transformers
    types = {"float32": torch.float32, "bfloat16": torch.bfloat16}
    if precision not in types:
        raise ValueError(f"Precision must be float32 or bfloat16, not {precision}")
    if not torch.cuda.is_available():
        raise SystemExit("No GPU was found. Turn on the 'GPU T4 x2' accelerator.")
    folder = Path(folder or find_gemma())
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    version = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    name = "dtype" if version >= (4, 56) else "torch_dtype"
    loader = getattr(transformers, "AutoModelForImageTextToText")
    model = loader.from_pretrained(folder, device_map="auto", **{name: types[precision]})
    places = {str(p) for p in getattr(model, "hf_device_map", {}).values()}
    if places & {"cpu", "disk"}:
        raise SystemExit(f"The model does not fit on the GPUs in {precision} (placed on {sorted(places)}).")
    # Text part only: free the image encoder.
    for module in model.modules():
        if getattr(module, "vision_tower", None) is not None:
            module.vision_tower = None
            break
    torch.cuda.empty_cache()
    if next(find_text_model(model).parameters()).dtype != types[precision]:
        raise RuntimeError("The model was not loaded in the requested precision")
    return Scorer(model, tokenizer, precision, model_revision(folder, cfg["model_handle"]))
