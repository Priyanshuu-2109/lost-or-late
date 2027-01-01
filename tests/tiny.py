"""A tiny random-weight Gemma 3 and made-up questions. Its outputs mean nothing and never go to results/."""
import random

import torch

from src.score import Scorer

TEMPLATE = ("{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{{ m['content'] | trim }}"
            "<end_of_turn>\n{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")

LEXICON = {"भारत": "bharat", "की": "ki", "राजधानी": "rajdhani", "नदी": "nadi", "पानी": "pani",
           "बड़ी": "badi", "शहर": "shahar", "देश": "desh", "पहाड़": "pahad", "लाल": "lal", "रंग": "rang"}
WORDS = list(LEXICON) + ["पुस्तक", "विज्ञान", "समय", "गणित", "फल", "सूरज", "है", "में", "कौन-सी", "संख्या"]


def made_up_rows(n=60, seed=0):
    rng, rows = random.Random(seed), []
    for i in range(n):
        words = rng.sample(WORDS, 6)
        rows.append({"id": f"made_up/{i:03d}", "answer": rng.randrange(4),
                     "hi": [f"{words[0]} ({words[1]}) {words[2]}, {i} DNA क्या है?", *words[2:6]],
                     "en": [f"Made-up question {i}?", "red", "blue", "green", "black"]})
    return rows


def tiny_tokenizer():
    """Trained here, so no download is needed. Spaces become '▁', as in Gemma."""
    from tokenizers import Tokenizer, decoders, models, normalizers, trainers
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.decoder = decoders.Replace("▁", " ")
    special = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>"]
    text = [t for r in made_up_rows(200) for t in r["hi"] + r["en"]] + list(LEXICON.values())
    alphabet = [chr(c) for c in range(33, 127)] + [chr(c) for c in range(0x900, 0x980)] + ["▁", "\n"]
    tok.train_from_iterator(text, trainers.BpeTrainer(vocab_size=600, special_tokens=special,
                                                      initial_alphabet=alphabet, show_progress=False))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", eos_token="<eos>",
                                   pad_token="<pad>", unk_token="<unk>")
    fast.chat_template = TEMPLATE
    return fast


def tiny_scorer(tokenizer=None, layers=6, precision="float32"):
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig
    tokenizer = tokenizer or tiny_tokenizer()
    torch.manual_seed(0)
    config = Gemma3TextConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                              num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1,
                              head_dim=16, query_pre_attn_scalar=16, sliding_window=64,
                              max_position_embeddings=2048, initializer_range=0.5,
                              bos_token_id=2, eos_token_id=1, pad_token_id=0)
    model = Gemma3ForCausalLM(config).to(getattr(torch, precision))
    return Scorer(model, tokenizer, precision, {"handle": "tiny random weights"})
