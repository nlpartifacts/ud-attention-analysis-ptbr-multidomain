"""
shared_config.py — Global Configuration for BERTimbau Attention Analysis
=========================================================================
All notebooks process EVERY .conllu file found in CONLLU_DIR so that
results are always corpus-comparative.

Project: Attention-based syntactic analysis of Brazilian Portuguese
Model:   BERTimbau (neuralmind/bert-base-portuguese-cased)
Corpora: UD Portuguese — all .conllu files discovered automatically
"""

import os, re, glob
from pathlib import Path

# ─── Global Constants ─────────────────────────────────────────────────────────

MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
MBERT_MODEL_NAME = "bert-base-multilingual-cased"

# Directory where .conllu files are stored (adjust if needed)
CONLLU_DIR = "."
SENTENCE_LIMIT = 8000

OUTPUT_DIR = Path("outputs")
HEATMAP_DIR = OUTPUT_DIR / "heatmaps"
FIGURES_DIR = OUTPUT_DIR / "figures"
for _d in [OUTPUT_DIR, HEATMAP_DIR, FIGURES_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# ─── Corpus Discovery ────────────────────────────────────────────────────────

def discover_corpora(directory: str = CONLLU_DIR) -> list[dict]:
    """
    Find every .conllu file in *directory*.
    Returns list of {"path", "name", "label"} dicts.
    """
    files = sorted(glob.glob(os.path.join(directory, "*.conllu")))
    if not files:
        raise FileNotFoundError(
            f"No .conllu files found in '{directory}'. "
            "Set CONLLU_DIR in shared_config.py to the correct path."
        )
    corpora = []
    for fpath in files:
        fname = os.path.basename(fpath)
        name = fname.replace(".conllu", "")
        label = name.replace("pt_", "").replace("-ud-", " ").replace("_", " ").title()
        corpora.append({"path": fpath, "name": name, "label": label})
    return corpora

# ─── Grammatical Pattern Definitions ─────────────────────────────────────────

GRAMMATICAL_PATTERNS = {
    "Ditransitive verb": {
        "conditions": lambda tokens: [
            (tok["id"], tok["form"], tok["head"], tokens[tok["head"]-1]["form"])
            for tok in tokens
            if tok["upos"] == "VERB"
            and any(c["deprel"] == "obj" and c["head"] == tok["id"] for c in tokens)
            and any(c["deprel"] == "iobj" and c["head"] == tok["id"] for c in tokens)
        ]
    },
    "Direct transitive verb": {
        "conditions": lambda tokens: [
            (tok["id"], tok["form"], tok["head"], tokens[tok["head"]-1]["form"])
            for tok in tokens
            if tok["deprel"] == "obj" and tok["head"] > 0
            and tokens[tok["head"]-1]["upos"] == "VERB"
        ]
    },
    "Indirect or oblique verbal complement": {
        "conditions": lambda tokens: [
            (tok["id"], tok["form"], tok["head"], tokens[tok["head"]-1]["form"])
            for tok in tokens
            if tok["deprel"] == "iobj" and tok["head"] > 0
            and tokens[tok["head"]-1]["upos"] == "VERB"
        ]
    },
    "Subordinate clause": {
        "conditions": lambda tokens: [
            (tok["id"], tok["form"], tok["head"], tokens[tok["head"]-1]["form"])
            for tok in tokens
            if tok["deprel"] in {"csubj","ccomp","advcl","xcomp","acl:relcl","mark"}
            and tok["head"] > 0
        ]
    },
    "Passive voice": {
        "conditions": lambda tokens: [
            (tok["id"], tok["form"], tok["head"], tokens[tok["head"]-1]["form"])
            for tok in tokens
            if tok["deprel"] in {"aux:pass","nsubj:pass"} and tok["head"] > 0
        ]
    },
    "Copular predication": {
        "conditions": lambda tokens: [
            (tok["id"], tok["form"], tok["head"], tokens[tok["head"]-1]["form"])
            for tok in tokens
            if tok["deprel"] == "cop" and tok["head"] > 0
        ]
    },
    "Reflexive pronoun": {
        "conditions": lambda tokens: [
            (tok["id"], tok["form"], tok["head"], tokens[tok["head"]-1]["form"])
            for tok in tokens
            if tok["deprel"].startswith("expl") and tok["head"] > 0
        ]
    },
    "Adverbial adjunct": {
        "conditions": lambda tokens: [
            (tok["id"], tok["form"], tok["head"], tokens[tok["head"]-1]["form"])
            for tok in tokens
            if tok["deprel"] == "advmod" and tok["upos"] == "ADV"
        ]
    },
}

PATTERN_SLUGS = {
    "Copular predication": "copular_predication",
    "Adverbial adjunct": "adverbial_adjunct",
    "Passive voice": "passive_voice",
    "Reflexive pronoun": "reflexive_pronoun",
    "Direct transitive verb": "direct_transitive_verb",
    "Indirect or oblique verbal complement": "indirect_oblique_verbal_complement",
    "Subordinate clause": "subordinate_clause",
    "Ditransitive verb": "ditransitive_verb",
}

# ─── Utility Functions ────────────────────────────────────────────────────────

def slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return re.sub(r"_+", "_", s).strip("_")

def load_conllu_sentences(path: str) -> list:
    from conllu import parse_incr
    with open(path, "r", encoding="utf-8") as f:
        return list(parse_incr(f))

def load_conllu_tokens(path: str, limit: int = SENTENCE_LIMIT) -> dict:
    from conllu import parse_incr
    sentences = {}
    with open(path, "r", encoding="utf-8") as f:
        for i, tokenlist in enumerate(parse_incr(f)):
            if len(tokenlist) > 1:
                sent_text = " ".join([t["form"] for t in tokenlist])
                sentences[i] = {"Tokens": tokenlist, "Sentence": sent_text}
            if i >= limit:
                break
    return sentences

def merge_subtokens(tokens: list, offsets: list) -> tuple:
    """
    Merge BERT subword tokens (## prefixed) back into full tokens.

    IMPORTANT: The returned merged list is shorter than the raw token list
    when words are split into subtokens. Indices in the merged list do NOT
    correspond to positions in the attention matrix. Use
    ``build_form_to_raw_index()`` to get attention-matrix-compatible indices.
    """
    merged_tokens, merged_offsets = [], []
    for token, offset in zip(tokens, offsets):
        if token.startswith("##") and merged_tokens:
            merged_tokens[-1] += token[2:]
            merged_offsets[-1][1] = offset[1]
        else:
            merged_tokens.append(token)
            merged_offsets.append(list(offset))
    return merged_tokens, merged_offsets


def build_form_to_raw_index(token_list: list) -> dict:
    """
    Build a mapping  {reconstructed_word_form → raw_subtoken_index}  that
    gives the position of the **first** subtoken of each word in the
    original (un-merged) token list.

    These raw indices are the ones the attention matrix is indexed by:
        ``attn_value = attentions[layer][0, head, raw_origin, raw_target]``

    Handles:
    - [CLS], [SEP], [PAD] (skipped)
    - ## continuation subtokens (merged into previous word)
    - Duplicate word forms (only the first occurrence is stored; use
      ``build_all_form_positions()`` when duplicates matter)

    Example::

        token_list = ["[CLS]", "document", "##os", "foram", "[SEP]"]
        # merged words:  "documentos" (raw 1), "foram" (raw 3)
        # result: {"documentos": 1, "foram": 3}
    """
    form_map: dict[str, int] = {}
    current_word = ""
    current_start = -1

    for i, tok in enumerate(token_list):
        if tok in ("[CLS]", "[SEP]", "[PAD]", "[UNK]"):
            # Flush any word being accumulated
            if current_word and current_word not in form_map:
                form_map[current_word] = current_start
            current_word = ""
            current_start = -1
            continue

        if tok.startswith("##"):
            # Continuation subtoken — extend current word
            current_word += tok[2:]
        else:
            # New word starts — flush previous
            if current_word and current_word not in form_map:
                form_map[current_word] = current_start
            current_word = tok
            current_start = i

    # Flush last word
    if current_word and current_word not in form_map:
        form_map[current_word] = current_start

    return form_map


def build_all_form_positions(token_list: list) -> dict:
    """
    Like ``build_form_to_raw_index`` but stores **all** raw positions
    for each word form (as a list), to handle sentences where the same
    word appears more than once.

    Returns ``{form: [raw_idx_1, raw_idx_2, ...]}``.
    """
    from collections import defaultdict
    form_map: dict[str, list[int]] = defaultdict(list)
    current_word = ""
    current_start = -1

    for i, tok in enumerate(token_list):
        if tok in ("[CLS]", "[SEP]", "[PAD]", "[UNK]"):
            if current_word:
                form_map[current_word].append(current_start)
            current_word = ""
            current_start = -1
            continue

        if tok.startswith("##"):
            current_word += tok[2:]
        else:
            if current_word:
                form_map[current_word].append(current_start)
            current_word = tok
            current_start = i

    if current_word:
        form_map[current_word].append(current_start)

    return dict(form_map)

def load_model(model_name: str = MODEL_NAME):
    import torch
    from transformers import BertTokenizerFast, BertModel
    tokenizer = BertTokenizerFast.from_pretrained(model_name)
    # attn_implementation="eager" is REQUIRED when output_attentions=True.
    # The default SDPA implementation does not support output_attentions
    # and its fallback can return tensors with unexpected shapes, causing
    # "a Tensor with N elements cannot be converted to Scalar" errors.
    model = BertModel.from_pretrained(
        model_name,
        output_attentions=True,
        attn_implementation="eager",
    )
    model.eval()
    return tokenizer, model

def reconstruct_tokens(token_list: list) -> list:
    merged = []
    for token in token_list:
        if token.startswith("##") and merged:
            merged[-1] += token[2:]
        else:
            merged.append(token)
    return merged

# ─── Consistent corpus colours ───────────────────────────────────────────────

CORPUS_PALETTE = [
    "#2196F3", "#FF9800", "#4CAF50", "#E91E63",
    "#9C27B0", "#00BCD4", "#795548", "#607D8B",
]

def corpus_color_map(corpora: list[dict]) -> dict:
    return {c["name"]: CORPUS_PALETTE[i % len(CORPUS_PALETTE)]
            for i, c in enumerate(corpora)}
