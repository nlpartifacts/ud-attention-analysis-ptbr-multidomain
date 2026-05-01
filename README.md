# UD Attention Analysis PT-BR Multidomain

This repository contains a multidomain experimental pipeline for analyzing syntactic attention patterns in BERTimbau over Brazilian Portuguese Universal Dependencies (UD) treebanks.

The project investigates how attention weights in a Transformer model behave when anchored to explicit governor-dependent relations extracted from UD-annotated corpora. The notebooks compare tokenization strategies, classify grammatical constructions, extract attention matrices, analyze layer-head distributions, evaluate recurrent head specialization, and test whether attention effects are syntactic or merely positional.

## Research Context

The pipeline is designed for attention-based syntactic analysis of Brazilian Portuguese using:

- **Model:** `neuralmind/bert-base-portuguese-cased` (BERTimbau)
- **Framework:** Universal Dependencies (UD)
- **Unit of analysis:** governor-dependent pairs
- **Main object of analysis:** attention values across 12 layers and 12 heads
- **Design:** multidomain comparison across all `.conllu` files discovered in the project directory

The central methodological principle is that attention is interpreted only after fixing the linguistic unit of analysis through UD dependency annotation.

## Repository Contents

```text
README.md
shared_config.py

01_tokenizer_comparison.ipynb
02_grammatical_pattern_classification.ipynb
03_attention_extraction_pipeline.ipynb
04_RQ2_attention_distribution.ipynb
05_RQ3_head_specialization.ipynb
06_control_comparison.ipynb
07_tokenizer_alignment_verification.ipynb
verificar_connlu_ud_treebank.ipynb

DANTEStocks-train.conllu
PPRINCE-train.conllu
PortJur-train.conllu
Porttinari-base.v3-train.conllu
pt_gsd-ud-train.conllu
pt_petrogold-ud-train.conllu
```

Only source notebooks, Python configuration code, and UD treebanks are intended to be versioned in this repository. Generated outputs, figures, PDFs, images, caches, compressed files, and temporary experiment artifacts should not be committed.

## Shared Configuration

The file `shared_config.py` centralizes the configuration used across the notebooks.

It defines:

- `MODEL_NAME`: BERTimbau model identifier.
- `MBERT_MODEL_NAME`: optional multilingual BERT identifier.
- `CONLLU_DIR`: directory scanned for `.conllu` files.
- `SENTENCE_LIMIT`: maximum number of sentences loaded per corpus.
- `OUTPUT_DIR`, `HEATMAP_DIR`, and `FIGURES_DIR`: output folders.
- `GRAMMATICAL_PATTERNS`: heuristic UD-based rules for extracting grammatical constructions.
- `discover_corpora()`: automatic discovery of all `.conllu` files.
- `load_conllu_sentences()` and `load_conllu_tokens()`: CoNLL-U loading utilities.
- `merge_subtokens()`, `build_form_to_raw_index()`, and `build_all_form_positions()`: token-to-subtoken alignment helpers.
- `load_model()`: BERTimbau loading with `output_attentions=True` and eager attention implementation.
- `corpus_color_map()`: consistent color mapping for cross-corpus plots.

## Corpora

The pipeline automatically discovers every `.conllu` file in `CONLLU_DIR`.

The expected multidomain setup includes corpora such as:

| File | Domain / Description |
|---|---|
| `DANTEStocks-train.conllu` | Financial text |
| `PPRINCE-train.conllu` | Literary text |
| `PortJur-train.conllu` | Legal / juridical text |
| `Porttinari-base.v3-train.conllu` | Portuguese UD treebank |
| `pt_gsd-ud-train.conllu` | General-domain UD Portuguese |
| `pt_petrogold-ud-train.conllu` | Petroleum / technical domain |

To add a new corpus, place another `.conllu` file in the configured directory and rerun the notebooks. No notebook-level code change should be necessary.

## Grammatical Patterns

The analysis is based on eight grammatical constructions operationalized through UD dependency relations:

| # | Pattern | UD-based condition |
|---|---|---|
| 1 | Ditransitive verb | VERB with both `obj` and `iobj` dependents |
| 2 | Direct transitive verb | `obj` dependent governed by a VERB |
| 3 | Indirect or oblique verbal complement | `iobj` dependent governed by a VERB |
| 4 | Subordinate clause | `csubj`, `ccomp`, `advcl`, `xcomp`, `acl:relcl`, `mark` |
| 5 | Passive voice | `aux:pass`, `nsubj:pass` |
| 6 | Copular predication | `cop` |
| 7 | Reflexive pronoun | dependency relation beginning with `expl` |
| 8 | Adverbial adjunct | `advmod` with UPOS `ADV` |

These patterns define the linguistic anchors used to query BERTimbau attention weights.

## Notebook Pipeline

The notebooks should be executed in numerical order.

### 01 — Tokenizer Comparison

File: `01_tokenizer_comparison.ipynb`

Compares `BertTokenizer` and `BertTokenizerFast` for BERTimbau tokenization and lexical reconstruction.

Main goal:

- Evaluate which tokenizer is more appropriate for auditable alignment between BERTimbau subtokens and UD tokens.

Typical outputs:

- `outputs/tokenizer_comparison_all.csv`
- `outputs/figures/01_tokenizer_cross_corpus.png`

### 02 — Grammatical Pattern Classification

File: `02_grammatical_pattern_classification.ipynb`

Extracts governor-dependent pairs from all discovered UD corpora according to the grammatical patterns defined in `shared_config.py`.

Main goals:

- Identify grammatical constructions in each corpus.
- Produce per-corpus and cross-corpus pattern distributions.

Typical outputs:

- `outputs/pairs_all.csv`
- `outputs/classified_all.csv`
- `outputs/figures/02_pattern_distribution_cross_corpus.png`
- `outputs/figures/02_pattern_proportions_cross_corpus.png`

### 03 — Attention Extraction Pipeline

File: `03_attention_extraction_pipeline.ipynb`

Extracts BERTimbau attention values for grammatical governor-dependent pairs.

Main goals:

- Load BERTimbau with attention outputs enabled.
- Map lexical forms to raw subtoken positions.
- Extract attention values across all 12 layers and 12 heads.
- Generate per-corpus and combined attention tables.

Typical outputs:

- `outputs/attention_pairs_{corpus}.csv`
- `outputs/attention_stats_{corpus}.csv`
- `outputs/attention_pairs_all.csv`
- `outputs/attention_stats_all.csv`
- heatmaps for inspection in `outputs/heatmaps/`

### 04 — RQ2: Attention Distribution

File: `04_RQ2_attention_distribution.ipynb`

Analyzes how attention weights are distributed across layers and heads for each grammatical construction and corpus.

Research question:

> How are attention weights distributed across layers and heads in response to different grammatical constructions, and does this vary across corpora?

Main analyses:

- Top layer-head per pattern.
- Per-corpus heatmaps.
- Cross-corpus comparison of mean attention.
- Top-5 layer-head overlap.
- 3D layer-head-pattern visualization.

Typical outputs:

- `outputs/RQ2_top5_overlap.csv`
- `outputs/figures/04_RQ2_cross_corpus_bar.png`
- `outputs/figures/04_RQ2_3d_all_corpora.png`

### 05 — RQ3: Head Specialization

File: `05_RQ3_head_specialization.ipynb`

Investigates whether specific attention heads are recurrently prominent across grammatical patterns and corpora.

Research question:

> What do the observed attention patterns suggest about head specialization, and are these consistent across different corpora?

Main analyses:

- Top heads per pattern and corpus.
- Cross-corpus peak-head agreement.
- Bubble charts for top-k heads.
- ANOVA by corpus.
- Cross-corpus correlation of mean attention.

Typical outputs:

- `outputs/top_heads_per_pattern_all.csv`
- `outputs/RQ3_peak_agreement.csv`
- `outputs/anova_summary_all.csv`
- `outputs/figures/05_RQ3_top3_freq_all_corpora.png`
- `outputs/figures/05_RQ3_bar_by_corpus.png`
- `outputs/figures/05_RQ3_corpus_correlation.png`

### 06 — Control Comparison

File: `06_control_comparison.ipynb`

Tests whether the attention signal observed on UD governor-dependent pairs is specifically syntactic or primarily positional.

Main design:

- Compare syntactic pairs against distance-matched control pairs.
- Match control pairs by linear distance while avoiding direct UD edges.
- Estimate effect sizes and statistical significance.

Main analyses:

- Syntactic vs. control attention comparison.
- Prominent-head statistical tests.
- Full 144 layer-head comparison.
- Cohen's d heatmaps.
- Significance heatmaps.
- Distance distribution verification.

Typical outputs:

- `outputs/syntactic_all.csv`
- `outputs/control_all.csv`
- `outputs/control_full_144_all.csv`
- `outputs/control_stats_prominent_all.csv`
- `outputs/figures/06_cross_corpus_effect_size.png`

### 07 — Tokenizer Alignment Verification

File: `07_tokenizer_alignment_verification.ipynb`

Verifies whether `BertTokenizerFast` and `BertTokenizer` produce equivalent governor-dependent token alignments.

Main goals:

- Compare alignment agreement across corpora.
- Verify `input_ids` equivalence.
- Provide evidence for the tokenizer choice used in the main experiments.

Typical output:

- `outputs/figures/07_alignment_cross_corpus.png`

### Auxiliary Notebook

File: `verificar_connlu_ud_treebank.ipynb`

Auxiliary notebook for inspecting and validating `.conllu` files in Universal Dependencies format.

## Execution Order

Run the notebooks in this order:

```text
01_tokenizer_comparison.ipynb
02_grammatical_pattern_classification.ipynb
03_attention_extraction_pipeline.ipynb
04_RQ2_attention_distribution.ipynb
05_RQ3_head_specialization.ipynb
06_control_comparison.ipynb
07_tokenizer_alignment_verification.ipynb
```

Important dependencies among notebooks:

- Notebook 03 depends on the grammatical pattern logic defined in `shared_config.py`.
- Notebooks 04 and 05 depend on `outputs/attention_pairs_all.csv` and `outputs/attention_stats_all.csv`, generated by Notebook 03.
- Notebook 06 performs its own extraction for syntactic and distance-matched control pairs.
- Notebook 07 is primarily a validation notebook and can be run independently after the corpora and configuration are in place.

## Installation

A minimal environment can be created with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch transformers conllu pandas numpy matplotlib seaborn plotly scipy tqdm kaleido jupyter
```

For GPU execution, install the PyTorch build compatible with the local CUDA version.

## Running the Experiments

Start Jupyter from the repository root:

```bash
jupyter lab
```

Then execute the notebooks in sequence.

The default configuration assumes that `.conllu` files are located in the repository root. If they are stored elsewhere, edit:

```python
CONLLU_DIR = "."
```

in `shared_config.py`.

## Output Policy

Generated outputs should not be committed.

Do not version:

```text
outputs/
__pycache__/
*.png
*.pdf
*.html
*.csv
*.json
*.rar
*.zip
```

The repository should keep only:

```text
*.ipynb
*.py
*.conllu
README.md
```

## Methodological Summary

The methodology follows a traditional corpus-based experimental design:

1. Start from manually annotated UD treebanks.
2. Extract explicit governor-dependent grammatical relations.
3. Align lexical tokens to BERTimbau subtokens.
4. Extract attention values from all layer-head combinations.
5. Aggregate attention by grammatical pattern and corpus.
6. Compare recurrent head behavior across domains.
7. Validate whether observed attention effects survive distance-matched controls.

This design avoids interpreting attention in isolation. Instead, attention is analyzed only after being anchored to a predefined syntactic relation.

## Citation / Reference Context

This repository supports experiments on Transformer attention, syntactic dependency structure, and Brazilian Portuguese NLP. It is intended for reproducible research involving BERTimbau, Universal Dependencies, and grammatical construction-based attention analysis.
