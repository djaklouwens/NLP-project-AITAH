# NLP-project-AITAH

This project explores whether Reddit's "Am I the Asshole?" verdicts can be predicted from:

- **RQ1:** The top three comments on a submission.
- **RQ2:** The submission's post body.
- **RQ3:** Whether the two model predictions agree and when they disagree.

The pipeline uses `YTA` ("You're the Asshole") and `NTA` ("Not the Asshole") as the two target verdicts.

## Requirements

- Windows, macOS, or Linux
- Python 3.11 or 3.12 (a virtual environment is recommended)
- The packages in `requirements.txt`

On Windows and Linux, `requirements.txt` installs a CUDA 13.2 PyTorch build so
the training stages can use an available NVIDIA GPU. Use a compatible NVIDIA
driver; the PyTorch wheel includes the CUDA runtime, so a separate CUDA Toolkit
installation is not required. On macOS, the requirements install the platform's
standard PyTorch build, which can use MPS when available.

Create and activate a virtual environment from the repository root:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check whether PyTorch can use your NVIDIA GPU:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected')"
```

The training scripts log their selected device. If CUDA is unavailable, confirm
that you installed the requirements into the same environment used to run the
pipeline and that the NVIDIA driver supports the installed CUDA runtime.

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Data

Place the Pushshift NDJSON files in `data/raw/` using these exact names:

- `data/raw/amitheasshole_submissions.ndjson`
- `data/raw/amitheasshole_comments.ndjson`

Both files must contain one JSON object per line.

## Running the Main Script

Run all stages from the repository root:

```powershell
python -m src.main
```

Show the available command-line options:

```powershell
python -m src.main --help
```

The pipeline stages run in this order:

| Stage | Module | Output |
|---|---|---|
| `load_and_link` | `src.data.load_and_link` | Linked submissions/comments and filtering statistics |
| `extract_labels` | `src.data.extract_labels` | Labeled threads and verdict distribution |
| `preprocess` | `src.data.preprocess` | Cleaned post/comment text and preprocessing audit |
| `split_and_balance` | `src.data.split_and_balance` | Balanced training split and natural test split |
| `train_rq1_comments` | `src.models.train_rq1_comments` | RQ1 model and comment predictions |
| `train_rq2_posts` | `src.models.train_rq2_posts` | RQ2 model and post predictions |
| `evaluate_models` | `src.evaluation.evaluate_models` | RQ1/RQ2 metrics and plots |
| `analyze_rq3_alignment` | `src.evaluation.analyze_rq3_alignment` | RQ3 alignment metrics and disagreement analysis |

Run every stage:

```powershell
python -m src.main --stages all
```

Run selected stages:

```powershell
python -m src.main --stages load_and_link extract_labels preprocess
python -m src.main --stages split_and_balance
```

Stage names must be valid and can be supplied in any order on the command line, but the pipeline always executes selected stages in the order listed in `src/main.py`. Do not combine `all` with individual stage names.

### Progress Reporting

The terminal reports each stage's position in the full pipeline and each
stage-local step, for example:

```text
[Stage 5/8: train_rq1_comments | Step 6/7] Fine-tune DistilBERT ...
```

Step descriptions identify the work being done, and completion messages include
elapsed time. Data-loading steps periodically report scan counts. Tokenization
and model-training steps may take longer depending on dataset size and hardware;
Hugging Face also displays its batch/epoch progress during training.

### Run from a Stage Forward

Use `--from-stage` to start at a stage and run it together with every later stage in pipeline order. Earlier stages are skipped:

```powershell
python -m src.main --from-stage preprocess
python -m src.main --from-stage train_rq1_comments --force
```

The stage must be one of the names in the pipeline table above. `--from-stage` cannot be combined with `--stages`. Add `--force` to rebuild outputs instead of letting stages skip existing files.

### Rebuilding Existing Outputs

By default, stages that produce existing files skip regeneration. Use `--force` to rebuild selected or all stages:

```powershell
python -m src.main --force
python -m src.main --stages preprocess split_and_balance --force
```

## Running Data Stages Directly

The implemented data stages can also be run individually:

```powershell
python -m src.data.load_and_link
python -m src.data.extract_labels
python -m src.data.preprocess
python -m src.data.preprocess --force
python -m src.data.split_and_balance
python -m src.data.split_and_balance --force
```

## Configuration

All shared paths and experiment settings live in `src/config.py`. Restart or rerun the pipeline after editing this file.

Important settings include:

| Setting | Purpose |
|---|---|
| `RAW_SUBMISSIONS_FILE`, `RAW_COMMENTS_FILE` | Raw input NDJSON paths |
| `SUBMISSIONS_CLEAN_FILE`, `COMMENTS_LINKED_FILE`, `LABELED_THREADS_FILE` | Interim parquet outputs |
| `PREPROCESSED_THREADS_FILE`, `TRAIN_BALANCED_FILE`, `TEST_FILE` | Processed training and test sets |
| `RQ1_MODEL_FILE`, `RQ2_MODEL_FILE` | DistilBERT model and tokenizer directories |
| `TARGET_VERDICTS` | The target labels, normally `YTA` and `NTA` |
| `TOP_K_COMMENTS` | Number of top comments aggregated per submission |
| `RANDOM_SEED` | Reproducibility seed for splitting and sampling |
| `TEST_SIZE` | Fraction of submissions reserved for testing |
| `MAKE_BALANCED_TEST_VIEW` | Whether to additionally write a balanced test view |
| `DISTILBERT_PARAMS` | Model name, max token length, epochs, batch sizes, learning rate, weight decay, and seed |
| `STRIP_VERDICTS_FROM_POSTS` | Whether verdict text is stripped from post bodies |

Changing paths or filenames in `src/config.py` updates the constants used by the pipeline. Keep related input/output paths consistent, and run affected stages with `--force` after changing data-related settings.

### Running Model and Analysis Stages Individually

The first training run downloads `distilbert-base-uncased` from Hugging Face and fine-tunes it. Reuse the same held-out split for both models and refresh downstream reports after training:

```powershell
py -3.11 -m src.main --stages train_rq1_comments --force
py -3.11 -m src.main --stages train_rq2_posts --force
py -3.11 -m src.main --stages evaluate_models --force
py -3.11 -m src.main --stages analyze_rq3_alignment --force
```

The model stages save model weights and tokenizers under the configured model directories. Predictions retain the existing parquet schemas used by evaluation and RQ3.

## Generated Files

Typical generated locations are:

```text
data/interim/       Linked, cleaned, and labeled parquet files
data/processed/     Preprocessed, train, and test datasets
models/             Trained RQ1/RQ2 model files
results/tables/     Dataset statistics, splits, predictions, and metrics
results/figures/    Verdict and model-visualization plots
results/error_analysis/  RQ3 disagreement analysis
```

## Implementation Status

Implemented:

- `load_and_link`
- `extract_labels`
- `preprocess`
- `split_and_balance`
- `train_rq1_comments`
- `train_rq2_posts`
- `evaluate_models`
- `analyze_rq3_alignment`
