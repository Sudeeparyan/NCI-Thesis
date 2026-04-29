# Medical NER Assignment: Rule-Based vs CRF vs BiLSTM-CRF

This project implements a complete medical NER workflow for the assignment topic:

- Rule-based matching baseline
- Traditional CRF baseline
- Deep learning BiLSTM-CRF model
- BC5CDR + NCBI Disease datasets
- Automatic metrics and figure generation
- IEEE report in Overleaf-compatible LaTeX

## Project Structure

- `run_experiments.py`: End-to-end training/evaluation script
- `src/`: Core implementation modules
- `scripts/generate_figures.py`: Generates local report figures from experiment outputs
- `scripts/download_reference_images.py`: Downloads internet images locally and converts to PNG
- `report/main.tex`: IEEE report source
- `report/references.bib`: BibTeX references
- `report/figures/`: Images used by report

## Environment

Use Python 3.11+ (recommended for broad package compatibility).

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Full Code

1. Run simple experiments (fast, recommended for assignment submission):

```bash
python run_experiments.py
```

This runs:

- Rule-based baseline
- CRF baseline

2. (Optional) Run BiLSTM-CRF too (slower):

```bash
python run_experiments.py --run-bilstm --bilstm-epochs 3
```

3. (Optional) Download internet reference images locally:

```bash
python scripts/download_reference_images.py
```

4. Generate local figures and copy into `report/figures`:

```bash
python scripts/generate_figures.py
```

## Output Files

- `outputs/metrics/experiment_results.json`
- `outputs/figures/*.png`
- `report/figures/*.png`

## Build IEEE Report Locally

Compile `report/main.tex` with:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Or upload the `report/` folder directly to Overleaf.
