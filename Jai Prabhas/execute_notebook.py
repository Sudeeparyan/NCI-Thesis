import json
import sys
from pathlib import Path
from nbconvert.exporters import NotebookExporter
from nbconvert.preprocessors import ExecutePreprocessor
import nbformat

# Load the notebook
notebook_path = Path('jarvis_personal_ai_assistant.ipynb')
with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

# Execute the notebook
ep = ExecutePreprocessor(timeout=300, kernel_name='python')
try:
    nb, res = ep.preprocess(nb, {'metadata': {'path': '.'}})
    print("✓ Notebook executed successfully")
except Exception as e:
    print(f"✗ Error during execution: {e}", file=sys.stderr)
    sys.exit(1)

# Save the executed notebook
with open(notebook_path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print("✓ Notebook saved with execution results")
