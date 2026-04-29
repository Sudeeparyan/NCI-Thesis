import json
import nbformat

# Load the executed notebook
notebook_path = 'jarvis_personal_ai_assistant.ipynb'
with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

# Check for errors in cells
print("=" * 80)
print("CHECKING FOR ERRORS IN NOTEBOOK CELLS")
print("=" * 80)

error_found = False
for i, cell in enumerate(nb.cells):
    if cell.cell_type == 'code':
        if 'outputs' in cell:
            for output in cell.outputs:
                if output.output_type == 'error':
                    error_found = True
                    print(f"\nERROR in Cell {i}:")
                    print(f"   Ename: {output.get('ename', 'Unknown')}")
                    print(f"   Evalue: {output.get('evalue', 'Unknown')}")
                    if 'traceback' in output:
                        print("   Traceback:")
                        for line in output.traceback:
                            print(f"     {line}")

if not error_found:
    print("\nNo errors found in notebook execution")

# Extract model accuracy and F1-scores
print("\n" + "=" * 80)
print("EXTRACTING MODEL PERFORMANCE METRICS")
print("=" * 80)

for i, cell in enumerate(nb.cells):
    if cell.cell_type == 'code':
        source = cell.source
        if 'accuracy' in source.lower() or 'f1' in source.lower() or 'score' in source.lower():
            if 'outputs' in cell:
                for output in cell.outputs:
                    if output.output_type == 'stream':
                        text = output.get('text', '')
                        if any(keyword in text.lower() for keyword in ['accuracy', 'f1', 'model', 'score']):
                            print(f"\nCell {i} Output:")
                            print(text)
                    elif output.output_type == 'display_data' or output.output_type == 'execute_result':
                        text = output.get('text', '')
                        if text:
                            print(f"\nCell {i} Output:")
                            print(text)
