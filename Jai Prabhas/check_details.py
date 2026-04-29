import json
import nbformat

# Load the executed notebook
notebook_path = 'jarvis_personal_ai_assistant.ipynb'
with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

print("=" * 80)
print("DETAILED NOTEBOOK EXECUTION SUMMARY")
print("=" * 80)

total_cells = len(nb.cells)
code_cells = len([c for c in nb.cells if c.cell_type == 'code'])
executed_cells = 0
error_cells = 0
cells_with_output = 0

for i, cell in enumerate(nb.cells):
    if cell.cell_type == 'code':
        executed_cells += 1
        has_output = False
        has_error = False
        
        if 'outputs' in cell and cell.outputs:
            cells_with_output += 1
            for output in cell.outputs:
                if output.output_type == 'error':
                    error_cells += 1
                    has_error = True

print(f"\nTotal cells: {total_cells}")
print(f"Code cells: {code_cells}")
print(f"Executed cells: {executed_cells}")
print(f"Cells with output: {cells_with_output}")
print(f"Cells with errors: {error_cells}")

if error_cells > 0:
    print("\nERROR CELLS DETAILS:")
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == 'code':
            if 'outputs' in cell:
                for output in cell.outputs:
                    if output.output_type == 'error':
                        print(f"\n  Cell {i}:")
                        print(f"  Error: {output.get('ename', 'Unknown')}: {output.get('evalue', 'Unknown')}")
else:
    print("\n✓ SUCCESS: All cells executed without errors!")

print("\nVisualization Files Created:")
import os
figures_dir = 'results/figures'
if os.path.exists(figures_dir):
    files = os.listdir(figures_dir)
    png_files = [f for f in files if f.endswith('.png')]
    for f in sorted(png_files):
        file_path = os.path.join(figures_dir, f)
        size_kb = os.path.getsize(file_path) / 1024
        print(f"  ✓ {f} ({size_kb:.1f} KB)")
