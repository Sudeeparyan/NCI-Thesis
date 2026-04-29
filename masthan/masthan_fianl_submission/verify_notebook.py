import json

nb = json.load(open('diabetes_prediction.ipynb', encoding='utf-8'))
code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
md_cells = [c for c in nb['cells'] if c['cell_type'] == 'markdown']
executed = sum(1 for c in code_cells if c.get('execution_count') is not None)
errors = [c for c in code_cells if any(o.get('output_type') == 'error' for o in c.get('outputs', []))]

print(f"Total cells: {len(nb['cells'])}")
print(f"Code cells: {len(code_cells)}")
print(f"Markdown cells: {len(md_cells)}")
print(f"Executed code cells: {executed}")
print(f"Error cells: {len(errors)}")

# Check last code cell output for accuracy
last_code = code_cells[-1]
for o in last_code.get('outputs', []):
    if o.get('output_type') == 'stream':
        text = ''.join(o.get('text', []))
        if 'ACCURACY VERIFICATION' in text or 'Final Summary' in text:
            print("\n--- Last Cell Output ---")
            print(text[-1000:])
