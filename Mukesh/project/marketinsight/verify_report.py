import re

with open('overleaf_report/main.tex', 'r') as f:
    tex = f.read()
with open('overleaf_report/references.bib', 'r') as f:
    bib = f.read()

cites = set(re.findall(r'\\cite\{([^}]+)\}', tex))
keys_used = set()
for c in cites:
    for k in c.split(','):
        keys_used.add(k.strip())

bib_keys = set(re.findall(r'@\w+\{(\w+),', bib))
missing = keys_used - bib_keys
unused = bib_keys - keys_used

print(f"Citations used in tex: {len(keys_used)}")
print(f"Bib entries: {len(bib_keys)}")
print(f"Missing from bib: {missing if missing else 'NONE'}")
print(f"Unused in bib: {unused if unused else 'NONE'}")

# Word count
text_only = re.sub(r'\\[a-zA-Z]+(\{[^}]*\})?', '', tex)
text_only = re.sub(r'[{}\\$%&]', '', text_only)
words = len(text_only.split())
print(f"Approx word count: {words}")
