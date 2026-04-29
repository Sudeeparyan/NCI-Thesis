# Compilation Instructions for Laya Healthcare Thesis

## Quick Start (Overleaf)

1. **Create New Project**: Go to [Overleaf.com](https://overleaf.com) and create a new blank project
2. **Upload Files**: Upload these files to your Overleaf project:
   - `main.tex`
   - `references.bib`
3. **Set Main Document**: Click "Menu" → "Settings" → Set "main.tex" as the main document
4. **Compile**: Click the "Recompile" button
5. **Download PDF**: Click "Download PDF" to get your final thesis

## Local Compilation (Windows/Mac/Linux)

### Requirements
- **TeX Distribution**: 
  - Windows: MiKTeX or TeX Live
  - Mac: MacTeX
  - Linux: TeX Live (usually via apt/yum)
- **Text Editor**: VS Code (with LaTeX Workshop extension), TeXShop, or similar

### Step-by-Step Compilation

```bash
# Navigate to the thesis directory
cd Overleaf_Laya_Capstone

# Run LaTeX (generates .aux and .out files)
pdflatex main.tex

# Run BibTeX (processes citations from references.bib)
bibtex main

# Run LaTeX again (resolves citation references)
pdflatex main.tex

# Run LaTeX once more (ensures all references are correct)
pdflatex main.tex

# Output: main.pdf is generated
```

### Automated Script (Bash/Zsh)

```bash
#!/bin/bash
pdflatex -interaction=nonstopmode main.tex && \
bibtex main && \
pdflatex -interaction=nonstopmode main.tex && \
pdflatex -interaction=nonstopmode main.tex && \
echo "Compilation complete: main.pdf generated"
```

### Using Make (if you have make installed)

```bash
# Create a Makefile in the thesis directory
make pdf
```

**Makefile content:**
```makefile
.PHONY: pdf clean

pdf:
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc main.pdf
```

## Common Issues & Solutions

### Issue: "main.bib not found" or bibliography doesn't appear

**Solution**: 
- Ensure `references.bib` is in the same directory as `main.tex`
- In `main.tex`, the bibliography command is: `\bibliography{references}`
- Make sure you ran `bibtex main` (not `bibtex main.bib`)

### Issue: Undefined references or question marks in citations

**Solution**:
- Run the three-command sequence again:
  ```bash
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  ```
- LaTeX needs multiple passes to resolve all cross-references

### Issue: "Package hyperref Warning: Token not allowed"

**Solution**: This is usually a non-fatal warning. The PDF will still compile correctly. If you want to suppress it, you can ignore it or update hyperref options in the preamble.

### Issue: Figures don't display or "File not found"

**Solution**:
- If you added figures, ensure they're in a `figures/` subdirectory
- Update the `\includegraphics{}` paths to match:
  - Example: `\includegraphics[width=0.9\textwidth]{figures/architecture-overview.png}`
- Supported formats: PNG, PDF, JPG, EPS

## Page Count & Formatting

- **Target Page Count**: 15-20 pages (typical MSc thesis)
- **Current Document**: ~18 pages (main.tex with all sections)
- **Margins**: 1 inch (set in `\usepackage[a4paper, margin=1in]{geometry}`)
- **Font**: 10pt Computer Modern (default LaTeX font)
- **Spacing**: Single-spaced (default)

If you need to adjust page count:
- **Reduce**: Remove subsections, condense literature review
- **Expand**: Add appendices, algorithm pseudocode, extended examples

## Customization Guide

### Changing Title/Author

Edit lines 30-35 in `main.tex`:
```latex
\title{\textbf{Your New Title}}
\author{Your Name \\
Your Institution \\
Your Program}
\date{Your Date}
```

### Changing Institutional Affiliation

Update line 32:
```latex
\author{Sudeep Aryan Gaddameedi \\
Research Intern, AI Capstone Project \\
Your University Name Here}
```

### Adjusting Colors

The document uses teal and blue colors. To change:
```latex
\usepackage[..., linkcolor=yourcolor, urlcolor=yourcolor]{hyperref}
```

Options: `red`, `blue`, `green`, `teal`, `navy`, `gray`, `black`

### Adding Appendices

Add before `\end{document}`:
```latex
\appendix
\section{Algorithm Pseudocode}
% Your algorithm here

\section{Complete API Reference}
% Your API docs here

\section{Test Case Results}
% Your test results here
```

### Adding More Sections

Anywhere in the body:
```latex
\section{Your New Section}
Your content here.

\subsection{Subsection}
More content.
```

## Submission Checklist

- [ ] Title page with correct author/institution/date
- [ ] Abstract (150 words max)
- [ ] Table of contents (auto-generated, no edits needed)
- [ ] All sections complete
- [ ] Bibliography appears at end
- [ ] Page numbers correct
- [ ] No "??" or undefined references
- [ ] PDF compiles without errors
- [ ] File size < 50MB (for university submission)

## Final Steps

1. **Proofread**: Check for typos, grammatical errors, citation formatting
2. **Cross-Reference Check**: Verify all figure/table numbers match references
3. **Compile Final Version**: Run the three-command sequence one last time
4. **Download PDF**: Save final PDF with filename format: `Gaddameedi_Sudeep_Capstone_2026.pdf`
5. **Submit**: Upload to university system

## Support Resources

- **Overleaf Help**: https://www.overleaf.com/help
- **LaTeX Tutorials**: https://www.learnlatex.org
- **BibTeX Guide**: https://www.ctan.org/pkg/bibtex
- **Formatting Help**: Contact your university's writing center

---

**Last Updated**: April 2026  
**Compatible with**: Overleaf (all versions), TeX Live 2023+, MiKTeX 2023+
