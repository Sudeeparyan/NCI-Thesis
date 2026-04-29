# Laya Healthcare AI Claims Adjudication — MSc Capstone Project

**Author:** Sudeep Aryan Gaddameedi  
**Institution:** National College of Ireland, Dublin  
**Submitted:** April 2026  
**Thesis Title:** Intelligent Multi-Agent AI System for Medical Claims Adjudication: A Graph-RAG and Cache-Augmented Architecture for Enterprise Healthcare

---

## Project Overview

This Overleaf project contains the complete MSc AI Capstone thesis for the Laya Healthcare AI Claims Adjudication System (LACAS). The thesis demonstrates a production-grade multi-agent AI architecture that reduces medical claims processing from 22 days to 2.3 seconds while maintaining full explainability and human oversight.

## Key Contributions

1. **Multi-Agent Architecture:** 1-5-15 hierarchical agent model using Google ADK
2. **Graph RAG:** Knowledge graph with 250+ entities enabling deterministic policy reasoning
3. **Cache-Augmented Generation:** 60% latency reduction via KV cache reuse
4. **DSPy Optimization:** 50% cost reduction through typed program signatures
5. **MCP Integration:** Standardized tool access for Excel/SQL/SharePoint data

## File Structure

```
Overleaf_Laya_Capstone/
├── main.tex                 # Main thesis document
├── references.bib           # Bibliography (BibTeX format)
├── README.md               # This file
├── COMPILATION_NOTES.md    # Compilation instructions
└── figures/                # Placeholder for figures (optional)
    ├── architecture-overview.png
    └── workflow-diagram.png
```

## Compilation Instructions

### On Overleaf (Recommended)
1. Upload all files to a new Overleaf project
2. Set main.tex as the main document
3. Click "Recompile" to generate PDF

### Local Compilation (LaTeX)
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Document Structure

- **Title & Abstract:** Project overview and key metrics
- **Section 1: Introduction**
  - Problem statement (22-day processing latency)
  - Technical motivation (LLM limitations)
  - Research questions and hypotheses
  
- **Section 2: Literature Review**
  - Multi-agent systems
  - RAG and knowledge graphs
  - DSPy and typed programs
  - Healthcare automation
  - Regulated AI and explainability

- **Section 3: Business Domain**
  - Laya Healthcare overview
  - 8 core claim decision criteria
  - Regulatory constraints (HIA, HCCP)
  
- **Section 4: Architecture & Methods**
  - 1-5-15 agent hierarchy
  - LangGraph state machine orchestration
  - Four technology pillars (GraphRAG, CAG, DSPy, MCP)
  - Data flow and persistence
  
- **Section 5: Implementation**
  - Technology stack (FastAPI, LangGraph, OpenAI)
  - Directory structure
  - Key implementation details
  
- **Section 6: Evaluation & Results**
  - Benchmark methodology
  - Comparative results (+37.51% recall improvement)
  - Cost analysis (\$18,980 annual savings)
  - Performance metrics (2.3s mean latency, 95.2% fraud detection)
  
- **Section 7: Conclusion**
  - Summary of contributions
  - Limitations
  - Future work directions

## Key Metrics & Results

| Metric | Value |
|--------|-------|
| Processing Time Reduction | 22 days → 2.3 seconds |
| Keyword Recall Improvement | +37.51 percentage points |
| Mean Latency | 1.54 seconds |
| P95 Latency | 1.85 seconds |
| Fraud Detection Accuracy | 95.2% |
| Annual Cost Savings | \$18,980 |
| Throughput | 1,560 claims/hour |

## References

The thesis includes 24 academic references covering:
- Multi-agent systems (Wooldridge, Liu)
- RAG and knowledge graphs (Lewis, Bang, Chen)
- Cache optimization (Anil, Gera)
- DSPy (Khattab, Sciavolino)
- Healthcare automation (Hripcsak, Goldstein)
- Regulated AI (Selbst, Weller)

## How to Modify This Thesis

### Adding Figures
1. Create a figures/ directory in Overleaf
2. Upload PNG/PDF images
3. Reference in LaTeX:
```latex
\begin{figure}[H]
\centering
\includegraphics[width=0.9\textwidth]{figures/your-figure.png}
\caption{Your caption here}
\label{fig:your_label}
\end{figure}
```

### Updating Results
- Edit Section 6 (Evaluation & Results)
- Update tables with your latest metrics
- Modify benchmark strategy comparisons as needed

### Extending Business Rules
- Update Table 1 (Decision Criteria) with additional rules
- Modify Section 3 (Business Domain) with new policy details

### Adding Appendices
```latex
\appendix
\section{Algorithm Pseudocode}
% Add content here
\section{Complete API Reference}
% Add content here
```

## References to Source Code

The full implementation is available in the accompanying Laya project:
- **Backend:** `backend/` (Python FastAPI)
- **Frontend:** `frontend/` (React/Vite)
- **Benchmarks:** `backend/benchmark_four_pillars.py`
- **Architecture Docs:** `docs/`

## Academic Integrity

This thesis documents original research work conducted as part of the MSc AI program at National College of Ireland. The architecture, implementation, and evaluation are the result of independent research and design.

## Contact & Questions

For questions about the thesis, refer to:
- **Project Documentation:** See `docs/` folder in main Laya project
- **Implementation Details:** See `backend/` folder
- **Demo & Presentation:** See `FINAL_PRESENTATION_SCRIPT.md`

---

**Last Updated:** April 2026  
**Status:** Ready for submission to NCI
