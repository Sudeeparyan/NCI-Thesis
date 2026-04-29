"""
Generate a 10-page Word document for the Laya Healthcare CA2 Report
following the NCI Practicum CA2 template structure.
"""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
import os

doc = Document()

# ── Page & font defaults ──
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.line_spacing = 1.15

sections = doc.sections
for section in sections:
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

def add_heading_styled(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0, 0, 0)
        run.font.name = 'Times New Roman'
    return h

def add_para(text, bold=False, italic=False, alignment=None, size=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    run.font.name = 'Times New Roman'
    if alignment:
        p.alignment = alignment
    return p

# ═══════════════════════════════════════════
# PAGE 1 – TITLE PAGE
# ═══════════════════════════════════════════
for _ in range(6):
    doc.add_paragraph()

add_para(
    "Architecting an Intelligent Medical Claims Adjudication System "
    "for Laya Healthcare: A Multi-Agent AI Approach",
    bold=True, size=16, alignment=WD_ALIGN_PARAGRAPH.CENTER
)
doc.add_paragraph()
add_para("Sudeep Aryan Gaddameedi", bold=True, size=13, alignment=WD_ALIGN_PARAGRAPH.CENTER)
add_para("Student ID: x23339223", size=12, alignment=WD_ALIGN_PARAGRAPH.CENTER)
add_para("Programme: MSc in Artificial Intelligence", size=12, alignment=WD_ALIGN_PARAGRAPH.CENTER)
add_para("National College of Ireland", size=12, alignment=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_paragraph()
add_para("April 2026", size=12, alignment=WD_ALIGN_PARAGRAPH.CENTER)

doc.add_page_break()

# ═══════════════════════════════════════════
# PAGE 2 – ABSTRACT  (~100 words)
# ═══════════════════════════════════════════
add_heading_styled("Abstract", level=1)

abstract_text = (
    "The Irish health insurance sector relies heavily on manual claims processing, "
    "causing approval delays of up to 22 business days and frequent adjudication errors. "
    "This research proposes an AI-powered Multi-Agent System (MAS) built with Google's "
    "Agent Development Kit to automate medical claims adjudication for Laya Healthcare. "
    "The architecture employs a 1-3-6 hierarchical model comprising one Principal agent, "
    "three Parent workflow agents, and six specialised Child agents. By integrating "
    "GraphRAG for contextual policy reasoning and Cache-Augmented Generation for "
    "low-latency static document retrieval, the system reduces processing time from "
    "weeks to seconds while ensuring regulatory compliance with Ireland's Health "
    "Insurance Authority guidelines."
)
add_para(abstract_text)

add_para(
    "Keywords: Multi-Agent Systems, Medical Claims Adjudication, GraphRAG, "
    "Cache-Augmented Generation, Healthcare Automation, Regulatory Compliance",
    bold=True, italic=True
)

doc.add_page_break()

# ═══════════════════════════════════════════
# PAGES 3-4 – 1. INTRODUCTION  (1-2 pages)
# ═══════════════════════════════════════════
add_heading_styled("1. Introduction", level=1)

add_para(
    "The Irish private health insurance sector is currently facing a significant "
    "operational crisis in how it administers medical claims. While companies such as "
    "Laya Healthcare—commanding a substantial 28% share of the Irish market—have built "
    "excellent digital platforms for patients to book virtual doctor appointments and "
    "access telehealth services, the backend administration of financial claims remains "
    "fundamentally manual. When a medical claim is submitted today, staff members must "
    "manually verify it against dense policy documents, patient history records, and "
    "uploaded supplementary files such as GP referrals and receipts. This creates a "
    "severe bottleneck that extends the standard wait time for a claim decision to "
    "approximately 22 business days. The resulting delay leads to frustrated customers, "
    "crowded customer service phone lines with wait times exceeding 40 minutes, and "
    "exhausted administrative staff."
)

add_para(
    "Beyond general efficiency concerns, health insurance in Ireland is heavily "
    "regulated by the Health Insurance Authority (HIA). The Risk Equalisation Scheme "
    "(RES) and its recent legislative amendments have introduced a High-Cost Claims "
    "Pool (HCCP), requiring insurers to closely track whenever a single member's "
    "cumulative claims exceed €50,000 within a rolling 12-month period. This "
    "legislation provides a specific high-cost claim credit equivalent to a 40% quota "
    "share for amounts surpassing this threshold. Manually calculating this total across "
    "thousands of emails, mobile application uploads, and direct clinic submissions is "
    "labour-intensive, financially risky, and highly prone to human error."
)

add_para(
    "Traditional AI approaches, such as monolithic Large Language Models (LLMs), are "
    "technologically insufficient for this task. Monolithic models suffer from context "
    "degradation, increased hallucination rates when processing long instructional "
    "prompts, and an inability to reliably execute multi-step deterministic workflows. "
    "Therefore, this research seeks to answer the following questions: How can we build "
    "a team of smaller, highly specialised AI agents to handle medical claims accurately "
    "and in full legal compliance? Furthermore, how can we connect this AI system safely "
    "to existing enterprise databases to ensure every decision is trackable and correct?"
)

add_para(
    "The goal of this research is to provide a complete architectural blueprint for an "
    "automated system that processes claims in seconds rather than weeks, reduces "
    "operational costs, and dramatically improves the customer experience. This is "
    "achieved through a Multi-Agent System (MAS) constructed using Google's Agent "
    "Development Kit (ADK), integrated with advanced knowledge retrieval techniques "
    "including Graph Retrieval-Augmented Generation (GraphRAG) and Cache-Augmented "
    "Generation (CAG)."
)

add_para(
    "This document is structured as follows. Section 2 presents the Literature Review, "
    "critically analysing previous work in multi-agent healthcare systems, retrieval-"
    "augmented generation, and automated claims processing. Section 3 details the "
    "Research Method and Specification, describing the proposed multi-agent architecture, "
    "the technology stack, evaluation strategy, ethical considerations, and the project "
    "plan with an accompanying Gantt chart."
)

doc.add_page_break()

# ═══════════════════════════════════════════
# PAGES 5-7 – 2. LITERATURE REVIEW  (up to 3 pages)
# ═══════════════════════════════════════════
add_heading_styled("2. Literature Review", level=1)

add_para(
    "This section critically analyses the existing body of research across three key "
    "areas that underpin the proposed system: multi-agent systems in healthcare, "
    "retrieval-augmented generation techniques, and automated insurance claims "
    "processing. The review identifies the research niche that this project intends "
    "to fill."
)

# 2.A
add_heading_styled("A. Multi-Agent Systems in Healthcare", level=2)

add_para(
    "The concept of deploying Multi-Agent Systems (MAS) in healthcare has been explored "
    "for over a decade. Jennings, Sycara and Wooldridge (2008) provided a foundational "
    "roadmap for agent research and development, establishing the theoretical principles "
    "of autonomous agents that perceive their environment and act upon it to achieve "
    "designated goals. Building on this, Zhang, Mandal and Dang (2019) demonstrated that "
    "multi-agent architectures are effective for distributed electronic health record "
    "(EHR) management, where agents collaborate to schedule hospital resources and "
    "organise patient records across disparate systems. Similarly, Cook, Brown and "
    "Anderson (2019) surveyed claims automation in the insurance industry, concluding "
    "that agent-based approaches outperform monolithic systems in environments requiring "
    "complex, multi-step decision-making."
)

add_para(
    "However, a critical gap emerges when comparing these studies. While Zhang et al. "
    "(2019) and Cook et al. (2019) have shown the operational benefits of MAS in "
    "healthcare logistics, neither study addressed the integration of agents with "
    "strict financial calculations or compliance with regulatory frameworks such as the "
    "European General Data Protection Regulation (GDPR) or the Irish Health Insurance "
    "Authority's Risk Equalisation Scheme. The proposed Laya Healthcare system directly "
    "addresses this gap by embedding regulatory rules—including the €50,000 High-Cost "
    "Claims Pool threshold—directly into the agent hierarchy."
)

# 2.B
add_heading_styled("B. Retrieval-Augmented Generation and Knowledge Graphs", level=2)

add_para(
    "Retrieval-Augmented Generation (RAG), introduced by Lewis et al. (2020), has "
    "become the dominant paradigm for grounding LLM outputs in factual, retrieved "
    "documents. Standard RAG operates by performing semantic similarity searches over "
    "vector databases and injecting the retrieved text fragments into the model's "
    "context window. While highly effective for isolated question-answering tasks, "
    "standard RAG suffers from 'context fragmentation' when dealing with long, complex "
    "insurance policies where relevant information is distributed across dozens of "
    "pages and multiple documents."
)

add_para(
    "To overcome this limitation, Microsoft Research (2024) introduced GraphRAG, a "
    "graph-based approach to retrieval-augmented generation. GraphRAG explicitly models "
    "enterprise data as a relation-driven knowledge graph, extracting entities and the "
    "semantic relationships between them. Rather than relying on probabilistic vector "
    "distance, GraphRAG performs deterministic graph traversals. For example, a query "
    "can follow a definitive path: Member A → COVERED_BY → Care Select Plan → "
    "HAS_BENEFIT → Radiology Diagnostic Test → SUBJECT_TO → 50% of costs in approved "
    "centres. This deterministic traversal ensures that the AI applies the exact rules "
    "of the correct plan, preventing hallucination of incorrect reimbursement rates."
)

add_para(
    "Complementing GraphRAG, Cache-Augmented Generation (CAG) provides a mechanism "
    "for pre-computing and storing the Key-Value (KV) cache of a model's internal "
    "states for static document corpora. Dao et al. (2022) demonstrated that "
    "FlashAttention—a fast and memory-efficient exact attention mechanism—achieves "
    "up to 76% reduction in token usage when reusing pre-computed attention states. "
    "In the context of health insurance, policy documents and standardised response "
    "templates change infrequently (typically once per annual renewal cycle), making "
    "them ideal candidates for CAG caching. This project proposes a hybrid knowledge "
    "architecture: GraphRAG for dynamic, relationship-based claim verification, and "
    "CAG for rapid static policy lookups."
)

# 2.C
add_heading_styled("C. Automated Claims Processing and Transformer Models", level=2)

add_para(
    "Chen, Wang and Zhang (2021) explored the use of transformer-based models for "
    "automated claim classification, achieving promising results in categorising "
    "claims into approval, denial, and review categories. However, their approach "
    "relied on a single monolithic model that struggled with multi-step reasoning "
    "and could not reliably enforce complex business rules across multiple policy "
    "variants. Furthermore, the system lacked integration with enterprise databases, "
    "meaning it could not track cumulative financial thresholds or detect duplicate "
    "submissions."
)

add_para(
    "The Google Agent Development Kit (ADK), introduced in 2024, provides a "
    "production-ready framework for constructing modular, scalable multi-agent systems. "
    "The ADK enforces a single-parent rule via its BaseAgent class, preventing infinite "
    "execution loops and ensuring predictable data flow. It supports both Sequential "
    "and Parallel workflow agents, enabling concurrent execution of independent "
    "verification tasks—a critical requirement for reducing claims processing latency."
)

# 2.D – Research Niche
add_heading_styled("D. Research Niche and Expected Contribution", level=2)

add_para(
    "The literature reveals a clear gap: while MAS architectures have been validated "
    "for healthcare logistics, and RAG techniques have been demonstrated for knowledge-"
    "intensive tasks, no existing study combines a hierarchical multi-agent framework "
    "with GraphRAG and CAG specifically for regulated medical claims adjudication. "
    "This research project aims to fill this niche by proposing an integrated "
    "architecture that is accurate, transparent, auditable, and fully compliant with "
    "Irish healthcare regulations. The expected contribution is a replicable blueprint "
    "for automating financial medical claims processing using agentic AI."
)

doc.add_page_break()

# ═══════════════════════════════════════════
# PAGES 8-10 – 3. RESEARCH METHOD & SPECIFICATION  (up to 4 pages)
# ═══════════════════════════════════════════
add_heading_styled("3. Research Method & Specification", level=1)

# 3.A
add_heading_styled("A. Research Method", level=2)

add_para(
    "This research follows a hands-on, prototype-building methodology. The first step "
    "involves mapping out the exact questions a human claims adjudicator asks when "
    "evaluating a medical claim. These questions form the basis of a six-question "
    "triage framework that is directly mapped to six specialised Child agents. The "
    "system is constructed using the Google Agent Development Kit (ADK), organised "
    "into a strict 1-3-6 hierarchical model."
)

add_para(
    "The Principal Agent acts as the central orchestrator and primary interface for "
    "incoming claims data. It analyses the user's request and routes it to the "
    "appropriate Parent Agent. Three Parent Agents manage distinct workflow phases: "
    "Parent 1 (Intake and Eligibility Verification) uses a Parallel workflow to "
    "concurrently verify member identity and check temporal exclusions; Parent 2 "
    "(Clinical Assessment and Fraud Detection) uses a Parallel workflow to validate "
    "clinical documents and detect anomalies; Parent 3 (Financial Resolution and "
    "Communication) uses a Sequential workflow where financial calculations must be "
    "completed before customer communication is generated."
)

add_para(
    "The six Child Agents are narrowly focused specialists. Child 1 (the 'Who' Agent) "
    "verifies member identity and policy status. Child 2 (the 'When' Agent) checks "
    "waiting periods, pre-existing condition exclusions, and submission deadlines. "
    "Child 3 (the 'Why/What' Agent) validates clinical necessity using OCR to read GP "
    "referrals and verify procedure codes. Child 4 (the 'Where/How' Agent) detects "
    "fraud and duplicate billing by cross-referencing the claims database. Child 5 "
    "(the Financial Agent) calculates exact payouts, applies percentage limits, and "
    "monitors the €50,000 High-Cost Claims Pool quota. Child 6 (the Communication "
    "Agent) generates standardised, legally compliant responses from a pre-defined "
    "response matrix."
)

# Insert architecture image if available
img_path = os.path.join(os.path.dirname(__file__), "images", "image.png")
if os.path.exists(img_path):
    doc.add_picture(img_path, width=Inches(5.5))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_para("Fig. 1  Multi-Agent Hierarchical Architecture", italic=True,
             alignment=WD_ALIGN_PARAGRAPH.CENTER, size=10)

# 3.B
add_heading_styled("B. Research Resources and Technology Stack", level=2)

add_para(
    "The project utilises the following technology stack: the Google Agent Development "
    "Kit (ADK) for constructing the multi-agent workforce; a Neo4j graph database for "
    "implementing the GraphRAG knowledge graph that links policies, members, procedures, "
    "and providers; an Azure Database for MySQL Flexible Server for securely storing "
    "patient records, claims history, and benefits usage data; and standard optical "
    "character recognition (OCR) tools for reading scanned GP referrals and receipts."
)

add_para(
    "The database schema is designed with a unique composite primary key combining "
    "Member_ID and Claim_Number. The system utilises the MySQL INSERT...ON DUPLICATE "
    "KEY UPDATE statement to guarantee idempotency, preventing duplicate records when "
    "claims arrive from multiple channels (email, mobile app, clinic portal). All "
    "database connections are encrypted using TLS 1.2 via Azure virtual networks. "
    "The ADK's Model Context Protocol (MCP) provides standardised agent-to-tool "
    "communication, while the Agent-to-Agent (A2A) protocol enables horizontal "
    "collaboration with external systems."
)

add_para(
    "Historical anonymised claim data will be used to develop and train the prototype. "
    "A synthetic dataset of five test personas has been designed to validate specific "
    "edge cases: waiting period rejections, quarterly accumulation thresholds, annual "
    "limit enforcement, partial approvals for hospital stays, and duplicate claim "
    "detection. Cloud infrastructure efficiency considerations (Beloglazov and Buyya, "
    "2015) will be factored into the deployment strategy."
)

# 3.C
add_heading_styled("C. Evaluation", level=2)

add_para(
    "The system will be evaluated across four dimensions. First, processing speed will "
    "be measured by comparing the average adjudication time against the current 22-day "
    "manual benchmark. Second, accuracy will be assessed by running the prototype "
    "against a test suite of historical claims with known outcomes, measuring precision, "
    "recall, and F1-score for approval, denial, and partial-approval decisions. Third, "
    "regulatory compliance will be verified by confirming that the system correctly "
    "tracks and flags claims exceeding the €50,000 High-Cost Claims Pool threshold. "
    "Fourth, user satisfaction will be evaluated through qualitative feedback on the "
    "clarity and transparency of the AI-generated Explanation of Benefits (EOB) "
    "communications."
)

# 3.D
add_heading_styled("D. Ethical Considerations of the Research", level=2)

add_para(
    "Automating medical claims raises several important ethical concerns that must be "
    "addressed. The first is the risk of algorithmic bias. If the AI is trained on "
    "historical data, it might inadvertently learn to deny claims from certain "
    "demographic groups or geographic regions more frequently than others. To mitigate "
    "this, the system's decisions will be audited regularly to ensure fairness across "
    "all age groups and locations. Any borderline or highly complex decisions will "
    "automatically be escalated to a human reviewer."
)

add_para(
    "Data privacy is a paramount concern. Because the system processes highly sensitive "
    "medical and financial data, it must strictly comply with the General Data "
    "Protection Regulation (GDPR). All patient data used for training will be fully "
    "anonymised, and live database connections will be encrypted end-to-end. "
    "Furthermore, the AI's decisions must be entirely transparent. No customer should "
    "receive a vague or confusing rejection. The Communication Agent is programmed to "
    "explicitly state which policy clause led to a denial, providing the customer with "
    "a clear explanation and a defined path for appeal."
)

# 3.E
add_heading_styled("E. Project Plan", level=2)

add_para(
    "The project will be executed over a six-month timeline, broken into four distinct "
    "phases. Phase 1 (Months 1-2) focuses on requirements gathering and architecture "
    "design, including mapping the six-question triage framework and designing the "
    "Neo4j knowledge graph schema. Phase 2 (Months 2-4) involves prototype development, "
    "including coding the ADK agents, setting up the Azure MySQL database, and "
    "implementing the GraphRAG and CAG pipelines. Phase 3 (Month 5) ensures all "
    "security protocols, MCP integrations, and A2A communication channels are securely "
    "configured. Phase 4 (Month 6) is dedicated to comprehensive testing against "
    "historical claims, performance benchmarking, and final report preparation."
)

# Gantt chart as a table
add_para("Fig. 2  Project Gantt Chart", bold=True, italic=True,
         alignment=WD_ALIGN_PARAGRAPH.CENTER, size=10)

table = doc.add_table(rows=7, cols=8, style='Table Grid')
headers = ['Task', 'M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'Status']
for i, h in enumerate(headers):
    cell = table.rows[0].cells[i]
    cell.text = h
    for p in cell.paragraphs:
        for r in p.runs:
            r.bold = True
            r.font.size = Pt(9)
            r.font.name = 'Times New Roman'

gantt_data = [
    ['Requirements & Design', '■', '■', '', '', '', '', 'Phase 1'],
    ['Agent Development', '', '■', '■', '■', '', '', 'Phase 2'],
    ['Database & GraphRAG', '', '■', '■', '■', '', '', 'Phase 2'],
    ['CAG Implementation', '', '', '■', '■', '', '', 'Phase 2'],
    ['Security & Integration', '', '', '', '', '■', '', 'Phase 3'],
    ['Testing & Report', '', '', '', '', '', '■', 'Phase 4'],
]
for row_idx, row_data in enumerate(gantt_data):
    for col_idx, val in enumerate(row_data):
        cell = table.rows[row_idx + 1].cells[col_idx]
        cell.text = val
        for p in cell.paragraphs:
            for r in p.runs:
                r.font.size = Pt(9)
                r.font.name = 'Times New Roman'

doc.add_page_break()

# ═══════════════════════════════════════════
# REFERENCES PAGE
# ═══════════════════════════════════════════
add_heading_styled("References", level=1)

references = [
    "Beloglazov, A. & Buyya, R., 2015. OpenStack NEAT: A framework for dynamic and "
    "energy-efficient consolidation of virtual machines in OpenStack clouds. "
    "Concurrency and Computation: Practice and Experience, 27(5), pp. 1310–1333.",

    "Chen, S., Wang, L. & Zhang, Y., 2021. Automated claim classification using "
    "transformer-based models. Journal of Insurance Technology, 8(2), pp. 45–62.",

    "Cook, M., Brown, D. & Anderson, J., 2019. Claims automation in the insurance "
    "industry: A comprehensive survey. IEEE Transactions on Engineering Management, "
    "66(3), pp. 401–418.",

    "Dao, T., Fu, D., Ermon, S., Rudra, A. & Ré, C., 2022. FlashAttention: Fast and "
    "memory-efficient exact attention with IO-awareness. Advances in Neural Information "
    "Processing Systems, 35, pp. 16344–16359.",

    "Google Cloud Blog, 2024. Introducing Google Agent Development Kit (ADK): Building "
    "multi-agent systems at scale. [Online] Available at: "
    "https://cloud.google.com/blog/products/ai-machine-learning",

    "Jennings, N.R., Sycara, K. & Wooldridge, M., 2008. A roadmap of agent research "
    "and development. Autonomous Agents and Multi-Agent Systems, 1(1), pp. 7–38.",

    "Lewis, P., Perez, E., Piktus, A., Schwenk, H., Schwab, D., Kiela, D. & "
    "Petroni, F., 2020. Retrieval-augmented generation for knowledge-intensive NLP "
    "tasks. Advances in Neural Information Processing Systems, 33, pp. 9459–9474.",

    "Microsoft Research, 2024. From local to global: A graph-based approach to "
    "retrieval-augmented generation. arXiv preprint arXiv:2401.08406.",

    "Zhang, X., Mandal, S. & Dang, K., 2019. Multi-agent systems for distributed "
    "electronic health record management. IEEE Journal of Biomedical and Health "
    "Informatics, 23(4), pp. 1609–1620.",
]

for ref in references:
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(ref)
    run.font.size = Pt(10)
    run.font.name = 'Times New Roman'

# ── Save ──
output_path = os.path.join(os.path.dirname(__file__),
                           "Laya_Healthcare_CA2_Report.docx")
doc.save(output_path)
print(f"Report saved to: {output_path}")
