"""Generate Word document from the CA2 proposal markdown."""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
import os

doc = Document()

# Set default font
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(12)

# Heading styles
for i in range(1, 4):
    hs = doc.styles[f'Heading {i}']
    hs.font.name = 'Times New Roman'
    hs.font.color.rgb = RGBColor(0, 0, 0)

# ========== TITLE PAGE ==========
for _ in range(6):
    doc.add_paragraph('')

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run('Dynamic Healthcare Personalization in AI Assistants:\nA Comparative Analysis of LSTM Fine-Tuning versus\nRetrieval-Augmented Generation')
run.bold = True
run.font.size = Pt(18)
run.font.name = 'Times New Roman'

doc.add_paragraph('')

for line in [
    'Mastan Vali Shaik',
    'Student ID: 24226807',
    'Programme: MSc in Artificial Intelligence',
    'National College of Ireland',
    '',
    'Module: Practicum Internship Part 1 / Research in Computing',
    'Continuous Assessment 2',
]:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(line)
    r.font.size = Pt(13)
    r.font.name = 'Times New Roman'

doc.add_page_break()

# ========== ABSTRACT ==========
doc.add_heading('Abstract', level=1)
abstract_text = (
    'This research proposes building a personalised AI healthcare assistant that monitors '
    'daily health conditions through natural conversation. The study compares two approaches '
    'for powering such an assistant: fine-tuning a Long Short-Term Memory network on medical '
    'dialogue data, and implementing a Retrieval-Augmented Generation pipeline that retrieves '
    'relevant health knowledge before generating responses. Using a publicly available medical '
    'question-answer dataset, both systems will be evaluated on response accuracy, personalisation '
    'quality, and computational efficiency. The research aims to determine which approach delivers '
    'more reliable and context-aware health guidance, contributing practical insights for developing '
    'accessible AI-driven healthcare chatbots that adapt to individual patient needs.'
)
doc.add_paragraph(abstract_text)
# Word count check
wc = len(abstract_text.split())
print(f"Abstract word count: {wc}")

p = doc.add_paragraph()
r = p.add_run('Keywords: ')
r.bold = True
p.add_run('LSTM, Retrieval-Augmented Generation, Healthcare Chatbot, Personalisation, Deep Learning')

doc.add_page_break()

# ========== 1. INTRODUCTION ==========
doc.add_heading('1. Introduction', level=1)

intro_paragraphs = [
    'Managing personal health on a daily basis remains a challenge for many people. Patients who live with ongoing conditions such as diabetes, heart disease, or respiratory problems often struggle to keep track of their symptoms, medications, and lifestyle changes. Traditional healthcare relies on periodic visits to a doctor, which leaves gaps between appointments where patients must manage their own care without expert guidance. A conversational AI assistant that can answer health questions, remember past interactions, and offer personalised advice could fill this gap and help patients stay on top of their well-being every day.',

    'Recent advances in deep learning and natural language processing have created two distinct paths for building such an assistant. The first path is model fine-tuning, where a neural network is trained directly on medical data so that its internal weights encode health knowledge. Long Short-Term Memory networks, originally introduced by Hochreiter and Schmidhuber (1997), are a well-established architecture for learning from sequential data. An LSTM-based assistant would learn patterns from medical conversations during training and rely on that stored knowledge to answer questions at inference time. The strength of this approach is that all the knowledge lives inside the model, making it fast to respond. However, updating the knowledge requires retraining, and the model may generate incorrect responses when it encounters topics outside its training data.',

    'The second path is Retrieval-Augmented Generation, a framework proposed by Lewis et al. (2020) that separates knowledge storage from language generation. Instead of memorising facts, a RAG system searches an external knowledge base at query time, retrieves the most relevant documents, and passes them to a language model that crafts a response grounded in the retrieved evidence. For a healthcare assistant, this means the system can access up-to-date medical guidelines, patient-specific records, and drug interaction databases without needing to retrain the underlying model. The trade-off is that retrieval adds latency and the quality of responses depends on the relevance of the retrieved documents.',

    'Both approaches have individually shown promise in medical applications. Rajkomar et al. (2018) demonstrated that deep learning models trained on electronic health records can predict clinical events with high accuracy, while Singhal et al. (2023) showed that large language models augmented with retrieval mechanisms achieve expert-level performance on medical reasoning tasks. However, there is limited research that directly compares these two paradigms side by side on the same healthcare task using the same evaluation criteria. This gap is particularly significant because practitioners building health assistants need clear guidance on which approach suits different clinical scenarios.',

    'The research question driving this study is: How does a fine-tuned LSTM model compare to a Retrieval-Augmented Generation pipeline in terms of response accuracy, personalisation capability, and efficiency when building a personalised AI healthcare assistant?',

    'The proposed solution involves implementing both systems using a common medical question-answer dataset. The LSTM model will be fine-tuned on health dialogues to learn response generation directly from the data. The RAG system will store the same health knowledge in a vector database and retrieve relevant information before generating each response. Both systems will be evaluated using the same set of metrics, enabling a fair and direct comparison.',

    'This research makes three contributions. First, it provides a practical comparison of fine-tuning versus retrieval-based methods for healthcare personalisation. Second, it identifies the strengths and weaknesses of each approach for different types of health queries. Third, it offers a reproducible framework that other researchers can use to evaluate new methods for health assistant development.',

    'The remainder of this document is organised as follows. Section 2 reviews existing literature on LSTM-based clinical models, RAG systems in healthcare, and comparative studies between these paradigms. Section 3 describes the research method, including the dataset, system architectures, evaluation plan, ethical considerations, and project timeline.',
]

for para in intro_paragraphs:
    p = doc.add_paragraph(para)
    p.paragraph_format.space_after = Pt(6)
    # Bold the research question
    if 'research question' in para.lower() and 'How does' in para:
        p.clear()
        r1 = p.add_run('The research question driving this study is: ')
        r2 = p.add_run('How does a fine-tuned LSTM model compare to a Retrieval-Augmented Generation pipeline in terms of response accuracy, personalisation capability, and efficiency when building a personalised AI healthcare assistant?')
        r2.bold = True
        r2.italic = True

doc.add_page_break()

# ========== 2. LITERATURE REVIEW ==========
doc.add_heading('2. Literature Review', level=1)

doc.add_heading('A. LSTM and Recurrent Networks for Clinical Applications', level=2)
lit_a = [
    'Recurrent neural networks have been widely adopted for processing sequential medical data, from patient time-series to clinical text. Hochreiter and Schmidhuber (1997) introduced the LSTM architecture to solve the vanishing gradient problem that limited earlier recurrent networks (Google Scholar: 85,000+ citations). Their gating mechanism allows the network to selectively remember or forget information over long sequences, which is essential for medical data where a symptom mentioned early in a patient history may be relevant to a diagnosis discussed much later. In contrast to this foundational theoretical contribution, Sherstinsky (2020) provided a modern practical review of LSTM fundamentals and their real-world deployment patterns (Google Scholar: 2,500+ citations). While Hochreiter and Schmidhuber focused on the mathematical formulation of gating, Sherstinsky examined how practitioners actually configure and train LSTM networks across different domains, highlighting that hyperparameter choices such as hidden layer size and dropout rate have a significant impact on clinical prediction tasks. Both works confirm that LSTM remains a reliable architecture for sequential health data, but Sherstinsky\'s practical perspective reveals that successful deployment requires careful tuning rather than simply applying the architecture out of the box.',

    'Building on these foundations, Rajkomar et al. (2018) applied deep learning models, including recurrent architectures, to electronic health records from two large hospitals and demonstrated accurate prediction of in-hospital mortality, unexpected readmission, and prolonged length of stay (Google Scholar: 3,000+ citations). Their work showed that deep models trained directly on raw clinical data can match or exceed traditional clinical scoring systems. In a different clinical context, Li et al. (2023) fine-tuned a large language model on medical dialogue data to create ChatDoctor, a conversational system that can answer patient questions with clinically relevant responses (Google Scholar: 800+ citations). While Rajkomar et al. focused on structured prediction tasks where the model outputs a probability score, Li et al. addressed the more complex challenge of generating free-text medical responses. Both studies demonstrate the value of training models directly on healthcare data, but they also reveal a shared limitation: once trained, these models cannot easily incorporate new medical knowledge without retraining. This limitation is particularly problematic in healthcare, where treatment guidelines and drug information are updated frequently, and motivates the exploration of retrieval-based alternatives that can access current knowledge at inference time.',
]
for para in lit_a:
    p = doc.add_paragraph(para)
    p.paragraph_format.space_after = Pt(6)

doc.add_heading('B. Retrieval-Augmented Generation in Healthcare', level=2)
lit_b = [
    'The concept of augmenting language models with external knowledge retrieval has emerged as a powerful alternative to pure fine-tuning. Lewis et al. (2020) introduced the RAG framework at NeurIPS, demonstrating that combining a dense passage retriever with a sequence-to-sequence generator produces responses that are both more factually accurate and more easily updated than responses from models that rely solely on parametric knowledge (CORE Rank: A*). Their key insight is that separating the knowledge store from the reasoning engine allows the system to be updated by simply modifying the document collection, without touching the model weights. In parallel, Guu et al. (2020) proposed REALM, a retrieval-augmented language model pre-training approach that learns to retrieve documents as part of the pre-training process itself (ICML, CORE Rank: A*). While Lewis et al. applied retrieval at inference time using a pre-trained retriever, Guu et al. integrated retrieval into the training loop so that the model learns what information to retrieve. Both approaches show clear improvements over non-retrieval baselines on knowledge-intensive tasks, but they differ in complexity: Lewis et al.\'s approach is simpler to implement and adapt to new domains, making it more practical for healthcare applications where computational resources may be limited.',

    'In the medical domain specifically, Singhal et al. (2023) developed Med-PaLM, a large language model that achieved expert-level scores on medical licensing examinations by combining model training with retrieval of clinical evidence (Google Scholar: 1,500+ citations). Their results demonstrated that retrieval significantly reduces the hallucination rate, which is the tendency of language models to generate plausible but incorrect medical facts. Addressing the same hallucination concern from a different angle, Zakka et al. (2024) developed Almanac, a retrieval-augmented clinical language model that grounds every generated response in specific medical references, allowing clinicians to verify the source of each claim. While Singhal et al. focused on achieving high accuracy on standardised medical benchmarks, Zakka et al. prioritised traceability and clinical trust by ensuring that each piece of generated advice can be traced back to a specific source document. Both works highlight that retrieval-augmented systems are better suited for safety-critical healthcare applications than pure generative models, because they provide an evidence trail that clinicians can audit.',
]
for para in lit_b:
    p = doc.add_paragraph(para)
    p.paragraph_format.space_after = Pt(6)

doc.add_heading('C. Comparing Fine-Tuning with Retrieval-Based Approaches', level=2)
lit_c = [
    'A small but growing body of research has begun to directly compare parametric fine-tuning with retrieval-based methods. Vaswani et al. (2017) introduced the Transformer architecture that underpins most modern language models, establishing the attention mechanism that both fine-tuned and retrieval-augmented systems now rely upon (NeurIPS, CORE Rank: A*, Google Scholar: 120,000+ citations). Their self-attention mechanism allows models to weigh the importance of different parts of the input, which is relevant to this research because both the LSTM fine-tuning approach and the RAG pipeline must process and prioritise different pieces of health information. While Transformers have largely replaced LSTMs in many natural language processing tasks, LSTMs remain competitive for smaller datasets and lower-resource settings, which is the practical scenario this research targets.',

    'Ben Abacha and Demner-Fushman (2019) specifically addressed medical question answering by combining retrieval with textual entailment, using the MedQuAD dataset of medical question-answer pairs sourced from trusted health institutions (Google Scholar: 200+ citations). Their hybrid approach retrieved candidate answers from a medical knowledge base and then used a neural model to determine which retrieved passage best answered the question. This work is directly relevant because it demonstrates that a retrieval-first strategy can achieve strong performance on medical QA even without massive model fine-tuning. In contrast, Li et al. (2023) showed that fine-tuning alone, when applied to a sufficiently large language model with enough medical dialogue data, can also produce high-quality medical responses without any retrieval component. The key tension between these two works\u2014retrieval-based accuracy versus fine-tuned fluency\u2014is precisely the research gap this proposal addresses.',
]
for para in lit_c:
    p = doc.add_paragraph(para)
    p.paragraph_format.space_after = Pt(6)

doc.add_heading('D. Research Niche', level=2)
niche = 'The literature reveals that both LSTM fine-tuning and RAG have individually demonstrated strong results in healthcare applications. However, there is a clear absence of studies that compare these two approaches directly, using the same dataset, the same evaluation metrics, and the same clinical task. Most existing work either proposes a fine-tuned model and evaluates it in isolation, or builds a RAG system and compares it against non-retrieval baselines. This research fills that gap by implementing both approaches for a personalised health assistant chatbot and providing a side-by-side comparison that answers a practical question: should developers of health AI assistants invest in fine-tuning their models on medical data, or should they build retrieval pipelines that access external medical knowledge? The expected contribution is a clear, evidence-based recommendation supported by quantitative evaluation across multiple dimensions of performance.'
doc.add_paragraph(niche).paragraph_format.space_after = Pt(6)

doc.add_page_break()

# ========== 3. RESEARCH METHOD ==========
doc.add_heading('3. Research Method and Specification', level=1)

doc.add_heading('A. Research Method', level=2)
p = doc.add_paragraph('This research follows the CRISP-DM methodology (Wirth and Hipe, 2000), a standard framework for data-driven projects that progresses through six phases: business understanding, data understanding, data preparation, modelling, evaluation, and deployment.')
p.paragraph_format.space_after = Pt(6)

# Data Selection
p = doc.add_paragraph()
r = p.add_run('Data Selection and Understanding. ')
r.bold = True
p.add_run('The study will use the MedQuAD dataset (Ben Abacha and Demner-Fushman, 2019), a publicly available collection of medical question-answer pairs sourced from trusted institutions including the National Institutes of Health and the National Library of Medicine. The dataset contains approximately 47,000 question-answer pairs covering a wide range of health topics including symptoms, treatments, prevention, and risk factors. A representative subset of approximately 5,000 pairs will be selected, focusing on topics relevant to daily health monitoring such as chronic disease management, medication guidance, nutrition, and lifestyle recommendations.')
p.paragraph_format.space_after = Pt(6)

# Data Preparation
p = doc.add_paragraph()
r = p.add_run('Data Preparation. ')
r.bold = True
p.add_run('The selected question-answer pairs will undergo standard text preprocessing: lowercasing, tokenisation using a medical-aware tokeniser, removal of formatting artefacts, and splitting into training (70%), validation (15%), and test (15%) sets. For the LSTM approach, questions and answers will be converted into numerical sequences using word embeddings trained on the medical corpus. For the RAG approach, the answer corpus will be chunked into passages of approximately 200 tokens each and encoded into dense vector representations using a sentence embedding model.')
p.paragraph_format.space_after = Pt(6)

# LSTM Pipeline
p = doc.add_paragraph()
r = p.add_run('LSTM Fine-Tuning Pipeline. ')
r.bold = True
p.add_run('The first system will use an encoder-decoder architecture based on LSTM layers. The encoder will process the input health question as a sequence of word embeddings, producing a context vector that summarises the question. The decoder will generate the health response word by word, attending to the encoder\'s output at each step. The architecture will consist of a two-layer bidirectional LSTM encoder with 256 hidden units and a two-layer LSTM decoder with 256 hidden units, using attention mechanism over the encoder states. The model will be trained using cross-entropy loss with the Adam optimiser, a learning rate of 0.001 with decay scheduling, and early stopping based on validation loss. Dropout of 0.3 will be applied between layers to prevent overfitting. Training will be conducted using PyTorch on a machine with GPU support.')
p.paragraph_format.space_after = Pt(6)

# RAG Pipeline
p = doc.add_paragraph()
r = p.add_run('RAG Pipeline. ')
r.bold = True
p.add_run('The second system will follow the retrieval-augmented generation framework (Lewis et al., 2020). When a user submits a health question, the system will first encode the question into a dense vector using a sentence transformer model. This vector will be compared against pre-encoded passages from the medical knowledge base stored in a FAISS vector index for fast similarity search. The top-k most relevant passages (k=5) will be retrieved and concatenated with the original question to form an augmented prompt. This prompt will then be passed to a language model that generates the final response grounded in the retrieved evidence. The retrieval component will use the all-MiniLM-L6-v2 sentence transformer for encoding, and the generation component will use an open-source language model suitable for the available computational resources.')
p.paragraph_format.space_after = Pt(6)

# Personalisation
p = doc.add_paragraph()
r = p.add_run('Personalisation Mechanism. ')
r.bold = True
p.add_run('Both systems will incorporate a simple personalisation layer. A user profile will store basic health information such as age, known conditions, current medications, and recent symptoms. For the LSTM system, this profile will be encoded as an additional context vector concatenated with the question encoding. For the RAG system, the user profile will be appended to the retrieval query to bias the search toward relevant patient contexts. This allows the assistant to provide responses tailored to the individual user rather than generic medical advice.')
p.paragraph_format.space_after = Pt(6)

# Resources
doc.add_heading('B. Research Resources', level=2)
table = doc.add_table(rows=11, cols=2)
table.style = 'Table Grid'
table.alignment = WD_TABLE_ALIGNMENT.CENTER
headers = ['Resource', 'Purpose']
data = [
    ('MedQuAD Dataset', 'Medical question-answer pairs for training and evaluation'),
    ('Python 3.10+', 'Primary programming language'),
    ('PyTorch', 'LSTM model implementation and training'),
    ('LangChain', 'RAG pipeline orchestration'),
    ('FAISS', 'Vector similarity search for document retrieval'),
    ('Sentence-Transformers', 'Text encoding for RAG retrieval'),
    ('Hugging Face Transformers', 'Pre-trained language models'),
    ('scikit-learn', 'Evaluation metrics and data splitting'),
    ('Google Colab / Local GPU', 'Model training environment'),
    ('Git / GitHub', 'Version control and reproducibility'),
]
for i, h in enumerate(headers):
    cell = table.rows[0].cells[i]
    cell.text = h
    cell.paragraphs[0].runs[0].bold = True
for i, (res, purp) in enumerate(data):
    table.rows[i+1].cells[0].text = res
    table.rows[i+1].cells[1].text = purp

doc.add_paragraph('')

# Evaluation
doc.add_heading('C. Evaluation', level=2)
eval_items = [
    ('Response Accuracy.', 'Measured by ROUGE-L and BLEU scores comparing generated responses against reference answers. ROUGE-L captures the longest common subsequence between generated and reference text, while BLEU measures n-gram precision.'),
    ('Semantic Similarity.', 'Measured by BERTScore, which uses contextual embeddings to compare the meaning of generated and reference responses, capturing cases where the system provides correct information using different wording.'),
    ('Personalisation Quality.', 'Measured by manual evaluation on a subset of 100 test questions. Each response will be scored on a 1-5 scale for relevance to the user profile, specificity of advice, and appropriateness.'),
    ('Computational Efficiency.', 'Measured by inference latency (milliseconds per response), model size (parameters and storage), and memory usage during inference.'),
    ('Hallucination Rate.', 'Measured by the proportion of generated responses containing medical claims not supported by the training data or retrieved documents. A medical professional will review a random sample of 50 responses from each system.'),
]
for bold_part, text in eval_items:
    p = doc.add_paragraph()
    r = p.add_run(bold_part + ' ')
    r.bold = True
    p.add_run(text)
    p.paragraph_format.space_after = Pt(4)

# Ethics
doc.add_heading('D. Ethical Considerations', level=2)
ethics = [
    ('Data Privacy.', 'The MedQuAD dataset consists of publicly available medical information from government health websites and does not contain any personally identifiable patient data. No real patient records will be used at any stage of this research. All user profiles used for personalisation testing will be synthetic.'),
    ('Medical Safety.', 'The AI assistant developed in this research is a proof of concept for academic purposes and is not intended for clinical deployment. All generated health responses will carry a clear disclaimer that they do not constitute medical advice. The evaluation will specifically measure hallucination rates to quantify the risk of generating incorrect medical information.'),
    ('Bias and Fairness.', 'The MedQuAD dataset is sourced from English-language US government health websites, which may introduce geographic and linguistic bias. The synthetic user profiles used for personalisation testing will include a range of ages, conditions, and demographics to assess whether either system shows differential performance across user groups.'),
    ('Transparency.', 'All code, configuration files, evaluation scripts, and processed datasets will be made available in a public repository. The RAG system\'s retrieval mechanism inherently provides transparency by showing which source documents informed each response.'),
]
for bold_part, text in ethics:
    p = doc.add_paragraph()
    r = p.add_run(bold_part + ' ')
    r.bold = True
    p.add_run(text)
    p.paragraph_format.space_after = Pt(4)

# Project Plan / Gantt
doc.add_heading('E. Project Plan', level=2)
gantt = doc.add_table(rows=10, cols=6)
gantt.style = 'Table Grid'
gantt.alignment = WD_TABLE_ALIGNMENT.CENTER
gantt_headers = ['Task', 'May 2026', 'Jun 2026', 'Jul 2026', 'Aug 2026', 'Sep 2026']
gantt_data = [
    ('Dataset collection & preprocessing', '████', '', '', '', ''),
    ('Literature review refinement', '████', '██', '', '', ''),
    ('LSTM model design & training', '', '████', '██', '', ''),
    ('RAG pipeline implementation', '', '████', '██', '', ''),
    ('Personalisation layer', '', '', '████', '', ''),
    ('Evaluation & comparison', '', '', '████', '██', ''),
    ('Error analysis & refinement', '', '', '', '████', ''),
    ('Report writing', '', '', '██', '████', '██'),
    ('Final review & submission', '', '', '', '', '████'),
]
for i, h in enumerate(gantt_headers):
    cell = gantt.rows[0].cells[i]
    cell.text = h
    cell.paragraphs[0].runs[0].bold = True
for i, row_data in enumerate(gantt_data):
    for j, val in enumerate(row_data):
        gantt.rows[i+1].cells[j].text = val

doc.add_paragraph('')
milestones = [
    'End of May 2026: Dataset prepared and ready for modelling.',
    'End of June 2026: Both LSTM and RAG systems producing initial responses.',
    'End of July 2026: Evaluation complete with preliminary results.',
    'End of August 2026: Error analysis and report first draft complete.',
    'September 2026: Final submission.',
]
p = doc.add_paragraph()
r = p.add_run('Milestones:')
r.bold = True
for m in milestones:
    doc.add_paragraph(m, style='List Bullet')

doc.add_page_break()

# ========== REFERENCES ==========
doc.add_heading('References', level=1)
refs = [
    'Ben Abacha, A. and Demner-Fushman, D. (2019) \'A question-entailment approach to question answering\', BMC Bioinformatics, 20(511). doi:10.1186/s12859-019-3119-4. [Google Scholar: 200+ citations]',
    'Guu, K., Lee, K., Tung, Z., Pasupat, P. and Chang, M.W. (2020) \'REALM: Retrieval-Augmented Language Model Pre-Training\', Proceedings of the International Conference on Machine Learning (ICML). [CORE Rank: A*]',
    'Hochreiter, S. and Schmidhuber, J. (1997) \'Long Short-Term Memory\', Neural Computation, 9(8), pp. 1735-1780. doi:10.1162/neco.1997.9.8.1735. [Google Scholar: 85,000+ citations]',
    'Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S. and Kiela, D. (2020) \'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks\', Advances in Neural Information Processing Systems (NeurIPS), 33, pp. 9459-9474. [CORE Rank: A*]',
    'Li, Y., Li, S., Wang, S., Zhang, J., Jiang, H., Ma, Y., You, Y., Zhong, Z. and Zhang, H. (2023) \'ChatDoctor: A Medical Chat Model Fine-Tuned on LLaMA Model Using Medical Domain Knowledge\', arXiv preprint arXiv:2303.14070. [Google Scholar: 800+ citations]',
    'Rajkomar, A. et al. (2018) \'Scalable and accurate deep learning with electronic health records\', NPJ Digital Medicine, 1(18). doi:10.1038/s41746-018-0029-1. [Google Scholar: 3,000+ citations]',
    'Sherstinsky, A. (2020) \'Fundamentals of Recurrent Neural Network (RNN) and Long Short-Term Memory (LSTM) Network\', Physica D: Nonlinear Phenomena, 404, p. 132306. doi:10.1016/j.physd.2019.132306. [Google Scholar: 2,500+ citations]',
    'Singhal, K. et al. (2023) \'Large Language Models Encode Clinical Knowledge\', Nature, 620, pp. 172-180. doi:10.1038/s41586-023-06291-2. [Google Scholar: 1,500+ citations]',
    'Vaswani, A. et al. (2017) \'Attention Is All You Need\', Advances in Neural Information Processing Systems (NeurIPS), 30. [CORE Rank: A*]',
    'Wirth, R. and Hipe, J. (2000) \'CRISP-DM: Towards a standard process model for data mining\', Proceedings of the Fourth International Conference on the Practical Application of Knowledge Discovery and Data Mining, pp. 29-39. [Google Scholar: 5,000+ citations]',
    'Zakka, C. et al. (2024) \'Almanac - Retrieval-Augmented Language Models for Clinical Medicine\', NEJM AI, 1(2). doi:10.1056/AIoa2300068. [Google Scholar: 150+ citations]',
]
for ref in refs:
    doc.add_paragraph(ref, style='List Number')

# Save
out_path = os.path.join(os.path.dirname(__file__), 'Masthan_CA2_Proposal.docx')
doc.save(out_path)
print(f"Saved to: {out_path}")
print("Done!")
