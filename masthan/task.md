Here is the content converted into a Markdown file formatting, with accurate citations applied to each piece of information:

```markdown
# [cite_start]Medical Named Entity Recognition using BILSTM-CRF for Clinical Text [cite: 1]

* [cite_start]**Author:** Mastan Vali Shaik [cite: 2]
* [cite_start]**Course:** MSc in Artificial Intelligence (MSCAI1) [cite: 3]
* [cite_start]**Module:** H9MLAI: Machine Learning [cite: 4]
* [cite_start]**Institution:** National College of Ireland [cite: 5]
* [cite_start]**Location:** Dublin, Ireland [cite: 6]
* [cite_start]**Email:** x24226807@student.ncirl.ie [cite: 7]
* [cite_start]**Student ID:** 24226807 [cite: 8]

---

## [cite_start]Motivation and Introduction [cite: 9]

[cite_start]Doctors write clincal notes in free text everyday. [cite: 10] [cite_start]these notes are just unstructured sentences describing patient symptoms diagnoses, and medications. [cite: 10] [cite_start]For example if a patient comes in, the doctor might write: "Patient presents with Type 2 diabetes and hypertension. Prescribed Metformin". [cite: 11] [cite_start]Because of this, it is very hard for computers to understand and extract usefull information from the text. [cite: 12] [cite_start]Named Entity Recognition (NER) is a task to automatically identify and classify these medical terms. [cite: 13] [cite_start]This is very important for building patient profiles and checking drug interactions. [cite: 14] [cite_start]In this project I want to extract structured data using deep learning models. [cite: 15] [cite_start]BiLSTM-CRF (Bidirectional LSTM with Conditional Random Field) is the standard deep learning architecture for NER. [cite: 16] [cite_start]It reads text in both directions to understand context, which is much better than traditional machine learning models. [cite: 17] [cite_start]I will compare BILSTM-CRF with normal CRF and rule based algorithms. [cite: 18]

## [cite_start]Research Question [cite: 19]

[cite_start]How effectively can a BILSTM-CRF model extract medical entities (like diseases, drugs, dosages) from unstructured clinical text, and how does it compare to baseline models like traditional CRF when it comes to accuracy and F1 score? [cite: 20]

---

## [cite_start]Initial Review of Literature [cite: 21]

[cite_start]A lot of older research focused purely on simple statistical models or dictionary matching to find medical terms. [cite: 22] [cite_start]But these fail when there are new words or spelling mistakes. [cite: 23] [cite_start]Lample et al. [cite: 23] [cite_start][1] introduced the neural architectures for NER using BiLSTMs and CRFs. [cite: 24] [cite_start]They showed that BiLSTM-CRF can get state of the art results without needing alot of feature engineering. [cite: 25] Habibi et al. [cite_start][2] showed that using proper word embeddings makes a huge difference in biomedical text. [cite: 26] [cite_start]They used deep learning with word embeddings and it improved biomedical named entity recognition alot compared to older methods. [cite: 27] Li et al. [cite_start][3] created the BioCreative V CDR task corpus, which is a great resource for chemical disease relation extraction. [cite: 28] [cite_start]It provides thousands of disease and chemical mentions for training the models. [cite: 29] [cite_start]Also Doğan et al. [cite: 29] [cite_start][4] created the NCBI disease corpus which only focues on disease names but maps them to standard medical codes. [cite: 30] Wang et al. [cite_start][5] did a literature review on clinical information extraction and noted that deep learning is taking over traditional ML. [cite: 31] [cite_start]But there is still a gap in directly comparing the inference time and performance trade-offs of BiLSTM-CRF against simple CRF on specific datasets like BC5CDR. [cite: 32] [cite_start]My project tries to fix this by directly comparing them. [cite: 33]

---

## [cite_start]Data Sources and Statistics [cite: 34]

* [cite_start]**Datasets:** BC5CDR (BioCreative V CDR) and NCBI Disease Corpus. [cite: 35]
* [cite_start]**Source:** Downloaded from their official research repositories. [cite: 36]
* [cite_start]**Description (BC5CDR):** Has about 1,500 PubMed abstracts with entities for Diseases and Chemicals/Drugs. [cite: 37, 38] [cite_start]Size is around 5,000 disease mentions and 5,300 chemical mentions. [cite: 39]
* [cite_start]**Description (NCBI Disease Corpus):** Has 793 PubMed abstracts. [cite: 40] [cite_start]It only contains disease names (around 6,892 mentions). [cite: 40]
* [cite_start]**Splits:** Both datasets come with standard Train, Dev and Test splits. [cite: 41] [cite_start]I will use 70% Train, 15% Validation and 15% Test. [cite: 42]

---

## [cite_start]Methods [cite: 43]

[cite_start]To complete the project, I will implement and evaluate these algorthims: [cite: 44]

1.  [cite_start]**Rule-based Matching:** A simple baseline using dictionary matching with medical vocabularies. [cite: 45] [cite_start]It is fast but not very smart. [cite: 45]
2.  [cite_start]**CRF only (Traditional ML):** Traditional Conditional Random Field without neural networks. [cite: 46] [cite_start]Good for sequence tagging but relies on manual features. [cite: 47]
3.  [cite_start]**BILSTM-CRF (Deep Learning):** The main deep learning model. [cite: 48] [cite_start]The BiLSTM layer gets the context from both sides of a word, and the CRF layer ensures valid tag sequences (like B-Disease followed by I-Disease). [cite: 48] [cite_start]I will also use biomedical word embeddings like BioWordVec. [cite: 49]

---

## [cite_start]Evaluation Methods [cite: 50]

[cite_start]The models will be evaluated based on the standard classification metrics for NER: [cite: 51]

* [cite_start]**Precision:** Out of all predicted entities, how many are actually correct? [cite: 52]
* [cite_start]**Recall:** Out of all actual entities in the text, how many did the model find? [cite: 53]
* [cite_start]**F1-Score:** The harmonic mean of Precision and Recall. [cite: 54] [cite_start]This is the most important metric because the data might be imbalanced. [cite: 54]

[cite_start]I will also measure the computational efficiency, like training time and inference speed, to see if the deep learning model is too slow compared to the traditional CRF model. [cite: 55]

---

## [cite_start]References [cite: 56]

* [cite_start][1] G. Lample, M. Ballesteros, S. Subramanian, K. Kawakami, and C. Dyer, "Neural Architectures for Named Entity Recognition," Proceedings of NAACL-HLT, pp. 260-270, 2016. [cite: 57]
* [2] M. Habibi, L. Weber, M. Neves, D. L. Wiegandt, and U. Leser, "Deep learning with word embeddings improves biomedical named entity recognition," Bioinformatics, vol. 33, no. [cite_start]14, pp. 137-148, 2017. [cite: 58, 59]
* [cite_start][3] J. Li et al., "BioCreative V CDR task corpus: a resource for chemical disease relation extraction," Database, 2016. [cite: 60]
* [4] R. I. Doğan, R. Leaman, and Z. Lu, "NCBI disease corpus: A resource for disease name recognition and concept normalization," Journal of Biomedical Informatics, vol. [cite_start]47, pp. 1-10, 2014. [cite: 61, 62]
* [5] Y. Wang et al., "Clinical information extraction applications: A literature review," Journal of Biomedical Informatics, vol. [cite_start]77, pp. 34-49, 2018. [cite: 63, 64]
* [6] Y. Zhang et al., "BioWordVec, improving biomedical word embeddings with subword information and MeSH," Scientific Data, vol. 6, p. [cite_start]52, 2019. [cite: 65, 66]
```