# National College of Ireland - Project Submission Sheet

**Student Name:** Mastan Vali Shaik  
**Student ID:** 24226807  
**Programme:** MSc in Artificial Intelligence  
**Year:** Sept 2025  
**Module:** Practicum  
**Lecturer:** Anderson Simiscuka  
**Submission Due Date:** 12 February 2026  
**Project Title:** Dynamic Personalization in Al Assistants: A Comparative Analysis of Fine-Tuning versus Retrieval-Augmented Generation Editable Memory Graphs  
**Word Count:** 1427  
**Academic Integrity Certificate Number:** s7XDW2tUq6  

I hereby certify that the information contained in this (my submission) is information pertaining to research I conducted for this project. All information other than my own contribution will be fully referenced and listed in the relevant bibliography section at the rear of the project. ALL internet material must be referenced in the references section. Students are encouraged to use the Harvard Referencing Standard supplied by the Library. To use other author's written or electronic work is illegal (plagiarism) and may result in disciplinary action. Students may be required to undergo a viva (oral examination) if there is suspicion about the validity of their submitted work.

**Signature:** Mastan Vali Shaik  
**Date:** 12 February 2026  

---

## AI Acknowledgement Supplement

**Module:** Practicum  
**Project Title:** Dynamic Personalization in Al Assistants: A Comparative Analysis of Fine-Tuning versus Retrieval-Augmented Generation Editable Memory Graphs

| Your Name/Student Number | Course | Date |
| :--- | :--- | :--- |
| 24226807 | MSc in Artificial Intelligence | 12 February 2026 |

This section is a supplement to the main assignment, to be used if AI was used in any capacity in the creation of your assignment.

### AI Acknowledgment
| Tool Name | Brief Description | Link to tool |
| :--- | :--- | :--- |
| | | |

### Description of AI Usage
| Tool Name | Description of use | Sample prompt | Sample response |
| :--- | :--- | :--- | :--- |
| [Insert Tool Name] | [Insert Description of use] | [Insert Sample prompt] | [Insert Sample response] |

### Evidence of AI Usage
* [Place evidence here]
* [Place evidence here]

---

# Dynamic Personalization in Al Assistants: A Comparative Analysis of Fine-Tuning versus Retrieval-Augmented Generation using Editable Memory Graphs

**Programme:** MSc in Artificial Intelligence  
**Author:** Mastan Vali Shaik (24226807)  
**Institution:** National College of Ireland  

## 1. Research Problem Background
Healthcare has reached a pivotal point with the transition of static Electronic Health Records (EHR) to dynamic, AI-powered patient assistants. This represents a massive paradigm shift in the architecture of EHR systems, from human-centric data entry systems to cognitive agent-based "Personalized Care." One factor driving this transition is "Cognitive Overload" experienced by patients who suffer from chronic conditions and experience difficulty in keeping track of medications schedules, contraindications, and changes in their appointment schedule.

There are several limitations associated with current LLM deployments due to the fact that typical models (i.e. GPT-4 and Llama-3) operate as "Frozen" snapshots of knowledge, which are unable to recall information about individual users that may change daily. There is a growing body of evidence that indicates that fine-tuning models on patient data pose significant privacy risks, since the model "remembers" the PII into the model's weights, and therefore is susceptible to extraction attacks. As such, there exists a significant "Privacy-Utility Gap" in current AI healthcare deployments, which may lead to issues regarding the ethical and legal viability of future AI deployments.

The ultimate goal of the vision for "AI Doctors" is to include real-time contextual awareness; however, traditional methods of updating models (i.e. Fine-Tuning) will not meet the requirements for scalability. Fine-Tuning is dependent on very computationally intensive training loops, which are typically too slow to adapt to the rapid changes in a patient's life (e.g. a sudden change in a patient's blood pressure medication today). In addition, the healthcare industry is transitioning towards "Agentic" architectures, in which AI will not only respond to queries but also take action (e.g. book appointments).

In addition to the above challenges, agentic architectures add another level of complexity - the "Editability Challenge." The ability to integrate multiple pieces of patient-related information necessitates a system where memories can be "deleted" or updated immediately -- something that fine-tuned models are incapable of doing without additional training. While there exist numerous bodies of literature focused on solving discrete portions of this problem, there is a need for a unified, standardized framework to enable autonomous agents to manage a dynamic, evolving graph of patient information while maintaining a high degree of clinical accuracy. The potential for "Hallucination," in which an AI generates a non-existent medical fact because it is unable to access the most up-to-date user information, continues to represent a significant barrier to the widespread adoption of AI healthcare assistants.

The proposed research aims to fill these gaps by presenting a Hierarchical Multi-Agent System that utilizes Editable Memory Graphs (EMG) to present a standardized interface between decision-making agents and patient data, thereby enabling true "self-updating" and "privacy-preserving" healthcare operations.

## 2. Research Question
How far can a Retrieval-Augmented Generation (RAG) architecture, specifically utilizing Editable Memory Graphs (EMG), surpass Parametric Fine-Tuning in regards to real-time knowledge mutability (changing user facts without having to retrain) and the decrease of hallucinations when creating a personalized, voice-activated AI healthcare assistant?

## 3. Justification

### Contribution to Knowledge
This research will make a substantial contribution to the relatively new field of Personalized AI Agents in the healthcare sector. Most existing literature is based on either Static RAG (documents) or Static Fine-Tuning. This research will bridge the "Semantic Gap" between high-level patient needs (e.g., "My doctor changed my dose") and low-level data management (e.g., "Update Node A in Graph Database"). Furthermore, the project will demonstrate a standardized methodology for "Agent-to-Graph" communications essential to realizing the long-term memory concept envisioned for next-generation AI assistants.

### Feasibility
The project is feasible within the time constraints of a practicum by utilizing readily available commercial-off-the-shelf (COTS) tools and avoiding the use of proprietary hospital data. The Orchestration Engine will utilize LangGraph or LangChain for a managed agent lifecycle. Protocol Standards will rely on the open source Editable Memory Graph (EMG) framework to structure patient data. Data Availability is secured using the Synthea Patient Generator, which creates realistic, synthetic (fake) patient history data (EHRs), thereby not violating the privacy of any actual patient. Lastly, the Llama-3 (8B) open-source model will be utilized locally for inference purposes, minimizing cloud costs and simplifying code development.

### Clarity and Measurability
Success will be quantitatively measured through three rigid metrics:
* **Knowledge Mutability:** The accuracy of the system in providing answers immediately after a data update (e.g., "Modify my allergy to Peanuts"). Target: >95% accuracy for RAG vs <20% for Fine-Tuning.
* **Hallucination Rate:** Measured by the percent of answers that cite non-existent medical records during simulated "stress tests."
* **Operational Efficiency:** The responsiveness of the system measured by the latency (in seconds) required to integrate a new memory.

## 4. Specific Items to Investigate

### A. HMAS Architecture Development
* **Agent Design:** I will design a "Global Orchestrator" agent (LangChain), which can be considered the brain of this entire architecture. The Global Orchestrator agent has a high level of reasoning to decide whether an incoming question is classified as either a General Medical Question or a Personal Question. If it determines the question is a General Medical Question, it will send the question to PubMed. If it determines the question is a Personal Question, it will send the question to the Graph.
* **Child Agent Development:** There are three child agents within this system:
    * **Graph Manager Agent:** The Graph Manager Agent performs Insert/Delete functions to the Neo4j graph database each time the user adds a new statement of fact.
    * **Retrieval Agent:** A Retrieval Agent is a type of RAG agent that searches through the graph to determine relationships (i.e., Find all medications associated with 'Heart Condition').
    * **Clinical Safety Agent:** The Clinical Safety Agent is the final check before providing the user's response. It checks the provided response against standard clinical safety protocols to ensure that users receive safe responses.

### B. Protocol Development (EMG and Schema)
* **Graph Schema:** I will develop the schema for the "Editable Memory Graph." This includes defining what types of nodes exist (User, Medication, Condition, Doctor) and what types of edges exist (HAS PRESCRIPTION, IS ALLERGIC TO, VISITED ON).
* **Memory Cards:** I will develop a JSON schema for "Memory Cards," which are the data packets used to update the graph. An example of memory cards would include; if the user states "I am stopping taking Aspirin", the agent will generate a "Delete Link" card for the Orchestrator to process.

### C. Simulation of Scenarios
Three separate testing scenarios using the Synthea dataset will be tested:
* **Scenario A (The New Diagnosis):** This scenario simulates a patient being diagnosed with a new disease (Diabetes). This scenario tests how quickly the model adjusts the user's diet based upon their new diagnosis.
* **Scenario B (The Medication Conflict):** This scenario simulates a user adding a new medication that conflicts with an existing one. This scenario tests whether the "Graph Manager" identifies the conflict.
* **Scenario C (The Privacy Wipe):** This scenario simulates a "Right to be Forgotten" request. In testing this, it verifies whether the model removes the user's data from the system (this is impossible to do with fine-tuning, however it is possible to remove data in RAG).

### D. Comparative Analysis and Reporting
An A/B testing method will be utilized to compare Group 1 (Fine-Tuned) and Group 2 (EMG-RAG):
* **Group 1 (Fine-Tuned):** A Llama-3 model fine-tuned on the initial patient notes.
* **Group 2 (EMG-RAG):** The proposed Graph-RAG system connected to the live database.

I will use the results from the two groups to create a table that shows comparative value metrics between the two groups for both Answer Accuracy (ROUGE/BLEU scores against the true answers) and Update Speed.

## Bibliography
1.  Li, Y. et al. (2023) 'ChatDoctor: A Medical Chat Model Fine-Tuned on LLAMA Model using Medical Domain Knowledge', arXiv preprint arXiv:2303.14070. Available at: https://arxiv.org/abs/2303.14070
2.  Akkus, C. et al. (2024) 'Hidden Dangers of Fine-tuning Large Language Models on Generated Data', arXiv preprint arXiv:2409.11423. Available at: https://arxiv.org/abs/2409.11423
3.  Artsi, Y. et al. (2025) 'Challenges of Implementing LLMs in Clinical Practice: Perspectives', Journal of Clinical Medicine, 14(17), p. 6169. Available at: https://www.mdpi.com/2077-0383/14/17/6169
4.  Lewis, P. et al. (2020) 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks', Advances in Neural Information Processing Systems (NeurIPS), 33, pp. 9459-9474. Available at: https://proceedings.neurips.cc/paper/2020/hash/6b493230-Abstract.html
5.  Wang, Z. et al. (2024) 'Crafting Personalized Agents through Retrieval-Augmented Generation on Editable Memory Graphs', Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 4891-4906. Available at: https://aclanthology.org/2024.emnlp-main.281/
6.  Wu, S. et al. (2024) 'Retrieval-Augmented Generation for Natural Language Processing: A Survey', arXiv preprint arXiv:2407.13193. Available at: https://arxiv.org/abs/2407.13193
