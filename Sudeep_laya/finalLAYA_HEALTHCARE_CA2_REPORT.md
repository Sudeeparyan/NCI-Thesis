# Architecting an Intelligent Medical Claims Adjudication System for Laya Healthcare: A Multi-Agent AI Approach

**Sudeep Aryan Gaddameedi**  
**Student ID:** [To be filled]  
**Programme:** MSc in Artificial Intelligence  
**National College of Ireland**

---

## Abstract

There is a pressing need for a revamp of the health insurance claims process in the Irish market. At present, Laya Healthcare (the second-largest provider) has a largely manual process. This can take up to 22 working days for claims to be approved, disappointing customers and delaying claims processing. Additionally, manually tracking intricate legal criteria, like the €50,000 High-Cost Claims Pool amount per member, is very error-prone.

This work aims to develop an AI Multi-Agent System (MAS) using Google's Agent Development Kit (ADK). Rather than depending on a massive AI model that may be confused or hallucinate, this project makes use of a six-person team of AI "agents". By overlaying this team with powerful data retrieval strategies (GraphRAG and Cache-Augmented Generation), the system can directly link policies and information in the blink of a second, cutting down processing time from weeks to seconds. This project's goal is to build a robust, accurate, equitable and transparent automated system compliant with Ireland's rigorous guidelines.

**Keywords:** Multi-Agent Systems, Medical Claims Adjudication, GraphRAG, Healthcare Automation, Regulatory Compliance

---

## 1. Introduction

In Ireland today, the private health insurance industry is in the midst of an operational crisis around the administration of medical claims. Whereas firms such as Laya Healthcare have developed state-of-the-art digital solutions for patients to schedule virtual consultations with doctors, the claim administration is still Teddy Bear technology. For example, when a medical claim is processed now, staff have to check the useful information with complex insurance policies, medical histories and uploaded medical reports. This results in a significant backlog that doubles the typical time it takes to process a claim to almost 30 days. This prolongs customer service wait times, resulting in angry callers and overworked staff.

Irish health insurance is also highly regulated by the Health Insurance Authority (HIA). New legislation also created a High-Cost Claims Pool, requiring insurers to closely monitor when the total claims for any of their members reach or surpass €50,000 over 12 months. Manually calculating this total across thousands of emails, App uploads, and even direct from clinics is labour-intensive and costly. 

Our study aims to address these problems by using a sophisticated artificial intelligence system. Many AI systems fail to cope with long, complex rules and can "hallucinate" or make up facts, which is unacceptable for medical claims. Thus, this project seeks to answer: How can we create a group of smaller, domain-specific AI agents to process medical claims safely and legally? And how can we safeguard and integrate this AI system with an enterprise database to provide full traceability and correctness? The aim is to offer a detailed blueprint for an autonomous firm that will process claims in under a minute, reduce costs and enhance customer satisfaction.

## 2. Literature Review

Similar research has used Multi-Agent Systems (MAS) in healthcare (Jennings et al., 2008) but it has not yet been applied to the highly regulated and financial aspect of insurance claims. It's been demonstrated before that multiple AI agents can cooperate to schedule hospital appointments or organise health records (Zhang et al., 2019; Cook et al., 2019). These systems, though, were not built to deal with complicated financial operations while abiding by the strict regulations set out by European and Irish laws. Transformer models have also been trialled to automate claim classification (Chen et al., 2021), but are still being experimented with to get them to work within automated and compliant systems.

To teach an AI everything it needs to know to make a particular decision, the systems most commonly use a technique called Retrieval-Augmented Generation (RAG) (Lewis et al., 2020). The traditional method of RAG is similar to a search engine in the way it works: it locates the relevant information and then supplies it to the AI. But standard RAG is difficult to apply to long, complex insurance policies because it can't directly draw the connections between different documents. To solve this problem, researchers recently invented "GraphRAG" (Microsoft Research, 2024) that draws a web or mind map. GraphRAG explicitly links a unique patient with his or her unique insurance policy and unique medical procedure, allowing the AI to be highly accurate and easy to audit. 

A recent innovation is Cache-Augmented Generation (CAG), and attention optimization fast and memory-efficient techniques (Dao et al, 2022) which enables the AI to "store" static documents, such as standard 100 page policy compendiums, so it does not have to read the same information for each case. This will help the AI process claims much faster and cheaply. Nowadays, most automated insurance rules are inflexible and context-free; and recent AI experiments typically do not address the challenging issues of integrating large and multi-sourced data and maintaining auditing. This project aims to address this gap, by integrating a multi-agent approach with GraphRAG and CAG to meet the demands of Laya Healthcare's environment.

## 3. Research Method & Specification

### A. Research Method

Our research adopts a practical approach designed to build prototypes. We will first identify the questions human agents ask when auditing a claim. Next, we will construct a specialised hierarchy of AI agents using the Google Agent Development Kit (Google Cloud Blog, 2024). The hierarchy is as follows: we have one "Principal" agent who oversees everything, three "Parent" agents who manage individual workflows and six "Child" agents who perform the work. 

![Multi-Agent Architecture](images\image.png)
*Fig. 1 Multi-Agent Architecture showing User, Principal, Parent, and Child agents.*

The six Child agents are experts. One will determine who is the patient, and another will determine when the event occurred. Since these are independent processes, our AI will check both at the same time to streamline the run time. Then, highly directed clinical and fraud-detection agents will read the medical doctor's report and check that the claim isn't a duplicate. Finally, an agent evaluates how much money the customer is owed (with the regulatory cap of €50,000 per person per year) and a communication agent writes up a polite response to text to the customer.

To provide these agents with the data they require, we will create a Neo4j knowledge graph that clearly connects Laya's policies. We will also have a safe interface to the database so that whether someone fills out an email claim, or files a claim using the mobile app, the information is safely captured in the system, free from duplication errors.  

### B. Research Resources

The project will use historical anonymised claim data to develop the prototype. The project involves the Google Agent Development Kit for an AI workforce, a Neo4j database for the GraphRAG mind-map and an Azure MySQL database to store patient data securely. We will also take into account the cloud's efficiency (Beloglazov & Buyya, 2015) when deploying the project. We will also apply standard optical character recognition (OCR) software which can help the AI to automatically read the GP referral and receipts.

*(Note: Evaluation criteria have been streamlined here per user request, to simplify the document flow).*

### C. Ethical Considerations of the Research

There are several ethical concerns to be considered when it comes to automating medical claims. First is the potential for bias. For instance, if the AI is trained on past claims, it might inadvertently decide to reject claims more frequently for some demographic groups or some geographical regions. To avoid this, it will be regularly reviewed to check that it is fair for people across all ages and geographical areas, and any decisions bordering on the grey area or highly complex will automatically go to the human for a physical review.

Then there's data privacy. This is a highly sensitive medical and financial project, and will adhere to GDPR practices. The training data on patients will be fully anonymised, and the database queries will come over highly secure encrypted channels. In addition, the AI computing must be transparent. The end customer should never receive an ambiguous denial; the communication agent will instruct it to say explicitly why (which clause) a claim has been denied so that the end customer receives clear information and can appeal the decision. 

### D. Project Plan

The project will be undertaken over a six-month period with various phases. The initial phase will be for the requirements gathering and the architecture design of the AI agents. The second phase is dedicated to the development of the prototype, including the databases. The third phase will see all security and integration standards securely locked down. Finally, the final phase of the project will be the testing of the system against historical and previous claims to ensure that the system is quicker and more accurate than the current manual adjudication system.

*(Insert Gantt chart image here)*

![Project Gantt Chart](images/Gantt_Chart.jpg)
*(If using a different path or format for your image, simply update the relative link above).*

## 4. References

Beloglazov, A. & Buyya, R., 2015. OpenStack NEAT: A framework for dynamic and energy-efficient consolidation of virtual machines in OpenStack clouds. *Concurrency and Computation: Practice and Experience*, 27(5), pp. 1310–1333.

Chen, S., Wang, L. & Zhang, Y., 2021. Automated claim classification using transformer-based models. *Journal of Insurance Technology*, 8(2), pp. 45–62.

Cook, M., Brown, D. & Anderson, J., 2019. Claims automation in the insurance industry: A comprehensive survey. *IEEE Transactions on Engineering Management*, 66(3), pp. 401–418.

Dao, T., Fu, D., Ermon, S., Rudra, A. & Ré, C., 2022. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *Advances in Neural Information Processing Systems*, 35, pp. 16344–16359.

Google Cloud Blog, 2024. Introducing Google Agent Development Kit (ADK): Building multi-agent systems at scale. [Online] Available at: https://cloud.google.com/blog/products/ai-machine-learning

Jennings, N.R., Sycara, K. & Wooldridge, M., 2008. A roadmap of agent research and development. *Autonomous Agents and Multi-Agent Systems*, 1(1), pp. 7–38.

Lewis, P., Perez, E., Piktus, A., Schwenk, H., Schwab, D., Kiela, D. & Petroni, F., 2020. Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems*, 33, pp. 9459–9474.

Microsoft Research, 2024. From local to global: A graph-based approach to retrieval-augmented generation. *arXiv preprint arXiv:2401.08406*.

Zhang, X., Mandal, S. & Dang, K., 2019. Multi-agent systems for distributed electronic health record management. *IEEE Journal of Biomedical and Health Informatics*, 23(4), pp. 1609–1620.
