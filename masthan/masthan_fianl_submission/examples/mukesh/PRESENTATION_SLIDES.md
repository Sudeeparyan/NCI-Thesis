# Personal AI Assistant: Intent Classification and Response Generation
## Presentation Slides & Script (7-Minute Video)

**Student:** Mukesh Mukkara | **ID:** x24226432  
**Course:** H9MLAI: Machine Learning | **Programme:** MSc in Artificial Intelligence  
**Institution:** National College of Ireland

---

## Slide 1: Title Slide

### Content
- **Title:** Personal AI Assistant: Intent Classification and Response Generation  
- **Student:** Mukesh Mukkara (x24226432)  
- **Course:** H9MLAI: Machine Learning  
- **Institution:** National College of Ireland  
- **Date:** April 2026

### Script (~30 seconds)
> "Good day, my name is Mukesh Mukkara, student number x24226432. Today I will present my machine learning project: a Personal AI Assistant that classifies user intents for chatbot response generation. This project uses the Banking77 dataset and compares three machine learning approaches—Logistic Regression, Random Forest, and a Neural Network—to determine which model best balances accuracy and inference latency for real-time customer support applications."

---

## Slide 2: Problem & Motivation

### Content
- **Problem:** Personal AI assistants need to understand *what* the user is asking before they can respond
- **Challenge:** Banking queries have 77 fine-grained intents with significant semantic overlap
- **Research Gap:** Most recent work focuses on large transformer models (BERT, GPT), but limited comparison exists for lightweight deployable models
- **Research Questions:**
  - RQ1: Which model achieves the best accuracy–latency balance?
  - RQ2: How does model complexity affect high-cardinality classification?
  - RQ3: What are the practical limits of TF-IDF for banking intents?

### Script (~60 seconds)
> "Personal AI assistants are increasingly critical in banking and customer service. The core challenge is intent recognition—understanding what the user is asking from 77 possible categories. For example, distinguishing between 'check my balance' and 'my balance wasn't updated after a transfer' requires understanding subtle differences. My research addresses a gap in the literature: most recent work focuses on heavyweight transformer models like BERT, which achieve over 93% accuracy but require significant compute resources. There is limited practical comparison of traditional ML versus simpler neural networks for deployment scenarios where inference latency matters. My primary research question is: which model achieves the best balance of classification accuracy and response speed?"

---

## Slide 3: Dataset & Preprocessing

### Content
- **Dataset:** Banking77 (Casanueva et al., 2020) — Real customer service messages
- **Statistics:**
  - Training: 10,003 samples | Test: 3,080 samples
  - 77 intent classes
  - Average text length: ~12 words
  - Most common intent: 187 samples | Least common: 35 samples
- **Feature Engineering:**
  - TF-IDF Vectorisation: 200 features, unigrams + bigrams, English stop-word removal
  - StandardScaler applied for Neural Network input
- **Include Figures:**
  - `results/figures/intent_distribution.png`
  - `results/figures/text_length_distribution.png`

### Script (~60 seconds)
> "I used the Banking77 dataset, which contains over 13,000 real customer service messages across 77 intent categories. As shown in the distribution chart, the classes follow a long-tail distribution with the most common intent having 187 samples and the least having 35. The average message length is about 12 words. For feature engineering, I used TF-IDF vectorisation limited to 200 features with unigram and bigram combinations. This is a deliberate design constraint—it keeps the experiment lightweight and reproducible, though it does cap the accuracy ceiling. For the neural network, I additionally applied StandardScaler to normalise the feature values, which is important for gradient-based optimisation."

---

## Slide 4: Models Implemented

### Content
- **Model 1 — Logistic Regression (Linear Baseline)**
  - Softmax classification over 77 classes
  - Fast training (~1s) and inference (~7ms)
  - Interpretable: shows which words matter per intent
  
- **Model 2 — Random Forest (Ensemble Method)**
  - 100 trees, max_depth=20
  - Captures non-linear feature interactions via bagging
  - Fast training (~0.45s) but slower inference (~306ms)

- **Model 3 — Neural Network MLP (Deep Learning)**
  - Architecture: 200→128→64→32→77
  - ReLU activation, Adam optimiser, early stopping (patience=10)
  - Validation split: 0.2 to prevent overfitting
  - Best F1-score, moderate inference (~20ms)

- **Methodology:** CRISP-DM framework applied across all stages

### Script (~60 seconds)
> "I implemented three models representing different complexity levels, following the CRISP-DM methodology. Logistic Regression serves as the fast, interpretable linear baseline using softmax classification. Random Forest with 100 trees and maximum depth of 20 provides a non-linear ensemble approach. The Neural Network is a Multi-Layer Perceptron with three hidden layers—128, 64, and 32 neurons—using ReLU activation, Adam optimiser, and early stopping with patience of 10 to prevent overfitting. This funnelling architecture forces the model to learn compressed representations of the 200 input features. The key design choice across all models is the shared 200-feature TF-IDF representation, ensuring a fair comparison."

---

## Slide 5: Results & Evaluation

### Content
- **Performance Comparison Table:**

| Model | Accuracy | Precision | Recall | F1-Score | Train Time | Inference Time |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.6776 | 0.7162 | 0.6776 | 0.6739 | 1.05s | 0.007s |
| Random Forest | 0.5961 | 0.7363 | 0.5961 | 0.6115 | 0.45s | 0.306s |
| Neural Network (MLP) | 0.6773 | 0.7231 | 0.6773 | **0.6803** | 13.58s | 0.020s |

- **Key Findings:**
  - MLP achieves best F1-score (0.6803) — best per-class balance
  - Logistic Regression: fastest inference (7ms), nearly identical accuracy
  - Random Forest: weakest on sparse text data (59.6%), consistent with literature
- **Include Figures:**
  - `results/figures/model_performance_comparison.png`
  - `results/figures/mlp_learning_curve.png`

### Script (~60 seconds)
> "The results reveal clear trade-offs. The Neural Network MLP achieved the best F1-score of 0.6803, indicating the best per-class classification balance across all 77 intents. Logistic Regression achieved nearly identical accuracy at 0.6776 but with the fastest inference time of just 7 milliseconds—three times faster than the MLP. Random Forest was the weakest performer at 59.6% accuracy, which is consistent with published findings that tree-based methods underperform on high-dimensional sparse text features. The MLP learning curve shows rapid convergence within the first 5 iterations, with loss dropping from 2.3 to below 0.1, confirming that early stopping effectively prevents unnecessary training."

---

## Slide 6: Error Analysis & Assistant Demo

### Content
- **Confusion Matrix Findings:**
  - Strong diagonal dominance across all models
  - Misclassifications concentrated on semantically similar intents
  - MLP produces sharper diagonal than Random Forest
  
- **Common Error Patterns:**
  - Balance intents confused: "check_balance" vs "balance_not_updated_after_transfer"
  - Card intents confused: "card_arrival" vs "card_not_active" vs "card_linking"
  - Transfer intents: "top_up_failed" vs "failed_transfer"
  
- **PersonalAIAssistant Demo:**
  - Input: "I want to check my account balance"
  - System classifies intent → generates template response
  - Confidence threshold: 0.6 → below threshold triggers clarification prompt
  
- **Include Figures:**
  - `results/figures/confusion_matrices.png`
  - `results/figures/assistant_demo_output.png`

### Script (~60 seconds)
> "The confusion matrices show that all three models have strong diagonal dominance, meaning most predictions are correct. However, the key failure mode is between semantically similar banking intents. For example, 'check balance' gets confused with 'balance not updated after bank transfer' because both share keywords like 'balance' and 'account'—with only 200 TF-IDF features, the model cannot capture the contextual difference. Similarly, card-related intents like 'card arrival,' 'card not active,' and 'card linking' share common vocabulary. I wrapped the best model into a PersonalAIAssistant class that classifies user intent and generates a template response. When confidence drops below 0.6, the system asks for clarification rather than giving a potentially wrong answer. The demo shows a successful classification of 'I want to check my account balance'."

---

## Slide 7: Limitations, Conclusions & Future Work

### Content
- **Key Limitations:**
  - TF-IDF capped at 200 features limits semantic discrimination
  - Template-based responses lack personalisation
  - No transformer baseline for ceiling comparison
  - Single train/test split (no cross-validation)

- **Conclusions:**
  - MLP = best balanced model for production (highest F1)
  - Logistic Regression = best for ultra-low latency (7ms inference)
  - Random Forest = not suited for sparse text classification
  - Complete end-to-end pipeline: data → models → assistant prototype

- **Future Improvements:**
  - 🔹 **RAG (Retrieval-Augmented Generation):** Replace templates with an LLM-powered response layer that retrieves relevant banking knowledge base articles and generates contextual, personalised answers
  - 🔹 **LLM-Based Intent Classification:** Fine-tune BERT/GPT for 93%+ accuracy using contextual embeddings
  - 🔹 **Expanded Features:** Increase to 5,000+ TF-IDF features or use Sentence-BERT embeddings
  - 🔹 **Continuous Learning:** Online learning loop where the assistant improves from user feedback
  - 🔹 **Entity Extraction:** Extract account numbers, dates, transaction types for dynamic responses

### Script (~70 seconds)
> "In conclusion, this project delivers a complete end-to-end pipeline from text preprocessing to a working assistant prototype. The MLP provides the best balance of quality and runtime with the highest F1-score, while Logistic Regression offers the fastest practical baseline. The main limitation is the restricted TF-IDF feature space, which caps accuracy at around 68%. 

> For future work, the most impactful improvement would be implementing Retrieval-Augmented Generation, or RAG. Instead of template responses, a RAG pipeline would retrieve relevant banking knowledge base articles and feed them to a large language model like GPT to generate contextual, personalised answers. This transforms the assistant from a simple router into a genuine conversational agent. Additionally, fine-tuning a pre-trained model like BERT for intent classification would push accuracy above 93% based on published benchmarks. Expanding the feature space and implementing continuous learning from user feedback would further bridge the gap between this coursework prototype and a production-grade AI assistant. Thank you."

---

## Slide 8: References

### Content
[1] I. Casanueva et al., "Efficient intent detection with dual sentence encoders," *NLP4ConvAI Workshop*, 2020.  
[2] R. Wirth and J. Hipe, "CRISP-DM: Towards a standard process model for data mining," *PAKDD*, 2000.  
[3] C. E. Hemphill et al., "The ATIS spoken language systems pilot corpus," *DARPA Workshop*, 1990.  
[4] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *IPM*, 1988.  
[5] L. Breiman, "Random forests," *Machine Learning*, vol. 45, 2001.  
[6] D. E. Rumelhart et al., "Learning representations by back-propagating errors," *Nature*, 1986.  
[7] J. Devlin et al., "BERT: Pre-training of deep bidirectional transformers," *NAACL-HLT*, 2019.  
[8] P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," *NeurIPS*, 2020.  
[9] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, 2011.  
[10] T. Joachims, "Text categorization with support vector machines," *ECML*, 1998.

### Script (~10 seconds)
> "These are the key references supporting this project. Thank you for your attention. I'm happy to take any questions."

---

## Presentation Timing Summary

| Slide | Topic | Duration |
|---|---|---|
| 1 | Title | ~30s |
| 2 | Problem & Motivation | ~60s |
| 3 | Dataset & Preprocessing | ~60s |
| 4 | Models Implemented | ~60s |
| 5 | Results & Evaluation | ~60s |
| 6 | Error Analysis & Demo | ~60s |
| 7 | Conclusions & Future Work | ~70s |
| 8 | References | ~10s |
| **Total** | | **~6:50** |

---

## Figures to Include in Slides

All figures are generated by the notebook and saved in `results/figures/`:

1. **Slide 3:** `intent_distribution.png`, `text_length_distribution.png`
2. **Slide 5:** `model_performance_comparison.png`, `mlp_learning_curve.png`
3. **Slide 6:** `confusion_matrices.png`, `assistant_demo_output.png`
