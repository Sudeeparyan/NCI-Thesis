# Personal AI Assistant: Intent Classification and Response Generation
## National College of Ireland | H9MLAI: Machine Learning
**Student:** Mukesh

### Abstract
This project builds a banking-intent classification and response-routing assistant using the Banking77 dataset. The notebook converts short support messages into TF-IDF features, compares Logistic Regression, Random Forest, and a feed-forward neural network, and wraps the chosen classifier inside a small assistant class that returns a template response when the model is uncertain. The strongest baseline is the neural network, with an F1-score of 0.6803 and inference time of 0.0196 s per request, while Logistic Regression achieves the highest accuracy at 0.6776 with the fastest inference at 0.0073 s. Random Forest trains quickly but is weaker on the final test split. The final system is a credible prototype for intent routing, but not yet a generative conversational agent.

### 1. Introduction
The assignment asks for an end-to-end machine learning solution that combines data preparation, model comparison, runtime analysis, and clear reporting. This notebook addresses that requirement through a personal AI assistant for banking support. The task is practical: given a short user message such as a balance enquiry or a card request, infer the intent and return a helpful response.

The design choice is intentionally pragmatic. The problem is a high-cardinality text classification task, but the messages are short and highly structured. That makes sparse bag-of-words style representations useful as a baseline, especially when the report must also consider latency and reproducibility. The notebook therefore emphasizes a clear experimental ladder: linear model, tree ensemble, and neural network.

### 2. Related Work and Rationale
The project is informed by three broad ideas from prior work. First, TF-IDF remains a strong and interpretable representation for short text classification tasks, especially when the dataset is not large enough to justify a heavier architecture. Second, tree ensembles such as Random Forests are useful on sparse or tabular-like representations because they can model non-linear interactions without requiring feature scaling for the tree itself. Third, feed-forward neural networks remain a useful middle ground between simple linear baselines and more expensive transformer models.

The notebook deliberately stops short of a transformer baseline. That is a defensible choice for this assignment because the evaluation includes deployment-oriented concerns such as inference speed and simple reproducibility. A transformer would likely improve semantic understanding, but it would also raise the computational cost and reduce the clarity of the comparison. In that sense, the chosen model set is appropriate for a coursework report that prioritizes method comparison and implementation quality rather than pure leaderboard performance.

Key references that motivate the design are TF-IDF weighting for short text retrieval, the Random Forest paper, the classic backpropagation paper for neural networks, and scikit-learn as the implementation framework.

### 3. Dataset and Preprocessing
The notebook loads Banking77. If local CSV files are available in data/raw, it reuses them; otherwise, it downloads the dataset and stores local copies for reproducibility. The local filenames still use a legacy ATIS naming convention, but the actual dataset used by the code is Banking77. The final split contains 10,003 training samples, 3,080 test samples, and 77 intent classes.

The class distribution is broad, which is typical for a real customer support dataset. The texts are short, with a mean length of 11.95 words, a minimum of 2 words, and a maximum of 79 words. This matters because short, sparse inputs are often a good fit for TF-IDF and simple classifiers.

![Intent distribution in Banking77](figures/intent_distribution.png)

![Text length distribution](figures/text_length_distribution.png)

The preprocessing logic is compact and reproducible. The assistant loads the text, encodes the labels with LabelEncoder, and vectorizes the messages with TfidfVectorizer(max_features=200, ngram_range=(1, 2), stop_words='english'). For the neural network baseline, the sparse matrix is converted to a dense array and standardized with StandardScaler. That scaling step is necessary because the neural model works on numeric feature vectors rather than raw sparse text matrices.

### 4. Feature Engineering and Model Design
The feature design is the main modeling constraint in the notebook. With only 200 TF-IDF features, the system deliberately trades raw representational richness for speed and interpretability. That is a meaningful design choice: it keeps the experiment lightweight, but it also caps the potential accuracy ceiling. A larger vocabulary or character n-grams would probably improve results, but it would also increase dimensionality and training cost.

Three model families are compared.

Logistic Regression is the linear baseline. It is the simplest and most interpretable model in the set, and it provides an important lower-complexity benchmark.

Random Forest is the non-linear tree ensemble baseline. The implementation uses 100 trees, a maximum depth of 20, and a fixed random seed. The model is fast to train and easy to explain, but it is not the strongest performer in this text classification setting.

The Neural Network baseline is an MLP with hidden layers of 128, 64, and 32 units, early stopping, and a validation split of 0.2. This gives the model some capacity to learn non-linear boundaries without moving to a much heavier deep learning stack.

### 5. Evaluation Protocol
The evaluation uses weighted accuracy, precision, recall, and F1-score because the task has many intent classes and the assignment asks for balanced classification analysis rather than a single metric. The notebook also tracks training and inference time, which is important for deployment discussion. For a chatbot or routing assistant, latency can matter as much as raw accuracy.

| Model | Accuracy | Precision | Recall | F1-Score | Train Time (s) | Inference Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6776 | 0.7162 | 0.6776 | 0.6739 | 1.0492 | 0.0073 |
| Random Forest | 0.5961 | 0.7363 | 0.5961 | 0.6115 | 0.4531 | 0.3061 |
| Neural Network (MLP) | 0.6773 | 0.7231 | 0.6773 | 0.6803 | 13.5780 | 0.0196 |

![Model comparison](figures/model_performance_comparison.png)

The results show a clear trade-off. Logistic Regression is the best accuracy-per-latency option, the MLP gives the best F1-score, and Random Forest is the fastest to train but the weakest overall on this dataset. For the assistant, the MLP is the strongest production choice because it gives the best balance between quality and runtime.

### 6. Error Analysis and Assistant Behavior
The assistant wrapper converts the classifier into a routing layer. The flow is straightforward:

1. classify_intent vectorizes the user message and predicts the intent.
2. generate_response picks a response template from a small response library.
3. process_message returns the intent, confidence, response text, and timestamp.

The confidence threshold is set to 0.6. If the model is uncertain, the assistant appends a clarification prompt. That is useful from a support perspective because it avoids overconfident answers when the intent is ambiguous.

The demonstration input, “I want to check my account balance”, shows the full pipeline. The selected model routes the message and the response layer returns a support-style reply. The current design is therefore effective as an intent router, but still limited as a conversational assistant because the response component is template-based rather than generative.

![Assistant demo](figures/assistant_demo_output.png)

From an error-analysis perspective, the likely failure cases are semantically close banking intents such as balance enquiry, card activation, and account status questions. Those are hard to separate with only 200 TF-IDF features, especially when the response layer does not adapt the reply content to the predicted intent.

### 7. Discussion and Limitations
The project is strong as a coursework prototype, but it still has clear limitations.

The first limitation is feature richness. TF-IDF is fast and transparent, but it does not capture deeper semantics or context. That is why a transformer model would probably outperform the current approach if compute and time were less constrained.

The second limitation is response generation. The assistant does not generate dynamic intent-specific answers; it chooses from a small canned response set. This is fine for a prototype, but it is not enough for a production chatbot.

The third limitation is model scope. The notebook compares three classical or feed-forward approaches, but it does not include a modern transformer baseline. That omission is acceptable for the current assignment framing, but it should be acknowledged because the dataset is well suited to that extension.

The notebook does include early stopping and a validation split for the MLP, which helps control overfitting and makes the training process more transparent. In a future revision, the same setup could be extended with a saved learning-curve figure and a larger text feature space.

### 8. Conclusion and Future Work
This notebook meets the main goal of the assignment: it is a full pipeline from text loading to model comparison to an assistant wrapper. It is reproducible, it compares both classical and neural approaches, and it reports both performance and runtime. The main conclusion is that the MLP is the best balanced model, Logistic Regression is the fastest practical baseline, and Random Forest is not the best fit for this sparse text task.

For future work, the most useful extensions would be:

- increase TF-IDF coverage or use character n-grams
- add a transformer baseline for a stronger semantic comparison
- make the response layer intent-specific instead of template-based
- export the neural training dynamics as a learning curve figure
- calibrate confidence scores so fallback behavior is more reliable

### References
1. Banking77 dataset documentation on Hugging Face Datasets.
2. F. Pedregosa et al., Scikit-learn: Machine Learning in Python.
3. J. Breiman, Random Forests.
4. D. Rumelhart, G. Hinton, and R. Williams, Learning representations by back-propagating errors.
5. G. Salton and C. Buckley, Term-weighting approaches in automatic text retrieval.
6. J. Devlin et al., BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.
