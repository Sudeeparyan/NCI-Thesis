# Presentation Script — Personal AI Assistant
## 7-Minute Video Presentation | Mukesh Mukkara | x24226432

> **How to use this script:** Read each section aloud at a natural pace. Each slide's script is timed. Speak clearly and confidently. The total time is approximately 6 minutes 50 seconds.

---

## Slide 1: Title Slide (~30 seconds)

> "Hello, my name is Mukesh Mukkara, student number x24226432. Today I will present my machine learning project — a Personal AI Assistant that classifies user intents for banking customer support.
>
> The project uses the Banking77 dataset and compares three machine learning models — Logistic Regression, Random Forest, and a Neural Network — to find out which one works best for understanding what banking customers are asking."

---

## Slide 2: Problem & Motivation (~60 seconds)

> "So what is the problem? When a customer sends a message to a bank chatbot, the system needs to understand what the customer is asking — this is called intent classification. For example, if someone says 'check my balance,' the system must know this is about account balance, not about making a transfer.
>
> The Banking77 dataset has 77 different types of customer intents. The challenge is that many of these intents use very similar words. For example, 'check my balance' and 'my balance was not updated after a transfer' both contain the word 'balance' but mean completely different things.
>
> Most recent research uses very large models like BERT and GPT, which give over 93% accuracy. However, these models need a lot of computing power and are slow. There is a gap in the research — we don't have good comparisons of simpler, faster models that could actually be deployed in a real-time chatbot.
>
> My three research questions are: First, which model gives the best balance of accuracy and speed? Second, how does model complexity affect performance? And third, what are the limits of using TF-IDF features for this task?"

---

## Slide 3: Dataset & Preprocessing (~60 seconds)

> "I used the Banking77 dataset, which contains over 13,000 real customer service messages. There are 10,003 messages for training and 3,080 for testing, spread across 77 different intent categories.
>
> As you can see in the distribution chart, the classes follow what we call a long-tail pattern — some intents have up to 187 examples while others have only 35. The average message is about 12 words long, which means the texts are quite short.
>
> For preprocessing, I followed a standard NLP pipeline. First, I split the text into words — that's tokenisation. Then I converted everything to lowercase. I removed common English words like 'the' and 'is' — these are called stop words. Finally, I used TF-IDF vectorisation to convert the text into numbers that the models can understand. I limited TF-IDF to 200 features with both single words and pairs of words, called unigrams and bigrams.
>
> For the neural network specifically, I also applied StandardScaler to normalise the feature values, which helps the training process."

---

## Slide 4: Models Implemented (~60 seconds)

> "I implemented three models, each representing a different level of complexity.
>
> The first model is Logistic Regression — this is a simple linear model. It takes the 200 TF-IDF features and calculates the probability of each of the 77 intents using the softmax function. It is very fast to train — only about 6 seconds — and gives us a baseline to compare against.
>
> The second model is Random Forest with 100 decision trees and a maximum depth of 20. Random Forest is an ensemble method, meaning it combines many trees together. Each tree looks at a random subset of the data and features. This helps capture more complex patterns that a linear model might miss.
>
> The third model is a Multi-Layer Perceptron, which is a type of neural network. Its architecture is 200 inputs, then hidden layers of 128, 64, and 32 neurons, and finally 77 output classes. This funnelling design forces the network to learn compressed representations. I used ReLU activation, Adam optimiser, and early stopping with patience of 10 to prevent overfitting.
>
> All three models use the same 200-feature TF-IDF input, so the comparison is fair."

---

## Slide 5: Results & Evaluation (~60 seconds)

> "Now let me walk you through the results. Looking at the performance table:
>
> Logistic Regression achieved the highest accuracy at 84.58% with an F1-score of 0.845. It also had the fastest training time at only 5.84 seconds. This was a surprising finding — the simplest model performed the best.
>
> Random Forest came second with 82.53% accuracy and an F1-score of 0.825. It trained in about 7 seconds, which is similar to Logistic Regression.
>
> The Neural Network MLP came third with 76.62% accuracy and an F1-score of 0.767, but it took over 212 seconds to train — that is more than 35 times longer than Logistic Regression.
>
> The bar charts on the bottom show these differences visually. The key takeaway is that with only 200 TF-IDF features, the data is not complex enough for a neural network to show its advantage. Logistic Regression's linear decision boundaries are actually more effective for this particular feature space."

---

## Slide 6: Error Analysis & Learning Dynamics (~60 seconds)

> "Let me now discuss the error analysis. The MLP training loss curve on the left shows that the model converges very quickly — the loss drops from about 2.3 to below 0.1 within the first 5 training iterations. After iteration 12, the loss stabilises, which means early stopping is working correctly.
>
> On the right side, I have identified the main error patterns. The primary reason for misclassification is that similar intents share the same keywords. For example, 'check balance' and 'balance not updated after transfer' both contain the word 'balance' — with only 200 features, the model cannot tell them apart.
>
> Similarly, card-related intents like 'card arrival,' 'card not active,' and 'card linking' all share the keyword 'card.'
>
> The confusion matrices at the bottom confirm this — you can see strong diagonal lines, meaning most predictions are correct. But there are some off-diagonal dots where similar intents get confused. This is a fundamental limitation of TF-IDF, not the models themselves. Richer features or contextual embeddings would solve this."

---

## Slide 7: Assistant Demo (~50 seconds)

> "I also built a working prototype of the Personal AI Assistant. The pipeline works in 5 steps: First, the user types a message. Second, the system converts it into TF-IDF features. Third, the trained model classifies the intent. Fourth, the system checks the confidence score. And fifth, it generates a response.
>
> In the demo screenshot, you can see a test query: 'I want to check my account balance.' The system correctly detects the intent with 99.8% confidence and returns an appropriate response.
>
> An important design feature is the confidence threshold of 0.6. When the model is less than 60% sure about its prediction, instead of giving a potentially wrong answer, the assistant asks the user to clarify their question. This makes the system safer and more reliable in practice."

---

## Slide 8: Conclusions & Future Work (~70 seconds)

> "Let me summarise the key conclusions.
>
> First, Logistic Regression is the best model for this task — it has the highest accuracy at 84.58%, the best F1-score, and the fastest training time. This shows that for TF-IDF features, a simple linear model can be very effective.
>
> Second, Random Forest is competitive at 82.53% but doesn't offer any speed advantage over Logistic Regression.
>
> Third, the MLP neural network underperforms with only 76.62% accuracy. The 200-feature TF-IDF representation simply doesn't provide enough complexity for deep learning to add value.
>
> The main limitations are the restricted feature space, template-based responses, no transformer baseline comparison, and using a single train-test split instead of cross-validation.
>
> For future work, the most impactful improvement would be implementing a RAG pipeline — Retrieval Augmented Generation — which would replace template responses with actual AI-generated answers by retrieving relevant banking knowledge base articles. Fine-tuning BERT for intent classification would push accuracy above 93%. Expanding to 5,000 or more TF-IDF features would also significantly improve results. And implementing continuous learning from user feedback would help the system improve over time.
>
> This project delivers a complete, reproducible pipeline from data to a working assistant prototype. Thank you for your attention. I am happy to take any questions."

---

## Slide 9: References (~10 seconds)

> "These are the key references supporting this project. Thank you."

---

## Timing Summary

| Slide | Topic | Duration |
|-------|-------|----------|
| 1 | Title | ~30s |
| 2 | Problem & Motivation | ~60s |
| 3 | Dataset & Preprocessing | ~60s |
| 4 | Models Implemented | ~60s |
| 5 | Results & Evaluation | ~60s |
| 6 | Error Analysis & Learning | ~60s |
| 7 | Assistant Demo | ~50s |
| 8 | Conclusions & Future Work | ~70s |
| 9 | References | ~10s |
| **Total** | | **~6:50** |

---

## Tips for Recording

1. **Speak slowly and clearly** — don't rush
2. **Pause briefly** between slides to let the viewer read
3. **Point to figures** when referring to charts or results
4. **Keep eye contact** with the camera
5. **Practice 2-3 times** before recording to get the timing right
6. **Use screen recording** with your webcam in corner for a professional look
