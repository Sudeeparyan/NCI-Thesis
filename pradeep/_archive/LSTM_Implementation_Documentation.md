# LSTM Implementation Documentation

## MarketInsight Stock Prediction System

---

## 1. What is LSTM?

LSTM stands for **Long Short-Term Memory**. It is a type of neural network that is very good at learning patterns from sequences of data over time.

Think of it like this: when you try to predict tomorrow's weather, you look at the weather from the past few days. LSTM works the same way - it looks at past stock prices to predict future prices.

### Why LSTM for Stock Prediction?

Stock prices follow patterns over time:
- Prices may go up for a few days, then come down
- Certain trends repeat weekly or monthly
- Past momentum often influences future movement

LSTM can remember these patterns because it has a special "memory cell" that decides:
1. **What to forget** from old information
2. **What to remember** from new information
3. **What to output** as the prediction

---

## 2. Implementation Overview

### Technology Used
- **Programming Language:** Python 3.10+
- **Deep Learning Framework:** PyTorch
- **Data Source:** Yahoo Finance (via yfinance library)

---

## 3. How the LSTM Model Works

### Step 1: Get Historical Data

First, we fetch past stock prices from Yahoo Finance. For example, we collect 2 years of daily closing prices for a stock like Apple (AAPL). This gives us approximately 500 trading days of price history.

### Step 2: Prepare the Data

**Scaling:** Stock prices can vary widely between companies (Apple might be around $250, while another stock might be $5). To make learning easier and more stable, we normalize all prices to a range between 0 and 1 using a technique called Min-Max Scaling.

**Creating Sequences:** We teach the model by showing it 60 consecutive days of prices and asking it to predict the price on day 61. This is called the "lookback window." We slide this window across all our historical data to create many training examples:
- Days 1-60 are used to predict Day 61
- Days 2-61 are used to predict Day 62
- Days 3-62 are used to predict Day 63
- And so on...

### Step 3: Split the Data

We split our data into two parts:
- **80% for Training:** The model learns patterns from this data
- **20% for Testing:** We use this unseen data to check if the model learned correctly

---

## 4. Neural Network Architecture

The LSTM model consists of multiple layers stacked on top of each other:

**Input Layer:** Receives 60 days of stock prices

**First LSTM Layer:** Contains 64 memory units that learn short-term patterns like daily and weekly trends. It includes 20% dropout to prevent overfitting.

**Second LSTM Layer:** Contains another 64 memory units that learn longer-term patterns like monthly trends. It also includes 20% dropout.

**Dense Layer:** A fully connected layer with 32 neurons that combines all the learned patterns together using ReLU activation.

**Output Layer:** Produces a single value - the predicted stock price.

### What Each Layer Does

| Layer | Purpose | Simple Explanation |
|-------|---------|-------------------|
| LSTM Layer 1 | Pattern detection | Finds short-term trends (days to weeks) |
| LSTM Layer 2 | Deeper patterns | Finds longer-term trends (weeks to months) |
| Dense Layer | Combine patterns | Mixes all learned patterns together |
| Output | Final prediction | Gives us the predicted price |

### What is Dropout?

Dropout randomly "turns off" 20% of neurons during training. This prevents the model from memorizing the training data too closely (overfitting) and helps it generalize better to new, unseen data.

---

## 5. Training Process

### How the Model Learns

1. **Forward Pass:** The model takes 60 days of prices as input and produces a predicted price
2. **Calculate Error:** We compare the prediction with the actual price using Mean Squared Error (MSE)
3. **Backward Pass:** The model adjusts its internal weights to reduce the error
4. **Repeat:** This process repeats for all training examples, multiple times (called epochs)

### Training Parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| Lookback | 60 days | How many past days the model considers |
| Batch Size | 32 | How many examples the model learns from at once |
| Learning Rate | 0.001 | How quickly the model adjusts (smaller = more careful) |
| Max Epochs | 50 | Maximum number of training cycles |
| Early Stopping | 5 epochs | Stop training if no improvement for 5 consecutive cycles |

### Early Stopping

If the model stops improving on the validation data for 5 consecutive epochs, training stops automatically. This mechanism:
- Saves computation time
- Prevents overfitting to training data
- Automatically keeps the best model weights found during training

---

## 6. Making Predictions

### Single-Day Prediction

The model takes the most recent 60 days of prices as input and outputs a single predicted price for the next day.

### Multi-Day Prediction (Recursive Method)

To predict multiple days into the future (for example, 7 days), we use a "sliding window" approach:

1. Use the last 60 actual prices to predict Day 1
2. Slide the window forward: drop the oldest day, add the predicted Day 1, then predict Day 2
3. Continue sliding: drop another old day, add predicted Day 2, then predict Day 3
4. Repeat until we have all 7 predictions

**Important Note:** Each prediction uses the previous prediction as input. Because of this, small errors can accumulate over time, which is why predictions further into the future tend to be less accurate than near-term predictions.

---

## 7. Evaluation Metrics

After training, we test the model on the 20% held-out data to measure how accurate it is. We use three standard metrics:

### RMSE (Root Mean Squared Error)

This measures the average prediction error in dollars. It penalizes large errors more heavily than small ones. A lower RMSE indicates better accuracy.

### MAE (Mean Absolute Error)

This is simply the average of all prediction errors in dollars, regardless of whether the prediction was too high or too low. It is easy to interpret - for example, an MAE of $7 means predictions are off by $7 on average.

### MAPE (Mean Absolute Percentage Error)

This expresses the error as a percentage of the actual price. This is useful for comparing accuracy across different stocks with different price ranges. For example, a MAPE of 2.77% means predictions are typically within 2.77% of the actual price.

### Typical Results

| Metric | Example Value | What It Means |
|--------|---------------|---------------|
| RMSE | $8.57 | Average error accounting for large deviations |
| MAE | $7.22 | Predictions miss by about $7 on average |
| MAPE | 2.77% | Predictions are about 2.77% off from actual prices |

---

## 8. Limitations of LSTM-Only Approach

The LSTM model has one major blind spot: **it only sees numbers, not the real world**.

### What LSTM Can See
- Historical price trends and patterns
- Price momentum (whether prices are rising or falling)
- Seasonal patterns that repeat over time
- Mean reversion (tendency of prices to return to average)

### What LSTM Cannot See
- Breaking news (wars, political changes, disasters)
- Earnings reports and financial surprises
- Government policy changes (interest rates, tariffs)
- Market sentiment and investor fear or optimism
- Global events (pandemics, conflicts, supply chain disruptions)

### Why This Matters

When a major event happens (like a war announcement or sudden policy change), historical patterns become temporarily irrelevant. The LSTM continues predicting based on old patterns and produces incorrect forecasts at exactly the moments when accuracy matters most.

**This is why our project combines LSTM with Gemini AI** - to create a hybrid system that can see both historical patterns AND current real-world events.

---

## 9. Conclusion

The LSTM implementation in this project:

1. **Uses 60 days** of historical prices as input to predict future prices
2. **Has 2 LSTM layers** with 64 memory units each for pattern recognition
3. **Trains until optimal** using early stopping to prevent overfitting
4. **Predicts recursively** for multi-day forecasts using a sliding window
5. **Achieves approximately 2-3% MAPE** on typical stock data

However, LSTM alone is not sufficient for accurate stock prediction because it cannot account for real-world events that impact stock prices. This fundamental limitation is addressed by our hybrid approach, which combines LSTM pattern recognition with Gemini AI's ability to analyze news and current events.

---

## References

1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735-1780.
2. PyTorch Documentation - LSTM Module
3. Yahoo Finance API via yfinance library
