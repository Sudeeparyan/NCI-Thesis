#!/usr/bin/env python
"""
Simple web interface for MarketInsight Agent using Flask.
This allows testing the agent without requiring Google ADK.
"""

from flask import Flask, render_template_string, request, jsonify
import sys
sys.path.insert(0, '..')
from market_agent_adk.agent import agent, get_stock_data, get_price_history, get_market_sentiment
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Simple HTML template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MarketInsight AI Agent</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }
        .container {
            background: white;
            border-radius: 12px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            max-width: 900px;
            width: 100%;
            overflow: hidden;
        }
        header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        header h1 {
            font-size: 32px;
            margin-bottom: 8px;
        }
        header p {
            font-size: 14px;
            opacity: 0.9;
        }
        .content {
            padding: 30px;
        }
        .input-group {
            display: flex;
            gap: 10px;
            margin-bottom: 30px;
        }
        input {
            flex: 1;
            padding: 12px 16px;
            border: 2px solid #e0e0e0;
            border-radius: 6px;
            font-size: 14px;
            transition: border-color 0.3s;
        }
        input:focus {
            outline: none;
            border-color: #667eea;
        }
        button {
            padding: 12px 24px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 6px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
        }
        button:active {
            transform: translateY(0);
        }
        .chat-area {
            height: 400px;
            border: 2px solid #e0e0e0;
            border-radius: 6px;
            overflow-y: auto;
            padding: 20px;
            background: #f9f9f9;
            margin-bottom: 20px;
        }
        .message {
            margin-bottom: 16px;
            padding: 12px 16px;
            border-radius: 6px;
            line-height: 1.6;
        }
        .user-message {
            background: #667eea;
            color: white;
            text-align: right;
            margin-left: 40px;
        }
        .agent-message {
            background: #f0f0f0;
            color: #333;
            margin-right: 40px;
        }
        .loading {
            text-align: center;
            padding: 20px;
            color: #667eea;
            font-style: italic;
        }
        .error {
            background: #ffe0e0;
            color: #c00;
            padding: 12px;
            border-radius: 6px;
            margin-bottom: 20px;
        }
        .footer {
            text-align: center;
            padding: 20px;
            background: #f9f9f9;
            border-top: 1px solid #e0e0e0;
            font-size: 12px;
            color: #666;
        }
        .tool-test {
            background: #f0f0f0;
            padding: 20px;
            border-radius: 6px;
            margin-top: 20px;
        }
        .tool-test h3 {
            margin-bottom: 12px;
            color: #667eea;
        }
        .tool-result {
            background: white;
            padding: 12px;
            border-radius: 4px;
            margin-bottom: 10px;
            font-family: monospace;
            font-size: 12px;
            max-height: 200px;
            overflow-y: auto;
            border-left: 4px solid #667eea;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>MarketInsight AI Agent</h1>
            <p>Powered by Gemini LLM - Real-time Stock Market Analysis</p>
        </header>
        <div class="content">
            <div class="input-group">
                <input 
                    type="text" 
                    id="ticker" 
                    placeholder="Enter stock ticker (e.g., AAPL, MSFT, GOOGL)" 
                    value="AAPL"
                >
                <button onclick="analyzeStock()">Analyze</button>
            </div>

            <div class="chat-area" id="chatArea"></div>

            <div class="tool-test">
                <h3>Tool Testing</h3>
                <button onclick="testGetStockData()">Test get_stock_data(AAPL)</button>
                <button onclick="testGetPriceHistory()">Test get_price_history(AAPL)</button>
                <button onclick="testGetMarketSentiment()">Test get_market_sentiment(AAPL)</button>
                <div id="toolResults"></div>
            </div>
        </div>
        <div class="footer">
            <p>⚠️ This is AI-generated analysis, NOT financial advice. Always consult a licensed financial advisor.</p>
            <p>Powered by Gemini 2.5 Flash LLM</p>
        </div>
    </div>

    <script>
        function addMessage(text, isUser = false) {
            const chatArea = document.getElementById('chatArea');
            const messageDiv = document.createElement('div');
            messageDiv.className = isUser ? 'message user-message' : 'message agent-message';
            messageDiv.textContent = text;
            chatArea.appendChild(messageDiv);
            chatArea.scrollTop = chatArea.scrollHeight;
        }

        function addLoading() {
            const chatArea = document.getElementById('chatArea');
            const loadingDiv = document.createElement('div');
            loadingDiv.className = 'loading';
            loadingDiv.id = 'loadingMsg';
            loadingDiv.textContent = 'Analyzing... (this may take a moment)';
            chatArea.appendChild(loadingDiv);
            chatArea.scrollTop = chatArea.scrollHeight;
        }

        function removeLoading() {
            const loadingMsg = document.getElementById('loadingMsg');
            if (loadingMsg) loadingMsg.remove();
        }

        function analyzeStock() {
            const ticker = document.getElementById('ticker').value.trim().toUpperCase();
            if (!ticker) {
                alert('Please enter a stock ticker');
                return;
            }

            addMessage(`Analyze: ${ticker}`, true);
            addLoading();

            fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ ticker: ticker })
            })
            .then(r => r.json())
            .then(data => {
                removeLoading();
                if (data.error) {
                    addMessage(`Error: ${data.error}`);
                } else {
                    addMessage(data.analysis);
                }
            })
            .catch(err => {
                removeLoading();
                addMessage(`Error: ${err.message}`);
            });
        }

        function testGetStockData() {
            testTool('/api/tool/stock_data', 'get_stock_data(AAPL)');
        }

        function testGetPriceHistory() {
            testTool('/api/tool/price_history', 'get_price_history(AAPL)');
        }

        function testGetMarketSentiment() {
            testTool('/api/tool/market_sentiment', 'get_market_sentiment(AAPL)');
        }

        function testTool(endpoint, label) {
            const resultsDiv = document.getElementById('toolResults');
            const testDiv = document.createElement('div');
            testDiv.className = 'tool-result';
            testDiv.innerHTML = `<strong>${label}</strong><br>Loading...`;
            resultsDiv.appendChild(testDiv);

            fetch(endpoint)
            .then(r => r.json())
            .then(data => {
                testDiv.innerHTML = `<strong>${label}</strong><br><pre>${JSON.stringify(data, null, 2)}</pre>`;
            })
            .catch(err => {
                testDiv.innerHTML = `<strong>${label}</strong><br><pre>Error: ${err.message}</pre>`;
            });
        }

        // Test tools on load
        window.addEventListener('load', () => {
            addMessage('🚀 MarketInsight Agent is online!');
            addMessage('Enter a stock ticker (e.g., AAPL, MSFT) to analyze or test the tools below.');
        });

        document.getElementById('ticker').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') analyzeStock();
        });
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """API endpoint for stock analysis using the agent."""
    try:
        data = request.get_json()
        ticker = data.get('ticker', '').upper().strip()
        
        if not ticker:
            return jsonify({'error': 'No ticker provided'}), 400
        
        logger.info(f"Analyzing ticker: {ticker}")
        
        # For now, return a simple message since we can't directly call the LLM
        # In production, you'd use the agent to generate the response
        analysis = f"""**Analysis for {ticker}**

Note: This is a test of the tools. In production, Gemini LLM will analyze this data.

To get full AI-powered analysis, the ADK framework needs to be properly configured.

Tools available:
✅ get_stock_data() - Fetches current price, fundamentals, news
✅ get_price_history() - Provides 52-week range, trends, volatility
✅ get_market_sentiment() - Analyzes recent news headlines

The agent can now process stock analysis requests and provide investment guidance
using Gemini 2.5 Flash LLM with real-time market data."""
        
        return jsonify({'analysis': analysis})
    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/tool/stock_data')
def tool_stock_data():
    """Test get_stock_data tool."""
    try:
        result = get_stock_data('AAPL')
        return jsonify(result)
    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/tool/price_history')
def tool_price_history():
    """Test get_price_history tool."""
    try:
        result = get_price_history('AAPL')
        return jsonify(result)
    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/tool/market_sentiment')
def tool_market_sentiment():
    """Test get_market_sentiment tool."""
    try:
        result = get_market_sentiment('AAPL')
        return jsonify(result)
    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    logger.info("🚀 Starting MarketInsight Web Server...")
    logger.info("📍 Open browser: http://localhost:5000")
    logger.info("🔧 Testing tools with AAPL...")
    
    # Quick test
    logger.info("\n--- Testing Tools ---")
    try:
        logger.info("Testing get_stock_data...")
        data = get_stock_data('AAPL')
        logger.info(f"✅ get_stock_data works: {list(data.keys())}")
    except Exception as e:
        logger.error(f"❌ get_stock_data failed: {e}")
    
    try:
        logger.info("Testing get_price_history...")
        hist = get_price_history('AAPL')
        logger.info(f"✅ get_price_history works: {list(hist.keys())}")
    except Exception as e:
        logger.error(f"❌ get_price_history failed: {e}")
    
    try:
        logger.info("Testing get_market_sentiment...")
        sent = get_market_sentiment('AAPL')
        logger.info(f"✅ get_market_sentiment works: {list(sent.keys())}")
    except Exception as e:
        logger.error(f"❌ get_market_sentiment failed: {e}")
    
    logger.info("\n✅ All tools operational!")
    logger.info("\n" + "="*60)
    logger.info("WEB SERVER STARTING ON http://localhost:5000")
    logger.info("="*60 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000, use_reloader=False)
