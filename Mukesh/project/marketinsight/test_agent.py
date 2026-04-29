#!/usr/bin/env python
"""Quick test to verify agent loads correctly."""

import sys
sys.path.insert(0, '.')

try:
    from market_agent_adk.agent import (
        agent, 
        get_stock_data, 
        get_price_history, 
        get_market_sentiment
    )
    print("✅ All imports successful")
    print(f"✅ Agent name: {agent.name}")
    print(f"✅ Agent model: {agent.model}")
    print(f"✅ Description: {agent.description[:80]}...")
    print(f"✅ Available tools: {len(agent.tools)}")
    print(f"✅ Tools: {[t.__name__ for t in agent.tools]}")
    
    print("\n" + "="*60)
    print("AGENT READY FOR DEPLOYMENT")
    print("="*60)
    
except Exception as e:
    print(f"❌ Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
