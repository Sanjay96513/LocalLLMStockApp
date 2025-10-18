import os
import ollama
import motor.motor_asyncio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from loguru import logger
from datetime import datetime
import yfinance as yf
import pandas_ta as ta
import pandas as pd

# --- Configuration ---
MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017")
DB_NAME = "stock_advisor_db"
COLLECTION_NAME = "stock_advisor_logs"

# --- Pydantic Models ---
class StockRequest(BaseModel):
    symbol: str
    model: str = "qwen2.5-coder:7b"
    timeframe: str = "daily"

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Local LLM Stock Advisor",
    description="A secure, offline, structured quantitative analysis engine.",
)
templates = Jinja2Templates(directory="templates")

# --- Database Connection ---
client = motor.motor_asyncio.AsyncIOMotorClient(MONGO_URL)
db = client[DB_NAME]
advisor_collection = db[COLLECTION_NAME]

logger.add("logs/app.log", rotation="10 MB", level="INFO")

# --- Yahoo Finance Data Fetcher ---
def get_market_data(symbol: str):
    """Fetch real-time data from Yahoo Finance + compute indicators"""
    try:
        ticker = yf.Ticker(symbol)
        # Use a longer period to ensure indicators are calculated correctly
        hist = ticker.history(period="6mo", interval="1d")
        info = ticker.info

        if hist.empty:
            raise ValueError(f"No historical data for {symbol}, it may be delisted or an invalid ticker.")

        # Compute RSI & MACD
        hist['RSI'] = ta.rsi(hist['Close'], length=14)
        macd = ta.macd(hist['Close'])
        if macd is not None and not macd.empty:
            hist = hist.join(macd)
        else:
            # Handle cases where MACD can't be calculated
            hist['MACDh_12_26_9'] = None
            hist['MACDs_12_26_9'] = None


        latest = hist.iloc[-1]
        prev = hist.iloc[-2] if len(hist) > 1 else latest

        market_cap = info.get('marketCap')
        if market_cap is None:
            market_cap = 'N/A'
        elif market_cap >= 1e12:
            market_cap = f"{market_cap / 1e12:.1f}T"
        elif market_cap >= 1e9:
            market_cap = f"{market_cap / 1e9:.1f}B"
        elif market_cap >= 1e6:
            market_cap = f"{market_cap / 1e6:.1f}M"


        return {
            "price": round(latest['Close'], 2),
            "change_pct": round((latest['Close'] - prev['Close']) / prev['Close'] * 100, 2),
            "volume": int(latest['Volume']),
            "avg_volume": int(hist['Volume'].mean()),
            "rsi": round(latest['RSI'], 1) if pd.notna(latest['RSI']) else 'N/A',
            "macd_hist": round(latest['MACDh_12_26_9'], 2) if pd.notna(latest.get('MACDh_12_26_9')) else 'N/A',
            "macd_signal": round(latest['MACDs_12_26_9'], 2) if pd.notna(latest.get('MACDs_12_26_9')) else 'N/A',
            "fifty_two_week_high": round(info.get('fiftyTwoWeekHigh', 0), 2),
            "fifty_two_week_low": round(info.get('fiftyTwoWeekLow', 0), 2),
            "market_cap": market_cap,
            "sector": info.get('sector', 'N/A'),
            "last_updated": str(latest.name.date())
        }
    except Exception as e:
        logger.error(f"Yahoo Finance error for {symbol}: {e}")
        return None

# --- API Endpoints ---
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/stock-advisor")
async def stock_advisor(request: StockRequest):
    """
    Analyzes a stock using a local LLM with real-time market data context.
    """
    logger.info(f"Received stock analysis request for: {request.symbol}")

    # Fetch real market data
    market_data = get_market_data(request.symbol)
    if not market_data:
        logger.error(f"Could not fetch market data for {request.symbol}")
        raise HTTPException(status_code=404, detail=f"Could not fetch market data for {request.symbol}. Check the ticker.")

    # Build smart prompt with live data
    prompt_template = """
You are a senior quantitative strategist at a top-tier hedge fund.
Analyze **{symbol}** using the following real market data (as of {last_updated}):

- Current Price: ${price}
- Change: {change_pct}%
- Volume: {volume:,} (Avg: {avg_volume:,})
- 52W Range: ${fifty_two_week_low} – ${fifty_two_week_high}
- RSI(14): {rsi}
- MACD Histogram: {macd_hist}
- MACD Signal: {macd_signal}
- Market Cap: {market_cap}
- Sector: {sector}
{india_context}
Provide a professional, structured analysis using this exact format:

### Detailed Analysis
- **Trend**: ...
- **Structure**: ...
- **Momentum**: ...

### Observations
- ...

### Interpretation
- ...

### Key Insight
- ...

### Market Sentiment & Strategy
- **Bullish Signals**: ...
- **Bearish / Hedging Signals**: ...
- **Short Signals**: ...

### Interpretation: [Bullish Momentum | Bearish Pressure | Mixed Sentiment with Hedge Dominance]

### Trading Outlook
- [Bullish Breakout | Bearish Breakdown | Rangebound]

### Final Verdict
- ...

### Recommendation
- ...

### Actionable Advice
- **Aggressive Traders**: ...
- **Conservative Traders**: ...
- **Hedgers**: ...

Focus on risk-adjusted opportunities. If indicators are missing, state so. Do not hallucinate data.
"""
    india_context = "\nFor Indian stocks (.NS/.BO), consider FII/DII activity, RBI policy, and T+1 settlement." if '.NS' in request.symbol or '.BO' in request.symbol else ""

    prompt = prompt_template.format(
        symbol=request.symbol,
        **market_data,
        india_context=india_context
    )

    try:
        # Call Ollama
        response = ollama.generate(model=request.model, prompt=prompt, options={"temperature": 0.3})
        analysis = response["response"]
    except Exception as e:
        logger.error(f"Ollama generation failed: {e}")
        raise HTTPException(status_code=500, detail="LLM generation failed.")


    # Log EVERYTHING to MongoDB
    log_entry = {
        "symbol": request.symbol,
        "timeframe": request.timeframe,
        "model": request.model,
        "market_data": market_data,
        "prompt": prompt,
        "analysis": analysis,
        "timestamp": datetime.utcnow(),
        "source": "yahoo_finance"
    }
    await advisor_collection.insert_one(log_entry)
    logger.info(f"Successfully logged analysis for {request.symbol} to MongoDB.")

    return {"symbol": request.symbol, "analysis": analysis}

# To run the app:
# 1. Start MongoDB: mongod --dbpath ./data/db
# 2. Run this script with: uvicorn main:app --reload --port 8000