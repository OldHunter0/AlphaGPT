import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Database Configuration
    DB_USER = os.getenv("DB_USER", "postgres")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "password")
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = os.getenv("DB_PORT", "5432")
    DB_NAME = os.getenv("DB_NAME", "crypto_quant")
    DB_DSN = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    
    # ===== Market Selection =====
    # Options: 'CRYPTO' or 'STOCK'
    MARKET_TYPE = os.getenv("MARKET_TYPE", "STOCK")
    
    # ===== Crypto Configuration =====
    CHAIN = "solana"
    TIMEFRAME = "1m"  # Also supports 15min
    MIN_LIQUIDITY_USD = 500000.0  
    MIN_FDV = 10000000.0            
    MAX_FDV = float('inf') 
    BIRDEYE_API_KEY = os.getenv("BIRDEYE_API_KEY", "")
    BIRDEYE_IS_PAID = False  # Deprecated
    USE_GECKOTERMINAL = True
    USE_DEXSCREENER = False
    
    # ===== A-Share Configuration =====
    ASHARE_INDEX_CODE = os.getenv("ASHARE_INDEX_CODE", "000300")  # CSI 300
    ASHARE_START_DATE = os.getenv("ASHARE_START_DATE", "20240101")
    ASHARE_END_DATE = os.getenv("ASHARE_END_DATE", "20260203")
    ASHARE_BACKTEST_START = os.getenv("ASHARE_BACKTEST_START", "20250101")
    
    # A-Share Fee Structure
    ASHARE_COMMISSION_RATE = 0.0000854  # 万0.854
    ASHARE_MIN_COMMISSION = 0.0  # 免五
    ASHARE_STAMP_TAX_RATE = 0.0005  # 0.05% (sell only)
    ASHARE_INITIAL_CAPITAL = 100000.0  # 10万初始资金
    
    # ===== General Settings =====
    CONCURRENCY = 20
    HISTORY_DAYS = 7