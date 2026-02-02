import aiohttp
import asyncio
from datetime import datetime
from loguru import logger
from .base import DataProvider
from ..config import Config

class GeckoTerminalProvider(DataProvider):
    def __init__(self):
        self.base_url = "https://api.geckoterminal.com/api/v2"
        self.network = "solana"
        self.headers = {
            "Accept": "application/json;version=20230302"
        }
        # Public API limitation: 30 calls per minute
        # We use a semaphore to limit concurrency, acting as a simple rate limiter
        self.semaphore = asyncio.Semaphore(1) 
        self.rate_limit_delay = 2.0 # Wait 2s between calls to be safe

    async def _get(self, session, endpoint, params=None):
        url = f"{self.base_url}/{endpoint}"
        async with self.semaphore:
            try:
                async with session.get(url, headers=self.headers, params=params) as resp:
                    if resp.status == 200:
                        await asyncio.sleep(self.rate_limit_delay) 
                        return await resp.json()
                    elif resp.status == 429:
                        logger.warning("GeckoTerminal Rate Limit (429). Sleeping 10s...")
                        await asyncio.sleep(10)
                        return await self._get(session, endpoint, params)
                    else:
                        logger.error(f"Gecko API Error {resp.status}: {url}")
                        await asyncio.sleep(self.rate_limit_delay)
                        return None
            except Exception as e:
                logger.error(f"Gecko Request Exception: {e}")
                return None

    async def get_trending_tokens(self, limit=100):
        # 1. Get Trending Pools
        async with aiohttp.ClientSession() as session:
            data = await self._get(session, f"networks/{self.network}/trending_pools")
            if not data: return []
            
            pools = data.get('data', [])
            logger.info(f"Fetched {len(pools)} trending pools from GeckoTerminal.")
            
            # Extract unique token addresses
            unique_tokens = {}
            for p in pools:
                attr = p.get('attributes', {})
                base_token_id = p.get('relationships', {}).get('base_token', {}).get('data', {}).get('id', '').replace(f'{self.network}_', '')
                
                if not base_token_id: continue
                
                # Basic info from pool
                unique_tokens[base_token_id] = {
                    'address': base_token_id,
                    'symbol': attr.get('base_token_price_currency', 'UNK').upper(), # Not perfect, but usable
                    'name': attr.get('name', 'Unknown'),
                    'pool_address': p.get('id', '').replace(f'{self.network}_', ''),
                    'liquidity': float(attr.get('reserve_in_usd', 0) or 0),
                    'fdv': float(attr.get('fdv_usd', 0) or 0),
                    'decimals': 6 # Default
                }
            
            # 2. Enrich with Batch Token Info (Prices, etc) if needed
            # The trending pool endpoint already gives price/fdv, so we might skip batch fetch for now 
            # to save API calls.
            
            return list(unique_tokens.values())

    async def get_token_history(self, session, address, days=Config.HISTORY_DAYS):
        # GeckoTerminal needs Pool Address for OHLCV, not Token Address.
        # This is tricky. Ideally we pass pool_address. 
        # For now, we try to find the top pool for this token.
        
        # Helper to get pool address if we only have token address
        pool_address = await self._resolve_pool_address(session, address)
        if not pool_address:
            logger.warning(f"Could not find pool for token {address}")
            return []

        timeframe = "minute"
        aggregate = 1 # 1m
        if Config.TIMEFRAME == "15m":
            aggregate = 15
            
        endpoint = f"networks/{self.network}/pools/{pool_address}/ohlcv/{timeframe}"
        params = {
            "aggregate": str(aggregate),
            "limit": "1000" # Max allowed
        }
        
        data = await self._get(session, endpoint, params)
        if not data: return []
        
        ohlcv_list = data.get('data', {}).get('attributes', {}).get('ohlcv_list', [])
        
        formatted = []
        for item in ohlcv_list:
            # [timestamp, open, high, low, close, volume]
            ts, o, h, l, c, v = item
            formatted.append((
                datetime.fromtimestamp(ts),
                address, # Store under Token Address
                float(o), float(h), float(l), float(c), float(v),
                0.0, 0.0, 'geckoterminal'
            ))
            
        return formatted

    async def _resolve_pool_address(self, session, token_address):
        # Search for pools with this token
        endpoint = f"networks/{self.network}/tokens/{token_address}/pools"
        data = await self._get(session, endpoint)
        if not data: return None
        
        pools = data.get('data', [])
        if not pools: return None
        
        # Sort by liquidity (reserve_in_usd)
        sorted_pools = sorted(pools, key=lambda x: float(x['attributes'].get('reserve_in_usd') or 0), reverse=True)
        return sorted_pools[0]['id'].replace(f'{self.network}_', '')
