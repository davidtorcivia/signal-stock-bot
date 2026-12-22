"""
Smart symbol resolution for stock/crypto symbols.

Provides:
1. Alias table for common names (instant)
2. Yahoo Finance search fallback (network)
"""

import logging
import re
from typing import Optional, Tuple
import asyncio

from ..cache import TTLCache

logger = logging.getLogger(__name__)

# Every lower-case ticker outside the alias table costs a search, and people
# ask about the same few all day.
_SEARCH_CACHE: TTLCache = TTLCache(ttl_seconds=86400, max_size=500, name="symbol_search")

# Search results also hold options, currencies and Yahoo-only listings.
_QUOTABLE = {"EQUITY", "ETF", "CRYPTOCURRENCY", "INDEX", "FUTURE", "MUTUALFUND"}

# "^gspc", "gc=f", "brk.b", "btc-usd": already a symbol, so not worth a
# search. "coca-cola" and "t-mobile" are names.
_SYMBOL_SYNTAX = re.compile(r"[\^=]|[.\-][A-Za-z]{1,3}$")


# Common name → symbol mappings (instant lookup)
SYMBOL_ALIASES = {
    # Tech giants
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "facebook": "META",
    "netflix": "NFLX",
    "nvidia": "NVDA",
    "tesla": "TSLA",
    "intel": "INTC",
    "amd": "AMD",
    "salesforce": "CRM",
    "adobe": "ADBE",
    "oracle": "ORCL",
    "ibm": "IBM",
    "cisco": "CSCO",
    "uber": "UBER",
    "lyft": "LYFT",
    "airbnb": "ABNB",
    "spotify": "SPOT",
    "snap": "SNAP",
    "snapchat": "SNAP",
    "pinterest": "PINS",
    "zoom": "ZM",
    "dropbox": "DBX",
    "paypal": "PYPL",
    "square": "XYZ",
    "block": "XYZ",
    "shopify": "SHOP",
    "coinbase": "COIN",
    "robinhood": "HOOD",
    "palantir": "PLTR",
    "broadcom": "AVGO",
    "arm": "ARM",
    "supermicro": "SMCI",
    "gamestop": "GME",
    "gme": "GME",
    "amc": "AMC",
    "blackberry": "BB",
    
    # Finance
    "jpmorgan": "JPM",
    "chase": "JPM",
    "goldman": "GS",
    "morgan stanley": "MS",
    "bank of america": "BAC",
    "bofa": "BAC",
    "wells fargo": "WFC",
    "citi": "C",
    "citibank": "C",
    "visa": "V",
    "mastercard": "MA",
    "amex": "AXP",
    "american express": "AXP",
    "berkshire": "BRK-B",
    "blackrock": "BLK",
    
    # Retail / Consumer
    "walmart": "WMT",
    "target": "TGT",
    "costco": "COST",
    "home depot": "HD",
    "lowes": "LOW",
    "nike": "NKE",
    "starbucks": "SBUX",
    "mcdonalds": "MCD",
    "coca cola": "KO",
    "coke": "KO",
    "pepsi": "PEP",
    "disney": "DIS",
    
    # Auto
    "ford": "F",
    "gm": "GM",
    "general motors": "GM",
    "rivian": "RIVN",
    "lucid": "LCID",
    
    # Healthcare
    "johnson": "JNJ",
    "jnj": "JNJ",
    "pfizer": "PFE",
    "moderna": "MRNA",
    "merck": "MRK",
    "unitedhealth": "UNH",
    
    # Crypto
    "bitcoin": "BTC-USD",
    "btc": "BTC-USD",
    "ethereum": "ETH-USD",
    "eth": "ETH-USD",
    "solana": "SOL-USD",
    "sol": "SOL-USD",
    "cardano": "ADA-USD",
    "ada": "ADA-USD",
    "dogecoin": "DOGE-USD",
    "doge": "DOGE-USD",
    "xrp": "XRP-USD",
    "ripple": "XRP-USD",
    "polkadot": "DOT-USD",
    "dot": "DOT-USD",
    "avalanche": "AVAX-USD",
    "avax": "AVAX-USD",
    "chainlink": "LINK-USD",
    "link": "LINK-USD",
    "polygon": "MATIC-USD",
    "matic": "MATIC-USD",
    "litecoin": "LTC-USD",
    "ltc": "LTC-USD",
    "sui": "SUI-USD",
    "pepe": "PEPE-USD",
    "shiba": "SHIB-USD",
    "shib": "SHIB-USD",
    "bonk": "BONK-USD",
    
    # Commodities & Futures
    "gold": "GC=F",
    "silver": "SI=F",
    "oil": "CL=F",
    "crude": "CL=F",
    "crude oil": "CL=F",
    "wti": "CL=F",
    "brent": "BZ=F",
    "natural gas": "NG=F",
    "natgas": "NG=F",
    "gas": "NG=F",
    "copper": "HG=F",
    "platinum": "PL=F",
    "palladium": "PA=F",
    "corn": "ZC=F",
    "wheat": "ZW=F",
    "soybeans": "ZS=F",
    "coffee": "KC=F",
    "sugar": "SB=F",
    "cotton": "CT=F",
    
    # Bonds & Treasuries
    "bonds": "^TNX",
    "10 year": "^TNX",
    "10y": "^TNX",
    "tnotes": "^TNX",
    "t-notes": "^TNX",
    "treasury": "^TNX",
    "2 year": "2YY=F",
    "2y": "2YY=F",
    "30 year": "^TYX",
    "30y": "^TYX",
    "tlt": "TLT",
    
    # Indices & ETFs
    "spy": "SPY",
    "qqq": "QQQ",
    "dia": "DIA",
    "iwm": "IWM",
    "voo": "VOO",
    "vti": "VTI",
    "sp500": "^GSPC",
    "s&p": "^GSPC",
    "s&p 500": "^GSPC",
    "dow": "^DJI",
    "dow jones": "^DJI",
    "nasdaq": "^IXIC",
    "russell": "^RUT",
    "russell 2000": "^RUT",
    "vix": "^VIX",
    "volatility": "^VIX",
    "fear": "^VIX",
    
    # Currencies
    "euro": "EURUSD=X",
    "yen": "JPYUSD=X",
    "pound": "GBPUSD=X",
    "dollar": "DX-Y.NYB",
    "usd": "DX-Y.NYB",
    "dxy": "DX-Y.NYB",
}


# Applied even to upper-case input, which is otherwise taken as a literal
# ticker: BTC and ETH in capitals are small trust ETFs on Yahoo, and the index
# names don't quote at all without their prefix. Kept short on purpose, because
# GOLD, LINK, DOT and CORN are real tickers someone may mean.
_NEVER_LITERAL = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
    "XRP": "XRP-USD",
    "DOGE": "DOGE-USD",
    "VIX": "^VIX",
    "SPX": "^GSPC",
    "NDX": "^NDX",
    "DXY": "DX-Y.NYB",
}


def resolve_alias(query: str) -> Optional[str]:
    """
    Check if query matches a known alias.
    
    Returns:
        Symbol if found, None otherwise
    """
    query_lower = query.lower().strip()
    return SYMBOL_ALIASES.get(query_lower)


def join_names(words: list[str]) -> list[str]:
    """Rejoin known names that were split on spaces: 10 year, bank of america."""
    out = []
    i = 0
    while i < len(words):
        for size in (3, 2, 1):
            phrase = " ".join(words[i:i + size])
            if size == 1 or resolve_alias(phrase):
                break
        out.append(phrase)
        i += size
    return out


def resolve_offline(query: str) -> Optional[Tuple[str, Optional[str]]]:
    """
    Resolve without the network: literal upper-case tickers and known names.

    Returns:
        (symbol, resolved_name) as resolve_symbol does, or None if only a
        search could tell.
    """
    index_or_coin = _NEVER_LITERAL.get(query.strip().upper())
    if index_or_coin:
        return (index_or_coin, query.upper())

    # Already looks like a valid symbol (uppercase, short)
    if query.isupper() and len(query) <= 6 and query.isalpha():
        return (query, None)

    alias_match = resolve_alias(query)
    if alias_match:
        logger.debug(f"Resolved '{query}' → '{alias_match}' via alias")
        return (alias_match, query.title())
    return None


async def search_yahoo(query: str) -> Optional[Tuple[str, str]]:
    """
    Search Yahoo Finance for a symbol.
    
    Returns:
        (symbol, name) tuple if found, None otherwise
    """
    key = query.strip().lower()
    cached = _SEARCH_CACHE.get(key)
    if cached:
        return cached

    try:
        import yfinance as yf
        from ..executor import run_blocking

        def do_search():
            try:
                quotes = yf.Search(query, max_results=5, news_count=0, timeout=8).quotes
            except Exception as e:
                logger.warning(f"Yahoo search failed for '{query}': {e}")
                return None
            # A typed ticker beats a company whose name merely looks like it.
            match = next(
                (q for q in quotes if q.get("symbol") == query.upper()), None,
            ) or next(
                (q for q in quotes
                 if q.get("symbol") and q.get("quoteType") in _QUOTABLE), None,
            )
            if match is None:
                return None
            return (match["symbol"], match.get("shortname") or match.get("longname"))

        found = await run_blocking(do_search, timeout=10.0)
        if found:
            _SEARCH_CACHE.set(key, found)
        return found

    except ImportError:
        logger.warning("yfinance not installed, Yahoo search unavailable")
        return None
    except asyncio.TimeoutError:
        logger.warning(f"Yahoo search timed out for '{query}'")
        return None
    except Exception as e:
        logger.debug(f"Yahoo search error: {e}")
        return None


async def resolve_symbol(query: str) -> Tuple[str, Optional[str]]:
    """
    Resolve a query to a symbol using alias table + Yahoo fallback.
    
    Args:
        query: User input (e.g., "apple", "btc", "AAPL")
    
    Returns:
        (symbol, resolved_name) tuple. resolved_name is None if it was already a valid symbol.
    """
    known = resolve_offline(query)
    if known:
        return known

    if _SYMBOL_SYNTAX.search(query):
        return (query.upper(), None)

    # Fallback to Yahoo search
    yahoo_result = await search_yahoo(query)
    if yahoo_result:
        symbol, name = yahoo_result
        logger.debug(f"Resolved '{query}' → '{symbol}' ({name}) via Yahoo")
        return (symbol, name)
    
    # Return as-is if no match (let provider handle validation)
    return (query.upper(), None)


def is_valid_symbol_format(symbol: str) -> bool:
    """Check if string looks like a valid stock symbol."""
    if not symbol:
        return False
    # Allow 1-10 chars, letters, numbers, dash, dot (for BRK-B, BTC-USD)
    return bool(re.match(r'^[A-Z0-9\-\.]{1,10}$', symbol.upper()))
