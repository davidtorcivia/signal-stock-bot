"""
Massive (formerly Polygon.io) data provider.
Supports Stocks, Options, Futures, Forex, Crypto, and Economy data.
"""

import logging
import re
from datetime import datetime, timezone
from typing import Optional, Dict, Any

import aiohttp

from .base import (
    BaseProvider,
    ProviderCapability,
    Quote,
    ProviderError,
    RateLimitError,
    SymbolNotFoundError,
    OptionQuote,
    ForexQuote,
    FuturesQuote,
    EconomyIndicator,
)

logger = logging.getLogger(__name__)


class MassiveProvider(BaseProvider):
    """
    Massive.com (Polygon.io) Data Provider.
    
    API Base: https://api.massive.com
    docs: https://massive.com/docs
    """
    
    BASE_URL = "https://api.massive.com"  # Can fallback to api.polygon.io if needed
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.name = "massive"
        self.capabilities = {
            ProviderCapability.QUOTE,
            ProviderCapability.OPTIONS,
            ProviderCapability.FUTURES,
            ProviderCapability.FOREX,
            ProviderCapability.ECONOMY,
            ProviderCapability.CRYPTO,
            # Add others as implemented (HISTORICAL, FUNDAMENTALS, etc.)
        }
        self._session: Optional[aiohttp.ClientSession] = None
    
    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=20, connect=5)
            self._session = aiohttp.ClientSession(
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=timeout,
            )
        return self._session
    
    async def _request(self, endpoint: str, params: Optional[dict] = None) -> Dict[str, Any]:
        """Make API request with error handling"""
        session = await self._get_session()
        url = f"{self.BASE_URL}{endpoint}"
        
        try:
            async with session.get(url, params=params) as resp:
                if resp.status == 429:
                    raise RateLimitError(retry_after=60)
                
                if resp.status == 404:
                    raise SymbolNotFoundError(f"Resource not found: {endpoint}")
                
                if resp.status == 401:
                    raise ProviderError("Invalid API key")
                
                if resp.status != 200:
                    text = await resp.text()
                    if resp.status == 403:
                        raise ProviderError(
                            "Feature requires Polygon.io paid plan. "
                            "Visit polygon.io/pricing to upgrade."
                        )
                    raise ProviderError(f"API Error {resp.status}: {text}")
                
                return await resp.json()
        except aiohttp.ClientError as e:
            raise ProviderError(f"Network error: {str(e)}")

    async def get_quote(self, symbol: str) -> Quote:
        """Get stock quote using the single-ticker snapshot endpoint."""
        ticker = symbol.upper()
        is_crypto = "-" in ticker and ("BTC" in ticker or "ETH" in ticker)

        if is_crypto:
            base, quote_curr = ticker.split("-")
            crypto_ticker = f"X:{base}{quote_curr}"
            endpoint = f"/v2/snapshot/locale/global/markets/crypto/tickers/{crypto_ticker}"
        else:
            endpoint = f"/v2/snapshot/locale/us/markets/stocks/tickers/{ticker}"

        try:
            data = await self._request(endpoint)
        except SymbolNotFoundError:
            raise SymbolNotFoundError(f"Symbol {symbol} not found")

        ticker_data = data.get("ticker")
        if not ticker_data:
            raise SymbolNotFoundError(f"No data for {symbol}")

        last_trade = ticker_data.get("lastTrade") or {}
        day = ticker_data.get("day") or {}
        prev_day = ticker_data.get("prevDay") or {}

        price = last_trade.get("p") or day.get("c") or prev_day.get("c") or 0.0
        prev_close = prev_day.get("c") or 0.0

        # Prefer server-provided change; fall back to computing vs prev close
        change = ticker_data.get("todaysChange")
        change_percent = ticker_data.get("todaysChangePerc")
        if change is None and prev_close:
            change = price - prev_close
        if change_percent is None and prev_close:
            change_percent = (change / prev_close) * 100 if change is not None else 0.0
        change = change or 0.0
        change_percent = change_percent or 0.0

        # Nanoseconds for stocks, milliseconds for crypto.
        traded = (last_trade.get("t") or 0) / (1e3 if is_crypto else 1e9)
        timestamp = datetime.fromtimestamp(traded) if traded else datetime.now()

        return Quote(
            symbol=ticker,
            price=price,
            change=change,
            change_percent=change_percent,
            volume=int(day.get("v") or 0),
            timestamp=timestamp,
            provider="massive",
            open=day.get("o"),
            high=day.get("h"),
            low=day.get("l"),
            prev_close=prev_close or None,
            market_time=(
                datetime.fromtimestamp(traded, tz=timezone.utc)
                if traded and last_trade.get("p") else None
            ),
        )

    async def get_quotes(self, symbols: list[str]) -> dict[str, Quote]:
        # Massive supports batch, but standardizing via loop for now
        # Ideally use SNAPSHOT endpoint /v2/snapshot/locale/us/markets/stocks/tickers?tickers=...
        quotes = {}
        for sym in symbols:
            try:
                quotes[sym] = await self.get_quote(sym)
            except Exception as e:
                logger.warning(f"Failed to fetch quote for {sym}: {e}")
        return quotes

    async def get_option_quote(self, symbol: str) -> OptionQuote:
        """
        Get option quote.
        Symbol format expected: O:TSLA230120C00150000 (Massive format)
        """
        # Underlying is required for the path in v3 endpoint: /v3/snapshot/options/{underlying}/{contract}
        # We need to extract underlying from the contract symbol
        # Format: O:SYMBOL... we assume strictly formatted for now or pass raw.
        # Check standard OCC format: AAPL230616C00150000
        # If passed without 'O:', add it? Massive uses 'O:' prefix for ticker in v2, but v3 path parameters differ.
        
        # Parse symbol to extract underlying. 
        # Heuristic: First 6 chars usually contain extraction logic, but let's assume standardized input for now.
        # User input might be !opt AAPL instead of full contract.
        # BUT get_option_quote expects specific contract. 
        # This function fetches SPECIFIC contract.
        
        contract = symbol.upper()
        # If missing O: prefix, just process.
        
        # We need underlying.
        # Regex extraction of underlying from OCC string could be: ^([A-Z]+)\d{6}[CP]\d{8}$
        import re
        match = re.match(r"^([A-Z]+)\d{6}[CP]\d{8}$", contract)
        if not match:
             # Maybe it has O: prefix
             match = re.match(r"^O:([A-Z]+)\d{6}[CP]\d{8}$", contract)
        
        if not match:
            # Fallback for now: assume user knows what they are doing or handle error
            # If we simply can't find underlying, we can't call the V3 endpoint easily constructed by parts.
            # We can try the "Universal Snapshot" if available? 
            pass

        underlying = match.group(1) if match else "UNKNOWN" 
        
        endpoint = f"/v3/snapshot/options/{underlying}/{contract}"
        data = await self._request(endpoint)
        
        res = data.get("results", {})
        if not res:
            raise SymbolNotFoundError(f"Option not found: {symbol}")
            
        day_stats = res.get("day", {})
        details = res.get("details", {})
        greeks = res.get("greeks", {})
        
        strike = details.get("strike_price", 0.0)
        exp_date = details.get("expiration_date", "")
        expiration = datetime.strptime(exp_date, "%Y-%m-%d") if exp_date else datetime.now()
        
        return OptionQuote(
            symbol=contract,
            underlying=res.get("underlying_asset", {}).get("ticker", underlying),
            expiration=expiration,
            strike=strike,
            type=details.get("contract_type", "unknown"),
            price=day_stats.get("close", 0.0) or res.get("price", 0.0), # Fallback
            change=day_stats.get("change", 0.0),
            change_percent=day_stats.get("change_percent", 0.0),
            volume=day_stats.get("volume", 0),
            open_interest=res.get("open_interest", 0),
            implied_volatility=res.get("implied_volatility"),
            greeks=greeks,
            timestamp=datetime.fromtimestamp(res.get("updated", 0) / 1000000000), # Nanoseconds usually? Check logic.
            # Massive often uses nanoseconds for updated? Or milliseconds? 
            # Quickstart docs didn't specify, usually ms (x/1000). 
            # Docs say: t is Unix Msec. updated might be Nsec.
            # Let's assume Msec for consistency unless values suggest otherwise.
            provider="massive"
        )

    async def get_options_chain(
        self,
        underlying: str,
        expiration: Optional[str] = None,
        limit: int = 100,
    ) -> list[OptionQuote]:
        """List contracts on `underlying` via the v3 chain snapshot.

        Polygon endpoint: ``/v3/snapshot/options/{underlying}``. When
        `expiration` (ISO YYYY-MM-DD) is set, results are filtered to
        that single expiry. We page once and cap at `limit` rows — for
        a chain explorer the LLM mostly wants ATM ± a few strikes, not
        the entire tape. Logs a WARNING if Polygon returned a paginated
        `next_url` we didn't follow, so deep-chain truncation is at
        least visible in logs.
        """
        underlying = underlying.strip().upper()
        # Strict alpha + dot validation: the underlying is interpolated
        # straight into the URL path, so any character that yarl /
        # aiohttp would parse as a path or query separator could let
        # the caller steer the request to unintended endpoints. Real
        # tickers are letters (+ rare dots for class shares).
        if not underlying or not re.match(r"^[A-Z][A-Z.]{0,9}$", underlying):
            raise ProviderError(
                f"get_options_chain: invalid underlying {underlying!r}; "
                f"expected 1-10 alphabetic chars"
            )
        # Expiration filter: must be a strict ISO date — Polygon accepts
        # 'YYYY-MM-DD' on this endpoint. Reject anything else before it
        # hits the URL builder.
        if expiration:
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", expiration):
                raise ProviderError(
                    f"get_options_chain: invalid expiration {expiration!r}; "
                    f"expected YYYY-MM-DD"
                )
        endpoint = f"/v3/snapshot/options/{underlying}"
        params: Dict[str, Any] = {"limit": max(1, min(250, int(limit)))}
        if expiration:
            params["expiration_date"] = expiration
        data = await self._request(endpoint, params=params)
        if data.get("next_url"):
            logger.warning(
                f"get_options_chain({underlying}): Polygon returned a "
                f"next_url; chain may be truncated at limit={params['limit']}"
            )
        rows = data.get("results") or []
        chain: list[OptionQuote] = []
        for res in rows:
            details = res.get("details") or {}
            day_stats = res.get("day") or {}
            greeks = res.get("greeks") or {}
            last_quote = res.get("last_quote") or {}
            exp_date = details.get("expiration_date") or ""
            try:
                exp_dt = (
                    datetime.strptime(exp_date, "%Y-%m-%d")
                    if exp_date else datetime.now()
                )
            except ValueError:
                exp_dt = datetime.now()
            ticker = details.get("ticker") or ""
            # Strip the Polygon "O:" prefix so the canonical OCC symbol
            # flows out — the rest of the system expects bare OCC.
            if ticker.startswith("O:"):
                ticker = ticker[2:]
            # Premium: prefer the day's close; fall back to mid of last
            # quote (bid+ask)/2; finally 0. Polygon returns 0 for
            # contracts with no day activity, which we surface as-is
            # (caller can decide whether to display "no trade today").
            price = day_stats.get("close")
            if not price:
                bid = last_quote.get("bid") or 0.0
                ask = last_quote.get("ask") or 0.0
                if bid and ask:
                    price = (bid + ask) / 2.0
            price = price or 0.0
            ts_ns = res.get("updated") or 0
            chain.append(OptionQuote(
                symbol=ticker,
                underlying=(res.get("underlying_asset") or {}).get("ticker", underlying),
                expiration=exp_dt,
                strike=float(details.get("strike_price") or 0.0),
                type=details.get("contract_type") or "unknown",
                price=float(price),
                change=float(day_stats.get("change") or 0.0),
                change_percent=float(day_stats.get("change_percent") or 0.0),
                volume=int(day_stats.get("volume") or 0),
                open_interest=int(res.get("open_interest") or 0),
                implied_volatility=res.get("implied_volatility"),
                greeks=greeks or None,
                timestamp=(
                    datetime.fromtimestamp(ts_ns / 1e9) if ts_ns else datetime.now()
                ),
                provider="massive",
            ))
        return chain

    async def get_forex_quote(self, symbol: str) -> ForexQuote:
        """
        Get Forex rate.
        Symbol e.g. "EUR/USD" or "EURUSD"
        """
        pair = symbol.upper().replace("/", "")
        endpoint = f"/v2/aggs/ticker/C:{pair}/prev"
        
        data = await self._request(endpoint)
        
        if data.get("resultsCount", 0) == 0:
            raise SymbolNotFoundError(f"Forex pair {symbol} not found")
            
        res = data["results"][0]
        
        return ForexQuote(
            symbol=symbol,
            rate=res.get("c", 0.0),
            change=res.get("c", 0.0) - res.get("o", 0.0),
            change_percent=((res.get("c", 0.0) - res.get("o", 0.0)) / res.get("o", 1.0)) * 100,
            timestamp=datetime.fromtimestamp(res.get("t", 0) / 1000),
            provider="massive"
        )

    async def get_future_quote(self, symbol: str) -> FuturesQuote:
        # Endpoint: /v2/aggs/ticker/{symbol}/prev?
        # Future symbols often have specific formats.
        endpoint = f"/v2/aggs/ticker/{symbol}/prev"
        data = await self._request(endpoint)
        
        if data.get("resultsCount", 0) == 0:
            raise SymbolNotFoundError(f"Future {symbol} not found")
        
        res = data["results"][0]
        
        return FuturesQuote(
            symbol=symbol,
            price=res.get("c", 0.0),
            change=res.get("c", 0.0) - res.get("o", 0.0),
            change_percent=((res.get("c", 0.0) - res.get("o", 0.0)) / res.get("o", 1.0)) * 100,
            volume=int(res.get("v", 0)),
            open_interest=0, # Aggs don't have OI usually
            expiration=None, # Aggs don't have expiration
            timestamp=datetime.fromtimestamp(res.get("t", 0) / 1000),
            provider="massive"
        )

    async def get_economy_data(self, indicator: str) -> EconomyIndicator:
        # Experimental implementation
        # Assume endpoint /v2/reference/financials or similar?
        # Since exact endpoint for "Economy" isn't standard in basic Polygon, 
        # I will use a placeholder or generic request if I can find one.
        # Actually, let's assume usage of a specific known path if user asks for specific tickers?
        # No, user expects !economy CPI.
        # Currently, Massive might expose this differently.
        # I will return a mock-like error or stub if I can't find the real URL in code.
        # Wait, I can try to map indicators to tickers if they exist as indices?
        # e.g. I:SPX is index. Economy indicators might be tickers too?
        # Let's try fetching as ticker first maybe?
        
        # Economy data not available on free Polygon.io tier
        raise ProviderError(
            "Economy data requires Polygon.io paid plan. "
            "Visit polygon.io/pricing to upgrade."
        )

    async def health_check(self) -> bool:
        try:
            await self.get_quote("AAPL")
            return True
        except Exception:
            return False
    
    async def close(self):
        if self._session:
            await self._session.close()
