"""
Provider manager with automatic fallback.

Routes requests to available providers in priority order.
Handles rate limiting by temporarily excluding providers.
Includes caching and retry logic for improved reliability.
"""

import asyncio
import logging
import time
from typing import Optional
from datetime import date, datetime, timedelta

from .base import (
    BaseProvider,
    Quote,
    HistoricalBar,
    Fundamentals,
    OptionQuote,
    ForexQuote,
    FuturesQuote,
    EconomyIndicator,
    ProviderCapability,
    ProviderError,
    RateLimitError,
)
from ..cache import CacheTTL, get_cache_manager, get_metrics, TTLCache

logger = logging.getLogger(__name__)

# Retry configuration
MAX_RETRIES = 2
BASE_DELAY_SECONDS = 0.5


def _trim_to_period(bars: list[HistoricalBar], period: str) -> list[HistoricalBar]:
    """Drop bars older than `period`. The fallback providers size requests
    by bar count and can return more than was asked for, and a chart's
    percentage is measured from its first bar.

    Short periods count sessions, not calendar days, or a 1d chart would
    be empty at the weekend. Compares dates because some providers'
    timestamps carry a timezone and others don't.
    """
    if not bars:
        return bars
    today = datetime.now().date()
    sessions = {"1d": 1, "5d": 5}.get(period)
    days = {"1mo": 31, "3mo": 92, "6mo": 183, "1y": 366, "5y": 5 * 366}.get(period)
    if sessions:
        cutoff = sorted({b.timestamp.date() for b in bars})[-sessions:][0]
    elif period == "ytd":
        cutoff = date(today.year, 1, 1)
    elif days:
        cutoff = today - timedelta(days=days)
    else:
        return bars
    return [b for b in bars if b.timestamp.date() >= cutoff] or bars


class ProviderManager:
    """
    Manages multiple providers with automatic fallback.
    
    Priority order is determined by the order providers are added.
    If a provider fails or is rate limited, the next provider is tried.
    """
    
    def __init__(self, cache_ttl: int = 300, enable_cache: bool = True):
        self.providers: list[BaseProvider] = []
        self._rate_limited: dict[str, float] = {}  # provider_name -> retry_after_timestamp
        self._enable_cache = enable_cache
        self._cache = get_cache_manager() if enable_cache else None
    
    def add_provider(self, provider: BaseProvider):
        """Add a provider to the fallback chain"""
        self.providers.append(provider)
        logger.info(
            f"Added provider: {provider.name} "
            f"with capabilities: {[c.value for c in provider.capabilities]}"
        )
    
    def _get_available_providers(
        self,
        capability: ProviderCapability
    ) -> list[BaseProvider]:
        """Get providers that support a capability and aren't rate limited"""
        now = time.time()
        
        available = []
        for p in self.providers:
            # Check capability
            if capability not in p.capabilities:
                continue
            
            # Check rate limit
            rate_limit_until = self._rate_limited.get(p.name, 0)
            if now < rate_limit_until:
                remaining = int(rate_limit_until - now)
                logger.debug(f"Provider {p.name} rate limited for {remaining}s more")
                continue
            
            available.append(p)
        
        return available
    
    def _mark_rate_limited(self, provider: BaseProvider, retry_after: int):
        """Mark a provider as rate limited"""
        self._rate_limited[provider.name] = time.time() + retry_after
        logger.warning(f"Provider {provider.name} rate limited for {retry_after}s")
    
    def _clear_rate_limit(self, provider: BaseProvider):
        """Clear rate limit for a provider"""
        if provider.name in self._rate_limited:
            del self._rate_limited[provider.name]

    async def _call_provider(self, provider: BaseProvider, method: str, *args, **kwargs):
        """Call provider method with metrics recording"""
        metrics = get_metrics().get_provider_metrics(provider.name)
        start_time = time.time()
        
        try:
            func = getattr(provider, method)
            result = await func(*args, **kwargs)
            
            # Record success
            latency_ms = (time.time() - start_time) * 1000
            metrics.record_success(latency_ms)
            
            return result
            
        except Exception as e:
            # Record error
            metrics.record_error(str(e))
            raise
    
    async def get_quote(self, symbol: str) -> Quote:
        """Get quote with caching, retry logic, and automatic fallback"""
        symbol = symbol.upper()
        
        # Check cache first
        if self._enable_cache and self._cache:
            cached = self._cache.quotes.get(symbol)
            if cached:
                logger.debug(f"Cache hit for {symbol}")
                return cached
        
        providers = self._get_available_providers(ProviderCapability.QUOTE)
        
        if not providers:
            raise ProviderError("No providers available for quotes")
        
        last_error: Optional[Exception] = None
        
        for provider in providers:
            # Retry loop with exponential backoff
            for attempt in range(MAX_RETRIES + 1):
                try:
                    logger.debug(f"Trying {provider.name} for quote: {symbol} (attempt {attempt + 1})")
                    quote = await self._call_provider(provider, 'get_quote', symbol)
                    self._clear_rate_limit(provider)
                    
                    # Cache successful result
                    if self._enable_cache and self._cache:
                        self._cache.quotes.set(symbol, quote)
                    
                    return quote
                    
                except RateLimitError as e:
                    self._mark_rate_limited(provider, e.retry_after or 60)
                    last_error = e
                    break  # Don't retry rate limits, move to next provider
                    
                except ProviderError as e:
                    logger.warning(f"Provider {provider.name} failed for {symbol}: {e}")
                    last_error = e
                    break  # Provider errors are usually not transient
                    
                except Exception as e:
                    last_error = e
                    if attempt < MAX_RETRIES:
                        delay = BASE_DELAY_SECONDS * (2 ** attempt)
                        logger.warning(f"Retrying {provider.name} in {delay}s: {e}")
                        await asyncio.sleep(delay)
                    else:
                        logger.error(f"Max retries exceeded for {provider.name}: {e}")
        
        raise last_error or ProviderError("All providers failed")
    
    async def get_quotes(self, symbols: list[str]) -> dict[str, Quote]:
        """Batch quotes with caching and fallback"""
        symbols = [s.upper() for s in symbols]
        results: dict[str, Quote] = {}
        remaining = set(symbols)
        
        # Check cache first
        if self._enable_cache and self._cache:
            cached = self._cache.quotes.get_multi(list(remaining))
            results.update(cached)
            remaining -= set(cached.keys())
            if cached:
                logger.debug(f"Cache hits for {len(cached)} symbols")
        
        if not remaining:
            return results
        
        providers = self._get_available_providers(ProviderCapability.QUOTE)
        
        if not providers:
            if results:  # Return cached results even if no providers
                return results
            raise ProviderError("No providers available for quotes")
        
        for provider in providers:
            if not remaining:
                break
            
            try:
                logger.debug(f"Trying {provider.name} for batch quotes: {remaining}")
                batch_results = await self._call_provider(provider, 'get_quotes', list(remaining))
                results.update(batch_results)
                remaining -= set(batch_results.keys())
                self._clear_rate_limit(provider)
                
                # Cache successful results
                if self._enable_cache and self._cache:
                    self._cache.quotes.set_multi(batch_results)
                
            except RateLimitError as e:
                self._mark_rate_limited(provider, e.retry_after or 60)
                
            except Exception as e:
                logger.warning(f"Provider {provider.name} failed batch: {e}")
        
        return results
    
    async def get_historical(
        self,
        symbol: str,
        period: str = "1mo",
        interval: str = "1d"
    ) -> list[HistoricalBar]:
        """Get historical data with fallback"""
        # Create cache key
        cache_key = f"{symbol}:{period}:{interval}"
        
        # Check cache
        if self._enable_cache and self._cache:
            cached = self._cache.historical.get(cache_key)
            if cached:
                logger.debug(f"Cache hit for historical: {cache_key}")
                return cached
        
        providers = self._get_available_providers(ProviderCapability.HISTORICAL)
        
        if not providers:
            raise ProviderError("No providers available for historical data")
        
        last_error: Optional[Exception] = None
        
        for provider in providers:
            try:
                logger.debug(f"Trying {provider.name} for historical: {symbol}")
                bars = await self._call_provider(provider, 'get_historical', symbol, period, interval)
                self._clear_rate_limit(provider)
                if provider.name != "yahoo":  # Yahoo honours the period itself
                    bars = _trim_to_period(bars, period)
                
                # Cache successful result
                if self._enable_cache and self._cache:
                    # Minute and hour bars ("5m", "1h"); "1mo" ends in "o".
                    intraday = interval[-1:] in ("m", "h")
                    self._cache.historical.set(
                        cache_key, bars,
                        ttl=CacheTTL.INTRADAY_BARS if intraday else None,
                    )
                
                return bars
                
            except RateLimitError as e:
                self._mark_rate_limited(provider, e.retry_after or 60)
                last_error = e
                logger.info(f"Rate limited by {provider.name}, trying next provider...")
                continue  # Explicitly continue to next provider
                
            except ProviderError as e:
                logger.warning(f"Provider {provider.name} failed historical for {symbol}: {e}")
                last_error = e
                continue  # Explicitly continue to next provider
                
            except Exception as e:
                logger.warning(f"Error from {provider.name} for {symbol}: {e} - trying next provider")
                last_error = e
                continue  # Explicitly continue to next provider
        
        # All providers failed - raise a clear error
        if last_error:
            raise last_error
        raise ProviderError("All providers failed")
    
    async def get_split_dates(self, symbol: str) -> list[date]:
        """Ex-dates of past splits, from the first provider that has them"""
        for provider in self.providers:
            if hasattr(provider, 'get_split_dates'):
                return await self._call_provider(provider, 'get_split_dates', symbol)
        raise ProviderError("No providers available for splits")

    async def get_fundamentals(self, symbol: str) -> Fundamentals:
        """Get fundamentals with fallback"""
        # Check cache
        if self._enable_cache and self._cache:
            cached = self._cache.fundamentals.get(symbol)
            if cached:
                logger.debug(f"Cache hit for fundamentals: {symbol}")
                return cached
        
        providers = self._get_available_providers(ProviderCapability.FUNDAMENTALS)
        
        if not providers:
            raise ProviderError("No providers available for fundamentals")
        
        last_error: Optional[Exception] = None
        
        for provider in providers:
            try:
                logger.debug(f"Trying {provider.name} for fundamentals: {symbol}")
                fund = await self._call_provider(provider, 'get_fundamentals', symbol)
                self._clear_rate_limit(provider)
                
                # Cache successful result
                if self._enable_cache and self._cache:
                    self._cache.fundamentals.set(symbol, fund)
                
                return fund
                
            except RateLimitError as e:
                self._mark_rate_limited(provider, e.retry_after or 60)
                last_error = e
                
            except ProviderError as e:
                logger.warning(f"Provider {provider.name} failed fundamentals for {symbol}: {e}")
                last_error = e
                
            except Exception as e:
                logger.exception(f"Unexpected error from {provider.name}")
                last_error = e
        
        raise last_error or ProviderError("All providers failed")

    async def get_option_quote(self, symbol: str) -> OptionQuote:
        """Get option quote with fallback"""
        providers = self._get_available_providers(ProviderCapability.OPTIONS)
        if not providers:
             raise ProviderError("No providers available for options")
        
        last_error = None
        for provider in providers:
            try:
                return await self._call_provider(provider, 'get_option_quote', symbol)
            except RateLimitError as e:
                self._mark_rate_limited(provider, e.retry_after or 60)
                last_error = e
            except Exception as e:
                logger.warning(f"Error fetching option quote from {provider.name}: {e}")
                last_error = e
        raise last_error or ProviderError("All providers failed to return option quote")

    async def get_option_expirations(self, underlying: str) -> list[str]:
        """Listed expiry dates (ISO, ascending) for `underlying`.

        Separate from get_options_chain because every chain call needs an
        expiry to ask for, and callers that pick one (nearest, first past
        a horizon) would otherwise have to guess and retry.
        """
        providers = self._get_available_providers(ProviderCapability.OPTIONS)
        if not providers:
            raise ProviderError("No providers available for options")
        last_error: Optional[Exception] = None
        for provider in providers:
            try:
                return await self._call_provider(
                    provider, 'get_option_expirations', underlying,
                )
            except RateLimitError as e:
                self._mark_rate_limited(provider, e.retry_after or 60)
                last_error = e
            except (NotImplementedError, AttributeError) as e:
                logger.debug(
                    f"{provider.name} has no get_option_expirations: {e}"
                )
                last_error = e
            except Exception as e:
                logger.warning(
                    f"Error fetching expirations from {provider.name}: {e}"
                )
                last_error = e
        raise last_error or ProviderError("All providers failed for expirations")

    async def get_options_chain(
        self,
        underlying: str,
        expiration: Optional[str] = None,
        limit: int = 100,
    ) -> list[OptionQuote]:
        """Fetch the options chain for `underlying` from the first
        provider whose options capability is healthy. `expiration`
        filters to a single ISO date (YYYY-MM-DD)."""
        providers = self._get_available_providers(ProviderCapability.OPTIONS)
        if not providers:
            raise ProviderError("No providers available for options")
        last_error: Optional[Exception] = None
        for provider in providers:
            try:
                return await self._call_provider(
                    provider, 'get_options_chain',
                    underlying, expiration, limit,
                )
            except RateLimitError as e:
                self._mark_rate_limited(provider, e.retry_after or 60)
                last_error = e
            except NotImplementedError as e:
                # Capability set lied about supporting chains — keep
                # trying other providers without burying the error.
                logger.warning(
                    f"{provider.name} declared OPTIONS but doesn't "
                    f"implement get_options_chain: {e}"
                )
                last_error = e
            except Exception as e:
                logger.warning(
                    f"Error fetching options chain from {provider.name}: {e}"
                )
                last_error = e
        raise last_error or ProviderError("All providers failed for options chain")

    async def get_forex_quote(self, symbol: str) -> ForexQuote:
        """Get forex quote with fallback"""
        providers = self._get_available_providers(ProviderCapability.FOREX)
        if not providers:
             raise ProviderError("No providers available for forex")
        
        last_error = None
        for provider in providers:
            try:
                return await self._call_provider(provider, 'get_forex_quote', symbol)
            except RateLimitError as e:
                 self._mark_rate_limited(provider, e.retry_after or 60)
                 last_error = e
            except Exception as e:
                logger.warning(f"Error fetching forex quote from {provider.name}: {e}")
                last_error = e
        raise last_error or ProviderError("All providers failed to return forex quote")

    async def get_future_quote(self, symbol: str) -> FuturesQuote:
        """Get futures quote with fallback"""
        providers = self._get_available_providers(ProviderCapability.FUTURES)
        if not providers:
             raise ProviderError("No providers available for futures")
        
        last_error = None
        for provider in providers:
            try:
                return await self._call_provider(provider, 'get_future_quote', symbol)
            except RateLimitError as e:
                 self._mark_rate_limited(provider, e.retry_after or 60)
                 last_error = e
            except Exception as e:
                logger.warning(f"Error fetching futures quote from {provider.name}: {e}")
                last_error = e
        raise last_error or ProviderError("All providers failed to return futures quote")

    async def get_economy_data(self, indicator: str) -> EconomyIndicator:
        """Get economic data with fallback"""
        providers = self._get_available_providers(ProviderCapability.ECONOMY)
        if not providers:
             raise ProviderError("No providers available for economy data")
        
        last_error = None
        for provider in providers:
            try:
                return await self._call_provider(provider, 'get_economy_data', indicator)
            except RateLimitError as e:
                 self._mark_rate_limited(provider, e.retry_after or 60)
                 last_error = e
            except Exception as e:
                logger.warning(f"Error fetching economy data from {provider.name}: {e}")
                last_error = e
        raise last_error or ProviderError("All providers failed to return economy data")

    async def get_economy_historical(
        self,
        indicator: str,
        period: str = "5y"
    ) -> tuple[list[tuple[datetime, float]], str, str]:
        """Get historical economic data with fallback"""
        # Note: Currently only FRED supports this, but logic allows for others
        providers = self._get_available_providers(ProviderCapability.ECONOMY)
        if not providers:
             raise ProviderError("No providers available for economy data")
        
        last_error = None
        for provider in providers:
            try:
                # Check if provider actually implementation this method (avoid NotImplementedError)
                # This is a bit of a hack since capabilities don't distinguish between current/historical economy
                # But typically if it supports ECONOMY it currently maps to Fred which supports both.
                return await self._call_provider(provider, 'get_economy_historical', indicator, period)
            except NotImplementedError:
                continue
            except RateLimitError as e:
                 self._mark_rate_limited(provider, e.retry_after or 60)
                 last_error = e
            except Exception as e:
                logger.warning(f"Error fetching historical economy data from {provider.name}: {e}")
                last_error = e
        raise last_error or ProviderError("All providers failed to return historical economy data")
    
    async def health_check(self) -> dict[str, bool]:
        """Check health of all providers"""
        results = {}
        for provider in self.providers:
            try:
                # Health check not wrapped in metrics to avoid skewing stats
                results[provider.name] = await provider.health_check()
            except Exception as e:
                logger.error(f"Health check failed for {provider.name}: {e}")
                results[provider.name] = False
        return results
    
    def get_status(self) -> dict:
        """Get current status of all providers"""
        now = time.time()
        status = {}
        
        for provider in self.providers:
            rate_limit_until = self._rate_limited.get(provider.name, 0)
            is_rate_limited = now < rate_limit_until
            
            status[provider.name] = {
                "capabilities": [c.value for c in provider.capabilities],
                "rate_limited": is_rate_limited,
                "rate_limit_remaining_seconds": max(0, int(rate_limit_until - now)) if is_rate_limited else 0,
            }
        
        return status
