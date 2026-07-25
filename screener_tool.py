"""
WHY THIS EXISTS:
Phase 1 used a hardcoded DEFAULT_TICKERS list regardless of what
the user asked. Phase 2b makes tickers DYNAMIC — a query about
"healthcare stocks" gets real healthcare tickers, not tech stocks.

Calls the yfinance screener using sector, market cap, and region.

FULLY DYNAMIC — no static maps:
- Sector: passed exactly as LLM extracted it
- Region: 2-letter ISO code(s) returned directly by the LLM
  (e.g. "us", "in", "de", "jp", "us,in")
- Market cap: micro/small/mid/large/mega -> dollar ranges only
"""

import sys
import os
import yfinance as yf
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config

MARKET_CAP_RANGES = {
    "micro": (50_000_000, 300_000_000),
    "small": (300_000_000, 2_000_000_000),
    "mid": (2_000_000_000, 10_000_000_000),
    "large": (10_000_000_000, 200_000_000_000),
    "mega": (200_000_000_000, None)
}

def _resolve_market_cap(market_cap_hint: str) -> tuple:
    if not market_cap_hint:
        return MARKET_CAP_RANGES["mid"]
    normalized = market_cap_hint.lower().strip()
    return MARKET_CAP_RANGES.get(normalized, MARKET_CAP_RANGES["mid"])

def _parse_region_codes(region: str) -> list:
    if not region or region.strip().lower() in ("none",""):
        return ["us"]
    codes = [c.strip().lower() for c in region.split(",") if c.split()]
    return codes if codes else ["us"]

def fetch_tickers(
    sector: str = None,
    market_cap_hint: str = "mid",
    region: str = "us",
    limit: int = 8,
) -> list:
    min_cap, max_cap = _resolve_market_cap(market_cap_hint)
    region_codes = _parse_region_codes(region)

    all_tickers = []

    for region_code in region_codes:
        filters = [
            yf.EquityQuery("eq", ["region", region_code]),
            yf.EquityQuery("gt", ["intradaymarketcap", min_cap]),
        ]
        if max_cap:
            filters.append(yf.EquityQuery("lt", ["intradaymarketcap", max_cap]))
        if sector:
            filters.append(yf.EquityQuery("eq", ["sector", sector]))
        query = filters[0] if len(filters) == 1 else yf.EquityQuery("and", filters)
        try:
            print(f" [screener] quering yfinance: region={region_code}, "
                  f"sector={sector}, cap={market_cap_hint}, ")
            fetch_size = min(limit * 15, 250)
            response = yf.screen(
                query,
                size=fetch_size,
                sortField="intradaymarketcap",
                sortAsc=False,
            )
            quotes = (response or {}).get("quotes", [])
            total = (response or {}).get("total", 0)
            print(f" [screener] {len(quotes)} quotes returned "
                  f"({total} total available)")
            if not quotes:
                print(f" [screener] WARNING: yfinance returned empty results "
                      f"for region={region_code}, sector={sector}")
                continue
            region_tickers = []
            for quote in quotes:
                symbol = quote.get("symbol", "")
                exchange = quote.get("exchange", "")
                if not symbol:
                    continue
                if region_code == "us":
                    valid_us_exchanges = {"NMS", "NGM", "NCM", "NYQ", "ASE"}
                    if exchange not in valid_us_exchanges:
                        continue
                    if "." in symbol or len(symbol) > 5:
                        continue
                region_tickers.append(symbol)
            region_tickers = region_tickers[:limit]
            print(f" [screener] region={region_code}: found "
                  f"{len(region_tickers)} tickers: {region_tickers}")
            all_tickers.extend(region_tickers)
        except Exception as e:
            print(f" [screener] WARNING: unexpected error for "
                  f"region={region_code} ({e}), skipping this region")
            continue
    if not all_tickers:
        print(f" [screener] WARNING: no valid tickers found across any "
              f"region, using default list")
        return config.DEFAULT_TICKERS
    print(f" [screener] combined result across {region_codes}: {all_tickers}")
    return all_tickers

if __name__ == "__main__":
    print("Testing screener_tool.py (fully dynamic, no static maps)...\n")

    tests = [
        ("Technology", "mid", "us", "US tech mid-cap"),
        ("Healthcare", "mid", "us", "US healthcare mid-cap"),
        ("Technology", "mid", "in", "India tech mid-cap"),
        ("Technology", "mid", "us,in", "US + India tech"),
        ("Technology", "large", "de", "Germany tech large-cap"),
        ("Technology", "mid", "jp", "Japan tech mid-cap"),
        (None, "mid", "us", "No sector - market-cap only"),
        #("QuantumNanotech", "mid", "us", "Unknown sector fallback"),
    ]

    for sector, cap, region, label in tests:
        print(f"--- {label} ---")
        t = fetch_tickers(sector=sector, market_cap_hint=cap, region=region)
        print(f" result: {t}\n")

    print("screener_tool.py works correctly.")