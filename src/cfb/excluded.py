"""Contracts on the exchange that are not crypto risk, with the reason."""

# Stocks and funds were only listed from December 2025 on. Every contract listed since then was checked by the ratio of its
# median weekend range to its weekday range: below 0.7 for assets whose home market closes, above for coins. IBIT, JNJ, OURA,
# STRC and USDBRL are above 0.7 and were added by hand, from the ticker, price or dividend adjustments in the funding file.
# "@2" marks a symbol that was reused for a new contract, see `data.split_relisted`.
_EXCLUDED_GROUPS = {
    "stablecoin": """
        USDC""",
    "index contract": """
        BLUEBIRD BTCDOM DEFI FOOTBALL""",
    "metal or gold token": """
        COPPER PAXG XAG XAU XAUT XPD XPT""",
    "energy commodity": """
        BZ CL NATGAS""",
    "currency pair": """
        USDBRL""",
    "pre-IPO company": """
        ANTHROPIC MOONSHOT OPENAI OURA""",
    "ETF, leveraged fund or preferred share": """
        AMDL ARTY BITO BOT BWET CSOPSAMSUNG2L CSOPSKHYNIX2L DRAM EIDO EWJ EWT EWY EWZ EWZS GDX IBIT IGV INTW IWM
        KODEX200 KORU KSTR MSTU MUU MVLL NVDL QQQ RAM SKDD SKUU SMH SNXX SOXL SOXS SOXX SPY SQQQ STRC TBT TMF TQQQ
        TSLL TZA URNM UVXY XBI XLE ZCSH""",
    "stock": """
        AAOI AAPL ABBV ACN ADBE AGPU AKAM ALAB AMAT AMC AMD AMGN AMZN ANET ANT@2 APLD APP ARM ASML ASTS AVGO AXTI
        BABA BAC BBX BE BMNR BNC BRKB BSP BX BYD CAT CBRS CCJ CEG CIEN COHR COIN COST CRCL CRDO CRM CRML CRWD CRWV
        CSCO CVNA CXMT CYPH DDOG DELL DIS DJT DKNG EBAY EQT ETN FLEX FLNC FRHC FWDI GEV GIGADEV GLW GME GOOGL GPRO
        GS GTLB HANMI HD HIMS HK0625 HK0700 HK0992 HK1810 HK1888 HOOD HPE HUT HYUNDAI IBKR IBM INTC IONQ IREN JNJ
        JPM KLAC KO KUAISHOU LGELECTRONICS LITE LLY LRCX LYTE MARA MCD MDB MDT@2 MEITUAN MELI META MINIMAX MP MRK
        MRNA MRVL MSFT MSTR MU NAVER NBIS NET NFLX NIO NKE NOK NOW NU@2 NVDA NVO OKLO ONDS ORCL OXY PANW PATH PAYP
        PDD PENG PFE PLTR POPMART PYPL QCOM QNTX RDDT RDW RIVN RKLB RUM SAMSUNG SAMSUNGEM SECZ SHAZ SHOP SKHY
        SKHYNIX SMCI SMR SNDK SNOW SNPS SOFI SONY SPCX STM STXX TEAM TEM TENCENT TER TSLA TSM TTWO TWST TXN UBER UNH
        UNITREE USAR USDEX V VKTX VRT VST WDC WEN WMT XIAOMI XOM ZHIPU ZHONGJI ZM ZS""",
}
EXCLUDED: dict[str, str] = {
    (base.replace("@", "USDT@") if "@" in base else base + "USDT"): reason
    for reason, names in _EXCLUDED_GROUPS.items()
    for base in names.split()
}
