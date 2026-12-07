# Changelog

Todas as alterações relevantes do projeto são documentadas neste arquivo conforme Semantic Versioning.

## [0.1.0] - 2026-12-07

### Adicionado
- Motores compilados em Cython (`nogil`) para renda fixa onshore/offshore (`LTN`, `NTNF`, `LFT`, `NTNB`, `NTNC`, `USTreasuryBill`, `USTreasuryNoteBond`, `TIPS`, `OffshoreBond`, `Debenture`, `CRI`, `CRA`, `FIDC`, `LetraFinanceira`), derivativos (`DI1`, `DDI`, `DAP`, `DOL`, `IND`, `SwapDIxPRE`, `SwapDIxIPCA`, `NDF`, `OISSwap`, `SOFRFuture`, `USTreasuryFuture`, `CrossCurrencySwap`), crédito ISDA (`CDS`, `CDX`, `HazardRateCurve`), opções e superfícies (`SVI`, `SABR`, `ShiftedSABR`, `BloombergMixtureSurface`).
- Subsistema de cache em memória com limite configurável e invalidamento automático por assinatura (`CacheConfig`, `BoundedMemoryCache`, `set_cache_config`, `get_cache_config`, `get_cache_stats`, `cache_context`), cobrindo curvas compostas, tabelas ordinais de calendários e leituras repetidas.
- Motor modularizado `PortfolioPricer` / `CompiledFixedIncomePortfolio` / `CompiledPortfolio` em arrays CSR/SoA com suporte a choques multi-fator (`MarketShock`), cenários (`ScenarioSet`), estresse, VaR/CVaR por reprecificação integral e paralelismo `n_jobs`.
- Convenção `yield_convention="treasury"` (31 CFR Part 356) para `USTreasuryNoteBond` e `TIPS`, *bootstrapping* OIS com contratos *front-stub* (`accrued_factor_from_fixings`) e cupons ICMA exatos em `bootstrap_treasury_curve`.
- Empacotamento PEP 561 (`py.typed`), dependências enxutas com extras opcionais (`[data]`, `[scrapers]`, `[all]`), lazy loading PEP 562 em `bz_pricing.__init__`, `logging` estruturado com `NullHandler`, verificação TLS segura e caches protegidos por `RLock`.
