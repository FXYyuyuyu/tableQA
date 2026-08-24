"""mtsql — clean multi-turn text-to-SQL pipeline (predicted history, TS-first evaluation).

Layering rules:
  * this package holds reusable library code ONLY; runnable experiments live in experiments/;
  * legacy CoE-SQL code (repo-root main.py + util/ + eval/) is frozen; it may be imported ONLY by
    gen.prompt (coe_wrap parity mode) and evaluation.official (official scorer), so the legacy
    dependency can be removed by touching exactly two modules;
  * every design decision here is gated by measured evidence — see docs/RESEARCH_LEDGER.md.
"""
__version__ = '0.1.0'
