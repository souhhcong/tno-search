# Rules audit · 16 December 2026

The audit covered 31 tracked Markdown files and screened 602 ignored reports, drafts and survey files for instructions. Imported data and archives are historical evidence. The current rules live in [AGENTS.md](../AGENTS.md).

| Original finding | Resolution |
|---|---|
| Routine work inherited full evaluation requirements | [Exploration, timing and formal tests](experiments.md) have separate checks. |
| Only three potential multi-season tiles outside E1 met 60% coverage | [Evaluation design](evaluation.md) now calls for an explicit sampling rationale. The harness lists potential tiles from metadata. |
| An empty criteria object passed a mocked 0/600 against 600/600 | [Harness](../scripts/decam_multi_season/harness.py) rejects empty samples and criteria, duplicate tiles and invalid seeds. All three checked-in plans had nonempty criteria and distinct seeds per tile. |
| The default tuning example inherited Sun-only motion | The current guide uses gravity and light time for v18. Legacy maps retain their historical interpretation. |
| Cleanup and download rules conflicted | [Cache guidance](data.md) separates preflight, budgeted transfers, eviction and optional backup. |
| File moves obscured provenance | Status resolves unambiguous moves. Read-only rescoring preserves original reports and freezes. |
| Broken links and stale status | Active guides link to current scripts. The CPU suite checks local links. Archived links remain historical. |

The audit did not independently verify scientific publications, external URLs or catalogue entries. No production decision follows from these changes.
