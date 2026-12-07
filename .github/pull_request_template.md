## Summary

- What changed and why?

## Contract & Safety Checklist

- [ ] `/v1/*` payloads remain compliant with `schemaVersion: 1` (`video-scoring-api.md`)
- [ ] No hardcoded local paths, API keys, or upstream URLs
- [ ] No runtime videos, `.db` files, or `.tmp/` artifacts committed
- [ ] Errors fail honestly (no fabricated events or fake scores)

## Verification

- Command run: `pytest -v`
- Result:
