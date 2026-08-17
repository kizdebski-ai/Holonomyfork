# RUN01 — verified observational numerical freeze (2026-08-17)

**Status:** PASS  
**Visualization:** deferred; accepted freeze is ready for the visual stage  
**Capability:** not inferred; G5 not attempted  
**HA / closed-loop holonomy:** OFF by contract

## What was executed

- Corrected Nemotron 3.5 Lightning v1.1 run: GitHub Actions `31975007761`, job `95233034225`; 270 MTP tensors removed, accepted result has 52 layers and 6240 tensors.
- Corrected Pμ v1.2 run: GitHub Actions `31987693924`; all five matrix jobs completed successfully with shared projections, three seeds, two prompt panels, canonical Chen signatures through level 3 and vector-observable Behavioral Hankel.
- Independent local audit: 10/10 static models, 352/352 layers, 5/5 Pμ dynamic artifacts; packet and artifact SHA-256 checks passed.
- Balanced v3 tests: 36/36. Transfer Pack tests: 11/11.

## Verified numerical result

- 32 matched relative-orientation nulls per layer, 352 layers: 11,264 null realizations.
- Every one of the 10 accepted models exceeded every one of its 32 pseudo-null model aggregates for both normalized word-kernel distance and CKA dissimilarity. Monte Carlo resolution is only `p <= 1/33 = 0.0303`.
- Orthogonal gauge drift was at the float32 numerical floor (`2.17e-8`). Naive general-linear comparison drifted strongly (median `0.7569`), while the induced/pullback metric restored invariance (`2.17e-8`).
- All 352 layers eventually filled the 144-dimensional sketch ambient: 324 by degree 3 and 28 by degree 5. Therefore source-level flatness is **not established**.
- Static action, depth-role, GNS and role-coverage views are coherent but non-identical. The full relation projector is partly distinct. No one-dimensional “overall GMR score” is justified.
- Pμ v1.2 is highly stable between the two narrow prompt panels, but only moderately stable across random projection seeds; visual analysis must aggregate and show seed spread.
- Pμ occupancy is dominated by the final depth transition (`0.778–0.961`), which is treated as an instrumentation/boundary effect rather than a semantic claim.
- Correct Chen signatures are refinement invariant at numerical precision and describe open trajectories, not holonomy.
- Behavioral Hankel ranks grow `1 -> 3 -> 7` and do not saturate by degree 2, so minimal predictive-state dimension is not identified.

## Relationship to GMR Sweep v1

The earlier 17-model GMR Sweep remains valid as a prior/reference: it found repeated above-null organization but falsified a universal “more GMR = better model” scalar. RUN01 qualitatively repeats the structural conclusion with a different instrument, then broadens it into a multi-view static atlas plus Pμ dynamic views. The two protocols are not numerically concatenated.

## Explicit boundaries

The observational RUN01 freeze is complete, not the entire long-horizon program. MAIN dynamic trajectories, architecture-native per-head/per-expert endpoint fibres, cache/memory-state augmentation, HA-on closed loops, Pμ.1 matched weight edits and G5 capability analysis remain explicitly outside this freeze. No missing values were imputed.

## Canonical files

- `RUN01_VERIFIED_REPO_SUMMARY_2026-08-17.json`
- `RUN01_VERIFIED_COVERAGE_2026-08-17.csv`
- `RUN01_VERIFIED_MODEL_SUMMARY_2026-08-17.csv`

The previous `RUN01_NUMERICAL_SUMMARY_2026-08-16.json` is superseded and must not be used as the accepted freeze.
