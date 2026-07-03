# Snapshot — L_A-escape line (submission id 474, public 0.4887)

Per-slot candidate images from the Modal `mgi-gescape` line, for cross-strategy
per-slot comparison on the whitebox model. Layout matches `sub460_0.8357/`:
one folder per direction, PNGs named by **submission slot ID** (0000-1799).

| dir | slots | attack | quality (1-MSE) | validated flip |
|-----|-------|--------|-----------------|----------------|
| M2N | 0000-0299 | none (original, as-is) | 1.0 | ~0 (not attacked) |
| M2G | 0300-0599 | tokenizer reconstruction A(x)=decode(encode(x)) | 0.98408 | ~100% (sub69) |
| N2M | 0600-0899 | none (original, as-is) | 1.0 | ~0 (not attacked) |
| N2G | 0900-1199 | tokenizer reconstruction A(x)=decode(encode(x)) | 0.98355 | ~100% (sub69) |
| G2M | 1200-1499 | frozen L_A-escape FAILED -> fell back to original | 1.0 | ~0 |
| G2N | 1500-1799 | pure Stage-1 L_A-escape (eps=8/255 PGD, tokens free) | 0.99931 | ~100% -> routes to N (sub474: +0.162) |

**The one competitive, line-unique candidate is `G2N/` (pure L_A-escape).**
M2G/N2G are standard reconstructions; M2N/N2M/G2M are originals (no working
attack in this line — see manifest notes). `submission.npz` = the full 1800.
