# GMR-v0.2 pilot

This directory contains the first checkpoint-only test of **typed adjacent-layer OV path geometry**.

The implementation:

- loads only `v_proj` and `o_proj` weights;
- never runs model inference or tokenizes text;
- represents GQA query heads as effective OV operators using their O slice and the corresponding shared KV V slice;
- constructs all residual/head paths through selected adjacent-layer windows;
- estimates their moment/Gram geometry using random right probes;
- compares it with an orbit-null built from independent orthogonal conjugations of each effective head;
- solves the generalized eigenproblem `(M, R)` and exports spectra, relation vectors, and diagnostics.

The orbit-null uses finite products of random Householder reflections. It is an explicitly labelled structured approximation, not an exact Haar integral.
