# Research prototype: projection of the actual pixel step

Objective: test whether a feasible baseline sign step can be adjusted to satisfy first-order descent conditions for both G and O. This is CPU NumPy arithmetic only; it is not integrated into an attack or MoLab pipeline.

Start with the actual baseline step `d0 = clip(delta − alpha sign(gG+gO), −epsilon, epsilon) − delta`. Project d0 in Euclidean distance onto `gG·d ≤ 0`, `gO·d ≤ 0` and the coordinate box `max(−alpha,−epsilon−delta) ≤ d ≤ min(alpha,epsilon−delta)`, using Dykstra's algorithm. Do not apply sign again after projection. Zero is feasible for any valid starting delta. An already feasible d0 is returned exactly. Nonconvergence explicitly returns zero with `fallback_zero=True`; callers must count and report fallback frequency.

The halfspace normals are normalized internally for scale-invariant numerical tolerances. Diagnostics retain raw-gradient dot products. Float64 tolerance does not mean exact symbolic feasibility, nor finite-step loss guarantees. Degenerate opposing objectives can force a zero step. Iterations and NumPy float64 corrections may be costly at image scale; no performance claims are made.

Projection onto convex constraints and Dykstra's method are established optimization techniques; no novelty claim is made for the solver. Positive `gG·(gG+gO)` alone does not ensure the actual sign step descends G: the fixture `gG=(1,−.6,−.6)`, `gO=(100,1,1)` has positive gradient dot but `gG·d0=.2 > 0`. The projection fixes that first-order violation in the fixture.

Before any integration, measure how often the actual constrained sign step harms a component in the real logs or a dedicated authorized diagnostic run; current scalar logs do not preserve its dot with each component. Then calibrate tolerances, fallback rate, iteration cost, finite-step loss changes and transfer against the unchanged baseline. There is no evidence here of improved ASR or caption similarity. No historical source, checkpoint or result is modified.

Run arithmetic checks:

    python -m unittest discover -s src/exp/research_pixel_step -p 'test_*.py'
