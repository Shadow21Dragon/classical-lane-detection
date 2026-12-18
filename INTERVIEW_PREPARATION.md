# Interview Preparation — Classical Lane Detection

## Two-minute explanation
"This is a classical computer-vision lane detector — deliberately no neural
network. Each frame goes grayscale, Gaussian blur, Canny edges with
configurable thresholds, a trapezoidal region-of-interest mask covering the
road below the horizon, then a probabilistic Hough transform to get edge
segments. I normalise every segment top-to-bottom — Hough returns endpoints
in arbitrary order, and slope sign flips if you don't — then classify left
versus right by slope sign and image position, rejecting near-horizontal
clutter. Each lane is fitted as x = m·y + b with length-weighted least
squares plus a MAD-based outlier pass, so one shadow segment can't drag the
line. For video, an exponential moving average smooths slope and intercept
over time, and missing detections are held for a few frames then dropped
rather than hallucinating lanes. On synthetic scenes with known ground
truth it fits endpoints within about two pixels at roughly 130 FPS on CPU.
And I'm explicit about where it breaks: curves, night, worn paint, shadows,
intersections — a straight-line model with global thresholds has hard limits
that a learned model would handle differently."

## Resume-ready bullets
- Implemented classical lane pipeline in OpenCV (grayscale→blur→Canny→ROI→
  Hough→robust fit) with configurable thresholds/ROI and per-stage visualisation.
- Robust lane fitting: endpoint-direction normalisation, slope+position
  separation, length-weighted LS with MAD outlier rejection; temporal EMA
  smoothing with hold-then-drop for missing detections.
- Synthetic ground-truth benchmark (~133 FPS at 960×540, ≲2 px endpoint error
  on generated scenes), 10 tests, CLI image/video/stages modes, Docker + CI.

**Skills:** OpenCV stages, Canny hysteresis, Hough transform, ROI design,
robust regression (weighted LS, MAD), temporal filtering, failure analysis.

## Architecture & components
`pipeline.py` (stateless per-frame stages + fitting) · `smoothing.py`
(stateful EMA/hold per side) · `video.py` (capture loop, FPS, writer, montage)
· `generate.py` (synthetic ground truth) · `config.py` (validated settings).

## Math foundations
- **Gaussian blur**: convolution with Gaussian kernel — attenuates high
  frequency noise before differentiation (Canny needs clean gradients).
- **Canny**: Sobel gradients → non-maximum suppression along gradient
  direction → double-threshold hysteresis (strong edges seed, weak edges
  kept only if connected to strong).
- **Hough transform**: each edge pixel votes for (ρ, θ) with ρ = x·cosθ +
  y·sinθ; collinear pixels accumulate at a common peak. Probabilistic variant
  samples pixel subsets and returns segment endpoints.
- **Line fit x = m·y + b**: weighted LS minimises Σ wᵢ(xᵢ − m·yᵢ − b)²;
  weights = segment lengths (longer segments = more reliable evidence).
  Robust pass: residuals → MAD → drop > 2.5×1.4826×MAD (with a 4 px floor).
- **EMA**: s ← α·measurement + (1−α)·s; α=0.25 trades responsiveness vs jitter.

## Complexity
Per frame O(HW) for blur/Canny/ROI (constant-factor filter passes) +
O(E) Hough voting over edge pixels E + O(S) fitting over segments S.
At 960×540 measured ~7.5 ms/frame CPU.

## Trade-offs & limitations
Straight-line model (no curves) · global Canny thresholds (lighting-sensitive)
· fixed ROI fractions (camera-rig sensitive) · shadow/clutter false segments
mitigated not eliminated by robust fitting · synthetic benchmarks only —
real-road accuracy unclaimed.

## Debugging challenges (real, from this build)
1. **Slope sign flips**: same physical lane gave opposite dx/dy depending on
   Hough endpoint order → normalise segments top→bottom before classifying.
   Caught by a unit test with a deliberately reversed segment.
2. **Detector found the road edge instead of the lane**: synthetic road
   edge (slope −1.46) sat inside the ROI and outvoted dashes (−0.99).
   Fixed scene to widen road beyond ROI (realistic dashcam geometry) and
   learned: ROI design is a modelling decision, not bookkeeping.
3. **Too few Hough segments**: threshold 80/min-length 40 rejected real
   dashes (~39 px votes) → retuned to 30/25 with generator dashes lengthened;
   endpoints then landed ≲2 px from ground truth.
4. **OpenCV 5 API change**: HoughLinesP returns (N,4) not (N,1,4) →
   reshape(-1,4) accepts both.

## 30 technical questions
1. **Why grayscale first?** Lane colour is irrelevant; 1 channel cuts compute
   3× and removes colour-noise sensitivity.
2. **Why blur before Canny?** Canny differentiates; noise creates spurious
   gradients. Gaussian blur trades edge localisation for robustness (σ via kernel).
3. **Canny steps?** Smooth → Sobel gradients → NMS along gradient → hysteresis
   double threshold (weak edges survive only if connected to strong).
4. **Threshold tuning?** Low/high ≈ 1:2–1:3 common; too low ⇒ texture edges,
   too high ⇒ broken lane edges. Configurable here, tuned per camera/lighting.
5. **Why ROI masking?** Removes sky/shoulders/vehicles above horizon and off-road
   clutter; defines where lanes can geometrically exist (trapezoid below horizon).
6. **Hough (ρ,θ) parametrisation?** Line: ρ = x·cosθ + y·sinθ; avoids infinite
   slope at vertical lines (lanes are near-vertical!).
7. **HoughLinesP vs HoughLines?** Probabilistic: returns segments, faster,
   gives length/position info needed for left/right separation and weighting.
8. **Voting threshold meaning?** Minimum votes (≈ collinear edge pixels) for a
   peak to count as a line; interacts with minLineLength/maxLineGap.
9. **Left/right separation rules?** After top→bottom normalisation: dx/dy < 0
   + left-of-centre ⇒ left lane; > 0 + right-of-centre ⇒ right lane; near-horizontal rejected.
10. **Why normalise endpoint order?** dx/dy sign is order-dependent; without
    normalisation the same lane randomly classifies left or right.
11. **Why fit x = m·y+b not y = m·x+b?** Lanes are steep in y (near-vertical);
    x=f(y) is well-conditioned there; the inverse blows up.
12. **Weighted fit why?** Longer segments carry more edge evidence; weight by length.
13. **Robust pass why?** Shadow/vehicle edges produce outlier segments; MAD
    rejection (median absolute deviation, 1.4826σ-consistent) is scale-free.
14. **Extrapolation risk?** Fit from observed y-range extended to line_top/bottom
    fractions; on curves this extrapolation is exactly where error explodes.
15. **Temporal smoothing why?** Per-frame Hough jitter ⇒ flickering lanes;
    EMA on (m,b) stabilises without a Kalman filter (constant-velocity lane model is next step).
16. **Hold-then-drop policy?** Brief occlusions (shadow edge crossing) shouldn't
    flicker; but holding forever draws lanes on empty road — cap at hold_frames.
17. **FPS measurement?** Wall-clock over processed frames (capture excluded in
    benchmark; in video stats includes decode loop). Report hardware + resolution.
18. **Curved roads?** Straight fit fails; quadratic x = a·y²+b·y+c or clothoid
    models, or local window tracking — documented limitation.
19. **Night/low light?** Global thresholds fail; adaptive Canny (median-based),
    CLAHE, exposure control, or learned detectors needed.
20. **Shadows?** Strong luminance-boundary edges mimic lane paint; robust fit +
    ROI + slope/position gating mitigate; colour-ratio shadow suppression is classical alternative.
21. **Worn markings?** Fragmented dashes: lower Hough threshold/longer maxLineGap
    helps until clutter wins — a precision/recall dial.
22. **Intersections/merges?** Multiple candidate lines per side; needs lane-model
    association (which line continues?) beyond per-frame heuristics.
23. **Camera pitch changes?** ROI fractions assume fixed rig/horizon; pitch moves
    lanes out of ROI — horizon estimation or IMU compensation needed.
24. **Vanishing point use?** Lanes should converge near VP; can validate rejections
    (segments not pointing at VP are clutter) — future work.
25. **Colour information discarded costs?** Yellow/white paint vs grey asphalt
    separates in colour space; grayscale classical throws that away (HSV masking is a classical upgrade).
26. **Edge direction filtering?** Canny gradient orientation can pre-filter
    near-vertical edges before Hough — cheaper and cleaner (future).
27. **Evaluation on real data?** Lane-level IoU / lateral offset error vs annotated
    ground truth (CULane); pixel accuracy of drawn lines is not meaningful alone.
28. **Failure signalling?** Missing lane returns None upstream (smoother holds,
    then drops) — downstream must handle absence; never fabricate a lane.
29. **Real-time budget?** ~7.5 ms at 960×540 CPU here; cost scales with pixels
    and edge density (Hough voting) — resolution is the main knob.
30. **When to prefer DL?** Curves, night, occlusion, worn paint, domain variety —
    exactly the documented classical failure list; hybrid: classical proposals + learned verification.

## 10 follow-ups
1. **Trace a false lane on a shadowed frame — which stage admitted it?**
   Walk the montage: shadow edge → Canny strong edge → Hough segment →
   slope/position gate → robust fit residuals. Fix at the earliest stage that generalises.
2. **Curve handling design?** Piecewise/quadratic fit in y with curvature prior,
   or sliding-window tracking from bottom seeds upward (Udacity-style) — trade jitter vs curvature.
3. **Auto Canny thresholds?** Median-gradient heuristic (low=max(0,0.66·median),
   high=min(255,1.33·median)) adapts to lighting; still fragile at extremes.
4. **End-to-end latency in a car?** Exposure+readout+transfer dominate over 7.5 ms
   compute; pipeline must budget sensor latency, not just algorithm FPS.
5. **Calibration to vehicle coordinates?** IPM (inverse perspective mapping) with
   camera intrinsics/extrinsics turns image lanes into metres — required for steering, absent here.
6. **Prove smoothing helps?** Measure frame-to-frame (m,b) jitter variance with/without
   EMA on video; report both — don't assert.
7. **Adversarial paint/stickers?** Classical edges can't tell intent; learned models
   also fooled (physical attacks documented). Robust fit limits blast radius to one side.
8. **Multi-lane roads?** Leftmost/rightmost-of-car selection by x-position relative
   to vehicle centre; needs ego-lane logic beyond two-line fit.
9. **Snow/rain?** Edges everywhere; temporal hold explodes — validity gating by
   segment support count and residual quality matters more.
10. **Replace Hough with LSD?** Line Segments Detector gives cleaner segments
    natively oriented; often better precision — a drop-in experiment worth running.

## Study checklist
Canny hysteresis derivation · Hough accumulator geometry · robust statistics
(MAD, Huber) · IPM/homography basics · vanishing points · CULane benchmark
protocol · sliding-window lane tracking · adaptive thresholding/CLAHE.
