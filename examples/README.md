# Examples (synthetic, labelled as such)

```bash
lane-detect synthetic --output-dir examples/generated
# road_clear.png   dashed lanes on a clear road
# road_shadow.png  + shadow blob crossing the left lane
# road_noise.png   + Gaussian noise (sigma=18)
lane-detect image examples/generated/road_clear.png -o out.png
lane-detect stages examples/generated/road_shadow.png -o stages.png
```

Ground-truth lane geometry is analytic (`lane_detection.generate.lane_line_points`),
which is what the tests assert against. No real road photos are included or
claimed. Renders from the documented runs are in `../docs/`.
