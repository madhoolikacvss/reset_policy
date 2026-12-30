# MuJoCo apparatus scene

Open `rgbd_captures/preview/scene.xml` in MuJoCo. Keep the three STL files in
this directory and the plywood texture beside the XML. The scene is a static
visualization. The XL330 simulation in `environment.py` and `motor_dynamics.py`
runs separately and supplies the measured anchor positions for the scene.

## Rebuild the scene and camera views

From this directory, use the reset Python environment with the packages in
`requirements.txt`. The renderer defaults to OSMesa on Linux.

```sh
(cd rgbd_captures/preview && python -B build.py)
python -B -m unittest test_motor_dynamics
```

The builder uses `reference.png` to regenerate `plywood.png`, the scene XML,
and seven preview images including `overhead.png` and `overview.png`.
The raw RealSense recordings are not required.

## Geometry

The board origin is the top-right corner. X decreases downward and Y decreases
leftward. The renderer swaps the centered axes for a landscape overhead view.
The measured anchor parameters and geometry helpers in
`v4_noelastic_unchanged/` are required by the XL330 adapter.
The motor case, pedestal, cable routing and mount angles are visual estimates.
