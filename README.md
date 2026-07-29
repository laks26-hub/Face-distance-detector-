# Monocular Face Distance Estimator

Estimate one face's distance and horizontal angle from `assets/input.jpg`.
The application does not use a webcam.

## Run

1. Use Python 3.11+ and install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Place an image containing exactly one face in `assets/input.jpg`.
3. Run `python main.py`.

The annotated output opens in an OpenCV window and is saved to
`output/result.jpg`.

Distance uses `Z = (f * W) / w_px`, with a focal length of 850 pixels and
assumed face width of 16 cm. The angle is
`atan((x_center - image_center) / f)` in degrees.
