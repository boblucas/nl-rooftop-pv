"""History 2021-2025 of the 2026 PV installations ("when was it first there?").

The 2026 reference is the national ground pass (nlpv.ground), whose probability maps cover all PV,
roofs and ground, with one model. The same model is run on the 8 cm orthomosaics of earlier spring
flights, only where 2026 has PV, and each 2026 installation is matched by shape to that year's PV.

imagery.py    original 1 km GeoTIFF tiles of earlier years, read in place with HTTP range requests
segment.py    plan (what to read per tile) + GPU pass per year -> probability maps + installation table
shape.py      shape matching of every 2026 installation against the year's PV (lean-robust, one-to-one)
aggregate.py  presence per year, year first seen, flicker -> history table

Lessons (details in docs/METHOD.md, "History"):
- read the original tiles, not the PDOK WMS: it re-encodes the imagery (10-35 % less sharp) and the model,
  trained on the original mosaic, then calls about twice the PV area in a dense city tile;
- 2026 is native 5 cm (read with nearest resampling to 8 cm, as all training images), 2021-2025 are native
  8 cm and softer: the model misses some small arrays there;
- the flights lean buildings differently (roofs shift 1-10 m between years). Zero-shift overlap missed
  ~59 % of the arrays that the older year did detect; image registration often locked onto other roofs;
  matching the detected PV shapes, with a lean-direction consensus and one-to-one claiming, fixed it.
"""
