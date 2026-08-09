# Data policy

Raw third-party archives live under `data/raw/` and are ignored by Git. The code
does not silently download data.

- LoRa indoor dataset: DOI `10.17632/d998sshcby.1`, CC BY 4.0. Its `x,y` values are
  local indoor metres. They are not latitude/longitude and must not be placed on the
  Tehran map.
- UJALoc-BLE-NLOS: DOI `10.5281/zenodo.19076975`. The archive contains 28 packet CSV
  files and a labelled floor-plan PDF. No numeric coordinate table or metric scale
  was found in the archive, so `load_ujaloc_ble` deliberately exposes RSS data but no
  metric geometry.

Expected extraction locations are documented in
`experiments/real_data_validation.py`. Calibration/evaluation separation is always
by physical LoRa position.
