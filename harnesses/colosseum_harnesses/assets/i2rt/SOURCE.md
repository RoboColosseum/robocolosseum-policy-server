# I2RT robot models

Copied unmodified from the I2RT SDK, <https://github.com/i2rt-robotics/i2rt>,
commit `120c3c81400171174604e503943f8d1ebc891058`, directory `i2rt/robot_models/`.
MIT licensed; see `LICENSE`.

Only the files the bimanual YAM station needs are included:

- `station/yam_station_linear_4310_d405/`: the two-arm station with LINEAR_4310
  grippers and three RealSense D405 cameras (kinematics only).
- `arm/yam/v1/`: the single-arm URDF and the meshes the station references.
- `station/assets/`: the camera meshes.
