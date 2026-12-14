"""Names and nominal geometry of the bimanual YAM station that the adapters rely on.

A subset of harness-bench's ``harness_bench.sim.station``: the paths of I2RT's
station model and arm URDF (copied, MIT licensed, see ``assets/i2rt``), the
camera names the adapters read, and the station's arm spacing. The simulator
itself is not part of this package.

Camera names are the harness-bench (Inspect Robots YAM plugin) names; the
worker maps RoboColosseum's ``head_image``, ``left_image`` and ``right_image``
onto them (:data:`colosseum_harnesses.embodiment.CAMERA_NAMES`).
"""

from __future__ import annotations

from pathlib import Path

_I2RT = Path(__file__).parent / "assets" / "i2rt"
STATION_XML = _I2RT / "station" / "yam_station_linear_4310_d405" / "yam_station_linear_4310_d405.xml"
#: Single-arm URDF of the same arm, for kinematics outside the simulator.
YAM_URDF = _I2RT / "arm" / "yam" / "v1" / "yam.urdf"

SIDES: tuple[str, str] = ("left", "right")
ARM_JOINTS: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 7))
#: Travel of one finger between closed (0) and fully open, in metres. The jaws
#: are twice this far apart when open.
FINGER_OPEN_M = 0.04695
#: Half the distance between the two arm bases (I2RT's station: 0.61 m apart).
BASE_HALF_SPACING_M = 0.305

TOP_CAM = "top_cam"
WRIST_CAMS: dict[str, str] = {"left": "left_cam", "right": "right_cam"}
CAMERAS: tuple[str, ...] = (TOP_CAM, WRIST_CAMS["left"], WRIST_CAMS["right"])
