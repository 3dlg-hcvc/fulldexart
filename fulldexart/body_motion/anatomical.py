"""Degrees of freedom of the hand's joints: the axes each MANO finger joint turns about (flexion, abduction, twist) and
their ranges.
"""

from __future__ import annotations
from dataclasses import dataclass, field

MANO_JOINT_NAMES = [
    "wrist",
    "index_mcp",
    "index_pip",
    "index_dip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
]
MANO_JOINT_PARENT = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
FLEX = "flexion"
ABDUCT = "abduction"
AXIAL = "axial"


@dataclass
class JointDOF:
    name: str
    mano_joint: int
    kind: str
    lower: float
    upper: float


@dataclass
class JointSpec:
    mano_joint: int
    name: str
    parent_mano_joint: int
    dofs: list[JointDOF] = field(default_factory=list)


_LIM = {
    ("mcp", FLEX): (-0.7, 1.7),
    ("mcp", ABDUCT): (-0.5, 0.5),
    ("pip", FLEX): (-0.1, 2.0),
    ("dip", FLEX): (-0.1, 1.6),
    ("cmc", FLEX): (-0.9, 1.3),
    ("cmc", ABDUCT): (-0.9, 1.0),
    ("cmc", AXIAL): (-0.8, 1.0),
    ("tmcp", FLEX): (-0.4, 1.4),
    ("ip", FLEX): (-0.4, 1.5),
}


def _finger_specs(prefix: str, mcp: int, pip: int, dip: int) -> list[JointSpec]:
    return [
        JointSpec(
            mcp,
            f"{prefix}_mcp",
            MANO_JOINT_PARENT[mcp],
            [
                JointDOF(f"{prefix}_mcp_abduct", mcp, ABDUCT, *_LIM["mcp", ABDUCT]),
                JointDOF(f"{prefix}_mcp_flex", mcp, FLEX, *_LIM["mcp", FLEX]),
            ],
        ),
        JointSpec(
            pip,
            f"{prefix}_pip",
            MANO_JOINT_PARENT[pip],
            [JointDOF(f"{prefix}_pip_flex", pip, FLEX, *_LIM["pip", FLEX])],
        ),
        JointSpec(
            dip,
            f"{prefix}_dip",
            MANO_JOINT_PARENT[dip],
            [JointDOF(f"{prefix}_dip_flex", dip, FLEX, *_LIM["dip", FLEX])],
        ),
    ]


def build_dof_spec() -> list[JointSpec]:
    specs: list[JointSpec] = []
    specs += _finger_specs("index", 1, 2, 3)
    specs += _finger_specs("middle", 4, 5, 6)
    specs += _finger_specs("pinky", 7, 8, 9)
    specs += _finger_specs("ring", 10, 11, 12)
    specs += [
        JointSpec(
            13,
            "thumb_cmc",
            0,
            [
                JointDOF("thumb_cmc_abduct", 13, ABDUCT, *_LIM["cmc", ABDUCT]),
                JointDOF("thumb_cmc_flex", 13, FLEX, *_LIM["cmc", FLEX]),
                JointDOF("thumb_cmc_axial", 13, AXIAL, *_LIM["cmc", AXIAL]),
            ],
        ),
        JointSpec(14, "thumb_mcp", 13, [JointDOF("thumb_mcp_flex", 14, FLEX, *_LIM["tmcp", FLEX])]),
        JointSpec(15, "thumb_ip", 14, [JointDOF("thumb_ip_flex", 15, FLEX, *_LIM["ip", FLEX])]),
    ]
    return specs
