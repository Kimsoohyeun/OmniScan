"""카탈로그 항목을 CAD 솔리드로 변환한다."""

from . import arms, cameras, conveyor, turntable

BUILDERS = {
    "finger_gauge": arms.finger_gauge,
    "bearing_gauge": arms.bearing_gauge,
    "motor_gauge": arms.motor_gauge,
    "hole_gauge": arms.hole_gauge,
    "pusher": arms.pusher,
    "pad": arms.pad,
    "arm1": lambda _: arms.arm(True),
    "arm2": lambda _: arms.arm(False),
    "clip": arms.clip,
    "assist": cameras.assist,
    "inspection": cameras.inspection,
    "astra": cameras.astra,
    "mast": cameras.mast,
    "camera_tray": cameras.camera_tray,
    "platter": turntable.platter,
    "housing": turntable.housing,
    "ring": turntable.ring,
    "coupler": turntable.coupler,
    "spacer": turntable.spacer,
    "sensor": turntable.sensor,
    "flag": turntable.flag,
    "flag_mount": turntable.flag_mount,
    "flip": conveyor.flip,
    "lip": conveyor.lip,
    "tray": conveyor.tray,
    "guide": conveyor.guide,
    "clamp": conveyor.clamp,
    "cradle": conveyor.cradle,
    "shim": conveyor.shim,
}


def build(part):
    return BUILDERS[part.key](part.value)
