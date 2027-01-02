"""장비 치수와 출력 카탈로그. CAD 패키지 없이 읽을 수 있다."""

from dataclasses import dataclass
from math import cos, radians, sin, tan

BELT_Z = 75.0
BELT_WIDTH = 85.0
FRAME_WIDTH = 100.0
FRAME_LENGTH = 460
FRAME_FLANGE_REACH = 4.5
FRAME_FLANGE_THICKNESS = 1.5
FRAME_FLANGE_BOTTOM_Z = BELT_Z - 24
FRAME_FLANGE_TOP_Z = FRAME_FLANGE_BOTTOM_Z + FRAME_FLANGE_THICKNESS
FRAME_RAIL_Z = BELT_Z - 2.5
CRADLE_LIFT = (17, 40)
CRADLE_DEPTH = (25, 38)
CRADLE_INNER_WIDTH = 112
CRADLE_WALL = 7
CRADLE_RIM = 12
CRADLE_BOLT_FLOOR = 5  # M4×25 볼트 머리 아래 남는 두께
CRADLE_CBORE_D = 9.6  # M4 평와셔(Ø9)가 들어가는 카운터보어 지름
SHIMS = (0.5, 1.0, 2.0, 3.0)
M4_BOLT = 25  # 출력 부품 공통 M4 렌치볼트 머리 아래 길이
M4_HEAD = (7.0, 4.0)  # 렌치볼트 머리 지름, 높이
M4_NYLOCK = (7.0, 5.0)  # 나일론 너트 맞변, 두께
M4_WASHER = (9.0, 0.8)  # 평와셔 지름, 두께
BASE_BOARD_THICKNESS = 12  # 바닥판 12 mm 합판
ARM_Z = BELT_Z + 50
ARM_AXES_X = (-125, 125)
ARM_AXES_Y = 150
TABLE_CENTER_Y = 170
ARM_TOWER_INBOARD = 58
ARM1_NOTCH = (-63, -82)  # X·Y가 모두 이 경계보다 작은 플랜지 모서리
ARM1_MOVED_M5 = (-92, -70)
ARM_TOP_THICKNESS = 10
ARM_TOP_BOTTOM = ARM_Z - ARM_TOP_THICKNESS
ARM_SOCKET_D = 14
ARM_WASHER_D = 12
ARM1_HOLE_RADII = (76.0, 79.0)  # 마주 보는 귀 홀 간격 실물 실측 155 mm, 152~158 mm 허용
ARM1_ARC_CENTERS = (45, 135, 225, 315)
ARM1_ARC_TRAVEL = 10
ARM1_TOP_INBOARD = 72
ARM1_EAR_WIDTH = 28.5
ARM1_EAR_TIP_RADIUS = 91.2
ARM1_EAR_THICKNESS = 10
# so101_new_calib.urdf의 base_so101_v2 visual을 base_link로 변환한 실측 메시 치수.
# 받침 로컬 X = base_link Y, 로컬 Y = 21.3 - base_link X.
ARM2_BASE_Y_OFFSET = 21.3
ARM2_BASE_AXIS_X = 38.8353
ARM2_STAND_Y = ARM_AXES_Y + ARM2_BASE_AXIS_X - ARM2_BASE_Y_OFFSET
ARM2_BASE_HOLES = ((-13.33, -31.75), (-13.33, 31.75),
                   (56.45, -27.78), (56.45, 27.78))
ARM2_MOUNT_HOLES = tuple((y, round(ARM2_BASE_Y_OFFSET - x, 2)) for x, y in ARM2_BASE_HOLES)
ARM2_BASE_BOUNDS = ((-55.47, -43.34), (55.47, 43.67))
ARM2_BASE_HEIGHT = 72.01
ARM2_TOP_FRONT = -48.4
ARM2_MOUNT_HOLE_D = 5.5
ARM_STAND_PRINT_NOTES = "안쪽 칸 천장은 서포트 없이 브리지로 출력, 바깥 돌출부만 서포트."
# 벽을 낮은 턱으로 줄였다. 25 mm 상자를 놓을 때 Arm 2 손끝은 바닥 위 약 4 mm까지 내려온다.
TRAY_INNER = (100, 60)
TRAY_WALL = 4
TRAY_FLOOR = 3  # 트레이 바닥판 두께. 책상 위에 놓으므로 바닥 윗면의 높이
TRAY_LIP = 2
TRAY_CENTERS = ((-289, 115), (275, 115), (295, 191))  # 셋째는 X275면 Arm 2 어깨가 끝까지 돌아 상자를 한 방향으로만 놓는다
INSPECTION_CENTER = (280, 30)
ACRYLIC_Z = BELT_Z - 10
LENS_Z = BELT_Z - 45
ACRYLIC_RECESS = (70.8, 70.8, 3.3)
OV5640 = (62, 9, 5)
ASSIST_ANGLE = 50
ASSIST_SHIFT = (0, 2, 24)
ASTRA_BODY = (165, 40, 30)
ASTRA_M6_Y = 17
MAST_TOP_Z = 222
MAST_HINGE_Z = 238
MAST_FOOTPRINT = (50, 48)
MAST_M4_X = (-18, 18)
MAST_M4_Y = (-17, 17)
MAST_FLANGE = 9
MAST_EAR_SPAN = (5, 9)  # 힌지 귀 안쪽·바깥쪽 X(두 귀 사이 10 mm, 외폭 18 mm)
MAST_RISER_HEIGHT = 30
MAST_RISER_NUT_SLOT = (7.3, 5.4, 4.1)  # 옆면 나일론 너트 홈 폭(Y), 높이(Z), 볼트 중심에서 안쪽 끝까지 거리
MAST_RISER_NUT_Z = (6.0, 18.6)  # 아래·위 너트 홈 바닥 Z
TABLE_CAMERA_TILT = 57
TABLE_CAMERA_TILTS = range(45, 66)
TABLE_CAMERA_FOV = 76
TRAY_HINGE = (-13, 7)
TRAY_KNUCKLE_WIDTH = 8
TRAY_BOARD_Y = 14
TABLE_LENS_LOCAL = (TRAY_BOARD_Y, 8)  # 명목 렌즈 중심 Y, 기판·렌즈 포락체 정상 Z
GUIDE_LENGTH = 110
GUIDE_THICKNESS = 4
GUIDE_RISE = 8
GUIDE_RISE_TOLERANCE = 1.5
GUIDE_HEIGHT = BELT_Z - FRAME_FLANGE_TOP_Z + GUIDE_RISE
GUIDE_RAMP_LENGTH = 20
GUIDE_BOTTOM_CHAMFER = 1.5
GUIDE_TAPE = (100, 1, 19)  # 길이, 두께, 폭
GUIDE_TAPE_BOTTOM = 1.5
TABLE_Z = BELT_Z + 20
TABLE_HEIGHT = 20
TABLE_BOTTOM = TABLE_Z - TABLE_HEIGHT
TABLE_HOUSING_LIMIT = TABLE_BOTTOM - 2
BEARING_CENTERS = (48.5, 65.5)
BEARING_THICKNESS = 7
BEARING_RING_IDS = (22.0, 22.15, 22.3)
BEARING_RING_PILOT = 22.8
BEARING_RING_FLANGE = 30
BEARING_BORE = 23
BEARING_SPACER_LENGTH = BEARING_CENTERS[1] - BEARING_CENTERS[0] - BEARING_THICKNESS
MOTOR_OFFSET = 8
MOTOR_EAR_PITCH = 35
MOTOR_FACE = 23
MOTOR_FLATS = (3.0, 3.2, 3.4)
MOTOR_D_DEPTH = 7
COUPLER_BOTTOM = MOTOR_FACE + 10 + 1 - MOTOR_D_DEPTH
COUPLER_HEIGHT = 16
COUPLER_TOP = COUPLER_BOTTOM + COUPLER_HEIGHT
COUPLER_NUT_FLOOR = 9.4
M8_HEAD_SEAT_Z = TABLE_BOTTOM + 12.5
M8_BOLT_LENGTH = 50
SPACER_ID, SPACER_OD = 8.4, 12.0
TOP_SPACER_LENGTH = TABLE_BOTTOM - (BEARING_CENTERS[1] + BEARING_THICKNESS / 2)
LOWER_SPACER_LENGTH = BEARING_CENTERS[0] - BEARING_THICKNESS / 2 - COUPLER_TOP
FLAG_RADIUS = 48
FLAG_THICKNESS = 2
FLAG_ROOT_THICKNESS = 4
FLAG_HALF_WIDTH = 10
FLAG_TIP_HALF_WIDTH = 8
FLAG_BOTTOM_Z = 62.0  # 상판 바닥(Z75)보다 13 mm 아래
FLAG_ROOT_Z = 69.5  # 이 위로는 두께 4 mm(반지름 46~50)로 보강
SENSOR_Y = FLAG_RADIUS
SENSOR_Z = 50  # 명목 설치 높이(기판 밑면 Z55)
SENSOR_BACK_Y = 13.5
SENSOR_MOUNT_X = (-14, 14)
SENSOR_MOUNT_Z = 15  # 받침 바닥 기준(하우징 Z65)
SENSOR_SLOT_TRAVEL = 2.0  # 세로 장공 ±2 mm 조절(폭 4.5, 전체 높이 8.5)
SENSOR_NUT_POCKET_Y = 74.5  # 하우징 뒷면(Y80) 육각 홈 바닥(깊이 5.5 mm, 벽 두께 13 mm)
SENSOR_NUT_POCKET_AF = 7.3
# ONE022 기판·광센서 위치는 판매처 사진에서 환산(±0.5 mm, 실측 아님).
SENSOR_PCB = (32, 14, 1.6)
SENSOR_OPT_OFFSET = 3.9  # 센서 쪽 끝(+X)에서 광센서 홈 중심까지 거리(판매처 사진에서 환산, 실측 아님)
SENSOR_PCB_CENTER_X = SENSOR_OPT_OFFSET - SENSOR_PCB[0] / 2  # 광센서 중심(x0) 기준 기판 중심 X
SENSOR_PCB_Z = 5.0  # 받침 바닥 기준 기판 밑면 높이
SENSOR_SLOT_WIDTH = 5
# 광센서 몸통(ITR9608류 유통 자료값)과 홈 바닥 막대(3 mm 가정)는 조립 검증용 명목값이다.
SENSOR_GATE = (7, 13, 10)
SENSOR_GATE_FLOOR = 3.0
SENSOR_TIE_X = (-20.8, -7.1)
FLIP_LENGTH = 100
FLIP_RUNOUT = 25
FLIP_NOTCH = (-63, -7, 56)  # 형상 로컬 X 상한, Y 상한, 수직 릴리프 높이
FLIP_MOVED_M4 = (-82, 5)
FLIP_ANGLE = 12
FLIP_PLATE = 4  # 경사판과 평탄부 두께
FLIP_RIB = 3
FLIP_RIBS = (-93.5, -46.75, 0, 46.75, 93.5)  # 사이 간격 43.75 mm를 브리지로 잇는다.
FLIP_CROSS_Y = (22, 82.5)  # 가로벽. 뒤쪽은 M4 너트 자리 앞에 둔다.
FLIP_RIB_WINDOWS = ((-11, 16), (28, 76))  # 리브 창의 Y 구간
FLIP_FAR_Z = BELT_Z + FLIP_LENGTH * tan(radians(FLIP_ANGLE))
FLIP_ORIGIN = (ARM_AXES_X[1], -FRAME_WIDTH / 2 - FLIP_RUNOUT)


def table_camera_position(stack_height):
    """중앙을 57°로 보는 기둥 Y와 렌즈 Y·Z의 명목 설치 위치."""
    rotation = radians(90 + TABLE_CAMERA_TILT)
    y, z = (a - b for a, b in zip(TABLE_LENS_LOCAL, TRAY_HINGE))
    dy, dz = y * cos(rotation) - z * sin(rotation), y * sin(rotation) + z * cos(rotation)
    lens_z = MAST_HINGE_Z + stack_height + dz
    lens_y = TABLE_CENTER_Y + (lens_z - TABLE_Z) / tan(radians(TABLE_CAMERA_TILT))
    return lens_y - dy, lens_y, lens_z


FINGER_GAUGE = tuple((74 + i * 2) / 10 for i in range(11))
CLEARANCE = {"M3": 3.4, "M4": 4.5, "M5": 5.5, "M6": 6.6}
# 실제 장비와 조립되는 방향은 별도로 표시한다. 숫자는 출력 시 X축 회전각이다.
FLAT, SIDE, INVERTED, BACK = "바닥면", "옆면", "뒤집어윗면", "뒷면"
PRINT_ANGLES = {FLAT: 0, SIDE: 90, INVERTED: 180, BACK: -90}
OMITTED = {
    "02": "푸셔 4종 제외. 손가락을 세우면 미는 판이 바닥을 향하고 집는 쪽으로 약 8 mm 돌출. 흰색 팔의 두 손가락을 벌려 포크처럼 밀기.",
    "04": "28° 패드 6개는 보류 중인 03번 단축 손가락 전용이므로 제외. 공식 손가락용 20° 패드 4개를 발주.",
    "05": "두 팔 받침은 사용자가 12 mm 합판으로 직접 만들기로 해 제외 (2026-12-24). 출력용 설계는 예비안으로 코드에 보관.",
    "05a": "높이 비교용 선택품. 125 mm 기준 적용",
    "06": "실측에서 기존 32 mm 손목 카메라와 거치대 장착 확인. 장착 인터페이스 확인 전 예비품 생략",
    "07–09": "실측표와 출력 요청 목록에 배정된 부품 없음",
    "16": "탈착 립 3종은 강재 턱과 1.5 mm, 벨트 안쪽으로 4.5 mm 겹쳐 제외. 높이는 M4 나사발과 심으로 조정. 두 번째 경사받침은 설치 위치가 미정이므로 제외.",
    "19": "날개 돌출 4~5 mm에 비해 클램프 M4 축이 입구에서 8.5 mm 안쪽이라 물리지 않음. 18번은 옆벽에 테이프로 부착.",
}


@dataclass(frozen=True)
class Part:
    number: str
    key: str
    name: str
    bounds: tuple[float, float, float]
    qty: int = 1
    material: str = "PETG"
    fill: int = 35
    orientation: str = FLAT
    small: bool = False
    step: bool = True
    notes: str = ""
    value: float = 0.0
    supports: bool = False
    layer_height: float = 0.2
    perimeters: int = 3
    color: str = "아무색"
    ordered: bool = True  # False는 코드에 남긴 예비안. 발주 ZIP에 넣지 않는다.

    @property
    def stem(self):
        material = self.material.replace(" ", "")
        return f"{self.number}_{self.name}_{material}_{self.qty}ea_{self.orientation}"

    @property
    def files(self):
        return tuple(f"{self.stem}.{suffix}" for suffix in ("stl", "step") if suffix == "stl" or self.step)


PARTS = (
    Part("01", "finger_gauge", "그리퍼_두께게이지", (66, 16, 9.4), material="PLA",
         notes="추후 흰색 팔에 패드를 붙일 때 집게 판 두께를 비교하는 계단형 게이지."),
    Part("01", "bearing_gauge", "베어링_공차게이지", (92, 32, 7), material="PLA"),
    Part("01", "motor_gauge", "D컷_공차게이지", (38, 15, 9), material="PLA"),
    Part("01", "hole_gauge", "볼트_홀게이지", (48, 14, 4), material="PLA"),
    Part("04", "pad", "공식손가락_패드20도", (13, 18, 8), qty=4,
         material="TPU 95A", fill=100, small=True, value=20),
    Part("05", "arm1", "흰색팔_받침", (174, 204, 125), fill=30, perimeters=4, ordered=False,
         notes="45° 방향 원호 장공 4개. M4×30·Ø12 큰 와셔·너트 4세트, "
               "책상에 고정하기 전에 바닥에서 Ø14 소켓으로 조임. 바닥판 M5 육각구멍붙이 볼트 ×4. " + ARM_STAND_PRINT_NOTES),
    Part("05", "arm2", "검은색팔_받침", (157, 172, 129), fill=30, perimeters=4, ordered=False,
         notes="좌우·뒤 위치결정 턱, Ø5.5 관통 홀 4개. M4×35 접시머리·와셔·너트 4세트, "
               "책상에 고정하기 전에 바닥에서 Ø14 소켓으로 조임. 바닥판 M5 육각구멍붙이 볼트 ×4. " + ARM_STAND_PRINT_NOTES),
    *(Part("06a", "clip", f"케이블_클립{d}", (d + 14, 12, d/2 + 3 + ((d/2 + 2)**2 - (d*0.315)**2)**0.5), qty=2, small=True,
           orientation=SIDE, value=d, notes="얇은 케이블타이로 평면 받침에 고정.") for d in (4, 5, 6, 8)),
    Part("10", "assist", "보조카메라_브래킷", (45, 43, 41.89), supports=True,
         notes="40° 하향. 38×40 mm 기판판, 32×32 기판 바깥 케이블타이 구멍 4개(Ø2.6 mm M2/M2.5 여유 홀 유지). 레일이나 2020 지주에 달아 높이 조정."),
    Part("11", "inspection", "검사카메라_하우징", (81, 81, 65), fill=20, supports=True,
         notes="70×70×3 mm 아크릴 별도. 좌우 Z15~30, Y±9 USB 관통 홈. OV5640은 폼테이프와 케이블타이로 고정해 렌즈 Z30 조절."),
    Part("12", "astra", "AstraS_직각어댑터", (176, 66, 50), supports=True,
         notes="M6×12 이하 볼트 사용, 나사 깊이 7.2 mm 주의. 클립 내폭 168 mm. 밴드 2개와 기둥 별도."),
    Part("12a", "mast", "턴테이블카메라_기둥", (*MAST_FOOTPRINT, MAST_HINGE_Z + 9), supports=True,
         notes="출력물 높이 247 mm. Z 조형 높이 250 mm 이상인 장비 사용. 세워 출력할 수 없으면 눕혀 출력하고 알려 주세요. "
               f"M4×{M4_BOLT} 힌지 1개(나일론 너트·와셔 1장), 밑면 높이받침과 M4×{M4_BOLT} 4곳으로 체결."),
    Part("12a", "mast_riser", "턴테이블카메라_높이받침", (*MAST_FOOTPRINT, MAST_RISER_HEIGHT),
         notes=f"높이 {MAST_RISER_HEIGHT} mm 한 덩어리. ±X 옆면 나일론 너트 홈(폭 {MAST_RISER_NUT_SLOT[0]:g}×높이 {MAST_RISER_NUT_SLOT[1]:g} mm 브리지, 서포트 없음)으로 "
               f"바닥판과 기둥을 각각 M4×{M4_BOLT} 4개씩 체결."),
    Part("12a", "camera_tray", "턴테이블카메라_힌지받침", (68, 43, 14), supports=True,
         notes=f"OV5640을 폼테이프·케이블타이로 고정. 수평에서 아래로 57° 조정. 너클 폭 {TRAY_KNUCKLE_WIDTH} mm, M4×{M4_BOLT} 힌지."),
    *(Part("13", "platter", f"턴테이블_상판_{color}", (120, 120, 33), orientation=INVERTED,
           supports=True, color=f"무광{color}", notes=f"{finish} M8×50 mm 강재 육각볼트와 M8 너트 사용(명목 물림 5.5 mm). "
                                "홈 센서 감지편 날(Z62까지) 일체형. 뒤집어 출력하며 작은 육각 홈에만 필요한 서포트 적용.")
      for color, finish in (
          ("검정", "무광 검정으로 출력."),
          ("민트", "무광 민트(RGB 약 120, 215, 190)로 출력. "
                   "재고가 없으면 무광 하늘색(80, 180, 220), 그다음 무광 연두(140, 200, 60)로 대체. "
                   "흰색·회색·아이보리 등 무채색으로 대체 불가."),
      )),
    Part("14", "housing", "모터_베어링_하우징", (122, 132, 72), fill=50, supports=True,
         notes=f"출력축과 베어링 중심 일치. 아래 개구부로 모터 직선 삽입(M4×{M4_BOLT}×2), 위 M4 나일론 너트 자리×2, 앞쪽 전선 배출 홈. "
               f"+Y 판은 센서 브래킷(M4×{M4_BOLT}·뒷면 육각 나일론 너트 홈×2)과 ULN2003 결속용. 바닥판 M4×{M4_BOLT}×4."),
    *(Part("14", "ring", f"608ZZ_링{bore:.2f}", (30, 30, 9), qty=2, small=True,
           orientation=FLAT, value=bore, supports=True,
           notes="동일 규격 두 개 선택. Ø22.8 파일럿을 Ø23 하우징에 삽입. 바닥면 출력으로 베어링 압입 내벽에 서포트 없음(바깥 플랜지 아래만 서포트).") for bore in BEARING_RING_IDS),
    *(Part("14", "coupler", f"D컷_커플러{flat:.1f}", (22, 22, 16), qty=2, small=True,
           value=flat, notes="상부 M8 맞변 13.2 너트 트랩. 축 끝 1 mm 간극 확인.") for flat in MOTOR_FLATS),
    *(Part("14", "spacer", name, (SPACER_OD, SPACER_OD, length), qty=2, fill=100,
           small=True, value=length,
           notes=f"내륜만 지지. Ø{SPACER_ID:.1f}/Ø{SPACER_OD:.1f}×{length:g} mm. "
                 "M8×50 mm 강재 육각볼트와 M8 너트로 조립.")
      for name, length in (("베어링_내륜스페이서10", BEARING_SPACER_LENGTH),
                           ("상판_내륜스페이서6", TOP_SPACER_LENGTH),
                           ("하부_내륜스페이서2", LOWER_SPACER_LENGTH))),
    Part("15", "sensor", "ONE022_센서브래킷", (49, 25.25, 21.5), material="PLA",
         notes=f"ONE022 기판(판매처 사진에서 환산, 실측 아님)을 위로 향하게 놓고 케이블타이 2개로 고정. 납땜 자리 파냄. "
               f"5 mm 홈 중심 반경 {FLAG_RADIUS} mm, 뒷벽 M4×{M4_BOLT} 세로 장공(±{SENSOR_SLOT_TRAVEL:g} mm 조절)."),
    Part("16", "flip", "뒤집기_경사받침", (190, 125, FLIP_FAR_Z), fill=20, supports=True,
         notes="25 mm 평탄부를 벨트 쪽에 설치. 하류 크래들 쪽 릴리프를 맞춤. M4 나사발 또는 심으로 높이 조절. "
               "리브 창은 45° 지붕, 리브 사이 천장은 최대 43.75 mm 브리지로 서포트 없이 출력. "
               "크래들 릴리프 위로 튀어나온 앞턱(약 47×5 mm)만 서포트."),
    Part("17", "tray", "격리_트레이", (*(size + 2 * TRAY_WALL for size in TRAY_INNER), TRAY_FLOOR + TRAY_LIP),
         qty=3, material="PLA", color="서로다른3색",
         notes=f"내부 100×60 mm, 바닥 {TRAY_FLOOR} mm, 자리 표시용 턱 {TRAY_LIP} mm. 3가지 색을 각각 한 개씩. "
               "얇고 넓어 모서리가 들뜨기 쉬우므로 넓은 테두리(5 mm 이상)를 붙여 출력."),
    Part("18", "guide", "벨트_가장자리가이드", (GUIDE_LENGTH, GUIDE_THICKNESS, GUIDE_HEIGHT),
         qty=2, material="PLA", orientation=BACK,
         notes="홈 없는 바깥면을 출력 바닥에 놓음. 19 mm 폭 × 약 1 mm 두께 아크릴 양면 폼테이프를 "
               "100 mm 길이로 잘라 홈에 부착. 바닥은 날개 윗면에 얹고 벨트 위 +8±1.5 mm 확인. 뒤집기 받침 구간 제외."),
    *(Part("20", "cradle", f"벨트_{side}_크래들",
           (CRADLE_INNER_WIDTH + 2 * CRADLE_WALL, depth, lift + CRADLE_RIM), value=lift, fill=20,
           notes="안쪽 폭 112 mm. 턱마다 약 6 mm 폼 스트립을 나사·날개가 없는 위치에 붙여 유격 제거. "
                 f"받침 위 심으로 벨트 윗면을 75 mm에 맞춤. 바닥 {CRADLE_BOLT_FLOOR} mm·Ø{CRADLE_CBORE_D:g} 카운터보어, "
                 f"M4×{M4_BOLT} 고정홀 2개.")
      for side, depth, lift in zip(("높은쪽", "낮은쪽"), CRADLE_DEPTH, CRADLE_LIFT)),
    *(Part("20", "shim", f"벨트_심{height:.1f}", (100, 23, height), qty=2,
           value=height, layer_height=0.25, notes="각 끝단에서 조합해 사용. 파일의 총 두께 유지.")
      for height in SHIMS),
)
