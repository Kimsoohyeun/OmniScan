"""일렬 배치(workcell_line.yaml)에서 Stage 1~3을 이어 보는 흐름 (창 없이 실행). flow.py의 부품을 그대로 쓰고 배치에 따라 바뀌는 동작만 다시 쓴다.

실행: python sim_isaac/flow_line.py              (영상을 찍으면 약 30분, --no-movie면 약 20분)
      python sim_isaac/flow_line.py --boxes 1    (스캔 지점에서 하나만 판정하고 끝내기)
      python sim_isaac/flow_line.py --only pile2 (Stage 1 없이 그 박스를 스캔 지점에 놓고 Arm 2 동작만 보기)
결과: sim_isaac/out/flow_line/ 에 사건 기록(log.jsonl), 카메라 영상, 자동 라벨, 영상(gif/) (집기 기록 dataset/은 --record-picks일 때만)

순서
  Stage 1  쌓인 더미가 벨트에 실려 와 멈춘 상태에서 시작한다. Arm 1이 밀고 집어 한 층, 한 줄로 늘어놓는다:
           길이 방향을 벨트 방향에 맞추고, 박스마다 벨트 방향 구간이 겹치지 않게 한다 (스캔 지점에 한 번에 하나만 오게).
           Arm 1이 닿는 구간에 자리가 모자라면 벨트를 조금 움직여 뒤쪽에 자리를 만든다
  Core     벨트가 줄의 맨 앞 박스를 스캔 지점까지 옮기고 멈춘다. Arm 2가 손목 카메라로 윗면 바코드와 외관을 본다
  Stage 2  윗면에서 못 읽으면 팔을 박스 너머로 뻗어 먼 쪽(Arm 2 반대쪽) 면을 뒤돌아본다. 바코드 면을 위로 맞춘다:
           Arm 2가 박스를 뒤집기 받침(벨트 앞쪽 가장자리의 고정 판)에 올려 쥐고 자기 쪽으로 굴리면, 먼 쪽 긴 옆면이 위로 온다.
           먼 쪽 면에서 못 읽었어도 굴리면 바닥면이 먼 쪽으로 오므로, 되풀이하면 세 번 안에 긴 면 넷을 다 본다.
           Arm 2 쪽 면은 카메라가 자기 어깨에 걸려 바로 볼 수 없고, 정면에서는 손목이 한 방향으로만 놓을 수 있어 180도 돌려 놓지도 못한다.
           속 물건이 쏠려 받침에서 기울일 수 있는 각 안에 넘어가지 않으면, 스캔 지점에서 90도씩 두 번 놓아 180도 돌린 뒤
           반대쪽 면부터 굴린다 (쏠린 쪽이 바뀌어 넘어가는 각이 작아진다).
           굴린 박스는 다시 집어 스캔 지점 가운데에 놓고 윗면을 읽는다. 끝면(박스의 짧은 두 면)은 굴려 올릴 수 없다.
           판정 전에 손목 카메라로 아직 보지 못한 바닥면·끝면이 있으면 Arm 2가 박스를 집어 벨트 밖 고정 검사 카메라(inspect, 위를 봄)
           위에 들고 그 면들을 보여 준 뒤 스캔 지점 가운데에 다시 놓는다. 끝면·바닥면 바코드가 여기서 읽히면 그 값으로 판정한다
  판정     정상이면 다음 박스를 옮길 때 벨트 끝으로 나간다 (바코드 면이 위)
  Stage 3  예외면 Arm 2가 턴테이블에 놓고 돌아간다. 턴테이블 전용 고정 RGB 카메라가 30도씩 12방향을 찍는 동안 두 팔은 줄의 다음 박스를
           처리한다 (팔이 카메라 화면의 턴테이블 자리를 가리면 그 각도는 기다렸다 찍는다). 자동 라벨은 같은 각도의 빈 턴테이블과의
           색 차이로 만든다. 신상품은 등록한 뒤, 턴테이블에서 바코드를 읽어 정정된 박스는 그 바코드를 붙여 둔 채로 Arm 1이 벨트 상류의
           빈자리에 다시 올린다. 다시 줄을 따라 스캔 지점에 와서 판정을 받는다 (등록이 됐는지 흐름 안에서 확인된다).
           나머지(파손, 바코드 훼손, 보류)는 유형별 트레이로 옮긴다. 다시 올린 박스가 또 예외면 트레이로 보낸다 (되풀이하지 않는다)
  파손     손목 카메라와 고정 검사 카메라로 본 면을 편 영상을 같은 상품, 같은 면 크기, 같은 보는 방향(up/side/inspect)의
           등록 사진과 자리별로 비교해 바뀐 자리가 컬러 면은 1%, 흑백 면은 0.5%를 넘으면 파손으로 본다 (surface_check)

가정 (flow.py의 가정에 더해)
  - 두 팔은 차례로 움직인다. 실물에서는 Arm 2가 스캔 지점을 처리하는 동안 Arm 1이 다음 더미를 풀 수 있다
  - 손목 카메라 영상을 펼 때와 굴린 결과를 확인할 때 박스 자세는 정답값을 쓴다. 손목 카메라 초점은 10~20cm에 맞는다고 본다
  - 턴테이블 카메라는 RGB 카메라라 자동 라벨은 색 차이로 만든다. 깊이 차이 라벨의 IoU는 깊이 카메라를 썼을 때의 비교용으로만 남긴다
  - 외관 비교는 위 카메라(깊이)로 잰 박스 크기가 맞는 상품끼리만 한다. 크기는 정답값을 쓴다
  - 다시 올린 박스는 벨트 위에서 위치로 추적한다고 본다 (턴테이블에서 읽은 바코드를 그 박스에 붙여 둔다)
  - 벨트 끝으로 나간 박스는 다음 공정으로 넘어간 것으로 보고 책상 구석으로 옮긴다
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import pickle
import sys
import time
from dataclasses import replace
from typing import NamedTuple
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.append(_HERE)


def _line_argv(argv: list[str]) -> list[str]:
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config", default="workcell_line.yaml")
    _pre.add_argument("--out", default="")
    _pre.add_argument("--perception", choices=("gt", "mask", "model"), default="gt")
    _pre.add_argument("--weights", default="")
    _pre_args, _ = _pre.parse_known_args(argv)
    if "--config" not in argv:  # flow를 불러오기 전에 정해야 결과 폴더가 out/flow_line이 된다
        argv = argv + ["--config", "workcell_line.yaml"]
    if not _pre_args.out and _pre_args.perception != "gt":
        _stem = Path(_pre_args.config).stem.removeprefix("workcell_")
        argv = argv + ["--out", str(Path(__file__).resolve().parent / "out" / f"flow_{_stem}_{_pre_args.perception}")]
    return argv


if __name__ == "__main__":
    _cli_argv = _line_argv(sys.argv[1:])
    sys.argv[1:] = _cli_argv
    # 명령줄에서는 영상·수치 모듈보다 먼저 SimulationApp을 시작한다.
    from isaac_cell import LineCell as _CliCell

if __package__:
    from . import flow
    from .flow import CLEAR_ABOVE, CLOSED, DROPPED_WHY, FIXED_GAP, MATCH_THRESHOLD, OPEN_GAP, CameraDown, decode, flatten_face, log, person_why, save
else:
    import flow
    from flow import CLEAR_ABOVE, CLOSED, DROPPED_WHY, FIXED_GAP, MATCH_THRESHOLD, OPEN_GAP, CameraDown, decode, flatten_face, log, person_why, save
if __name__ == "__main__":
    flow.configure_cli(_cli_argv)
    flow.open_log()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import perception as perc  # noqa: E402
from lift_rgbd import check_lift, side_boxes  # noqa: E402
from incline import belt_center, flip_edge_y, input_area, resting_z  # noqa: E402
from stage1_feedback import landed_on_belt, lifted_body  # noqa: E402
from stage1_plan import BELT_MOVE_MARGIN, DEFAULT_PUSH_LOOKAHEAD, FORK_HEIGHT, Stage1Planning, Tracks, stall_action, x_span, LINE_GAP, LINE_GAP_TIGHT, LINE_GAP_OK, YAW_OK, SLOT_MIN_X, PILE_MAX_TILT  # noqa: E402
from arm_stands import LEGACY_WIDTH, stand_blocks  # noqa: E402
from stand_motion import StandMotion  # noqa: E402
from arm_motion import PARK_GRIPPER_DEG, Unreachable, park_q  # noqa: E402
from box_ledger import FOOTPRINT_MARGIN_MM  # noqa: E402
from belt_split import END_MARGIN, BeltSplit  # noqa: E402
from place_path import BELT_CLEAR  # noqa: E402
from normal_spot import CLEAR, RELEASE_MORE, Held, SpotPlanner, gaps  # noqa: E402
from box_model import FACES, barcode_scale, ean13  # noqa: E402
from cell_logic import FACE_KO, LOOK, MAX_TILT, Box, Tray, _sep_axis_overlap, covered, face_frame, face_normal, face_toward, grasps, grip_depth, judge, moved, project, rollable_faces, view_pose  # noqa: E402
from cell_port import Ask, Check, LineCellPort, Unconfirmed, Verdict  # noqa: E402
from config import OUT as OUT_ROOT, known_products, load_config, product_size  # noqa: E402
from inspect_view import BLOCKED_AREA, inspect_blockage  # noqa: E402
from PIL import Image  # noqa: E402
from prescan import PrescanROI, run_prescan  # noqa: E402
from real.wrist_mask import load_wrist_mask, save_wrist_mask, wrist_mask_key  # noqa: E402
from so101 import GRIP_DEPTH, rot_z  # noqa: E402
from stage2_logic import (  # noqa: E402
    INSPECT_MATCH_THRESHOLD,
    TopCameraGuesser,
    barcode_read_face,
    exit_place_x,
    harvest_normal_views,
    resolve_color_appearance,
    run_find_barcode,
    run_one_grip_flow,
    update_handling_cards,
)
from surface_check import EDGE_PX, EDGE_PX_SIDE, area_limit, damage_score, is_damaged, is_unusable_image, summarize_faces_damage  # noqa: E402
from tracked_cell import DEFAULT_BELT_ERROR_MM, DEFAULT_BELT_ERROR_RATIO  # noqa: E402

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)
from sim_isaac.handling import BoxPose, load_cards, plan_handling  # noqa: E402
from sim_isaac.vision.extractors import is_monochrome, normalize_camera_mode, to_grayscale_rgb  # noqa: E402
from sim_isaac.vision.harvest import BarcodeHarvester, format_product_label  # noqa: E402

_extra = argparse.ArgumentParser()
_extra.add_argument("--only", help="Stage 1 없이 이 박스를 스캔 지점에 놓고 Arm 2 동작만 본다 (예: pile2)")
_extra.add_argument("--no-movie", action="store_true", help="영상(GIF)을 찍지 않는다")
_extra.add_argument("--perception", choices=("gt", "mask", "model"), default="gt",
                    help="Stage 1 박스 인지 방식: gt(정답값), mask(정답 분할+잡음 깊이), model(Mask R-CNN+잡음 깊이)")
_extra.add_argument("--weights", default="", help="분할 모델 가중치 경로 (기본 out/seg/model_v2.pt)")
_extra.add_argument("--save-rgbd", action="store_true", help="실물과 대조할 상부 RGB, 깊이, 분할 마스크 저장")
_extra.add_argument("--no-push", action="store_true",
                    help="KPI 조건 (나) 바로 집기: Stage 1에서 밀기를 하지 않고 이웃을 무시한 집기 후보 중 덜 겹치는 것부터 시도")
_extra.add_argument("--human-remove", action="store_true",
                    help="KPI 사람 개입 규칙: 한 박스 2회 집기 실패 또는 stuck 시 사람이 박스 하나를 치우고 이어 감")
_extra.add_argument("--stage1-only", action="store_true",
                    help="Stage 1이 끝나면 판정 단계로 가지 않고 끝낸다")
_extra.add_argument("--baseline", action="store_true",
                    help="KPI 조건 (가) 개입 없음: Arm 1 쉬고, 스캔 지점 위 카메라로 벨트를 계속 돌리며 바코드 판독")
_extra.add_argument("--push-lookahead", type=int, default=DEFAULT_PUSH_LOOKAHEAD,
                    help="Stage 1에서 바로 집기가 늘어나는 밀기가 없을 때 몇 수 더 내다볼지 (기본 %(default)d: 준비 밀기까지 찾음, 0: 이전 밀기 규칙)")
_extra.add_argument("--grasp-clear", default="",
                    help="집기 때 박스 면에서 비어 있어야 할 폭 '고정,움직이는' mm (기본 20,30). 움직이는 쪽을 줄이면 그만큼 덜 벌리고 내려간다")
_extra.add_argument("--push-model", default="",
                    help="Arm 1 밀기 후보에 순위를 매길 학습 모델 (push_learn.py train 결과). 규칙 검사를 통과한 후보 안에서만 고른다")
extra = _extra.parse_args([])
args = flow.args


def configure_cli(argv: list[str]) -> None:
    global args, extra
    argv = _line_argv(argv)
    flow.configure_cli(argv)
    flow.open_log()
    args = flow.args
    extra, _ = _extra.parse_known_args(argv)


if __name__ == "__main__":
    args = flow.args
    extra, _ = _extra.parse_known_args(_cli_argv)


# 판정이 끝난 박스의 가운데가 여기를 지나면 벨트 끝에서 다음 공정으로 넘어간 것으로 본다 (belt.exit_by: center, 기본).
# exit_by: whole이면 벨트 오차를 빼고도 박스 전체가 벨트 끝을 넘을 만큼 움직여야 나간 것으로 본다. 실물에서 쓴다
EXIT_X = 185.0
ASIDE_PAN = {"arm1": 45.0, "arm2": -20.0}  # 턴테이블을 다른 팔이 쓸 때 비켜 두는 어깨 각. 옮기는 팔의 관절과 박스가 다른 팔의 링크 축
# (손가락 끝까지)에서 37mm → 83~85mm. 처음에 고른 Arm 1 -45는 손가락 끝을 경로 쪽으로 내밀어 10mm였고, 실제로 옮기던 박스를 떨어뜨렸다
MOVING_PAD_OUT = 18.0  # 움직이는 턱 패드가 턱 안쪽 면보다 바깥으로 나온 폭 16.5mm + 여유 1.5mm (폭+20으로 벌리면 면에서 30.5mm, open_gap)
PLATE_MAX_TILT = math.radians(20.0)  # 뒤집기 받침 근처의 박스를 다시 집을 때 받아들이는 기운 각 (그 밖은 cell_logic.MAX_TILT 15도)
REINDUCT_MAX_X = -20.0  # 턴테이블에서 Arm 1이 벨트에 바로 올릴 때의 최대 x. 더 하류로 가면 Arm 2 베이스·팔과 닿아 떨어뜨렸다 (seed 5, 17)
TRAY_ARM = {"new_product": "arm1", "item_damage": "arm2", "barcode_damage": "arm2"}
ROLL_DEPTH = 18.0  # 굴릴 때 잡는 깊이 (윗면에서 손끝까지). 얕을수록 손가락이 받침에 닿기 전까지 더 기울일 수 있다
ROLL_TIP = 16.0  # 굴릴 때 손끝을 둘 박스 바닥 위 높이 (낮은 박스). 높을수록 손가락이 받침에 늦게 닿는다
MIN_ROLL_DEPTH = 10.0  # 굴릴 때 가장 얕게 잡는 깊이
# 굴릴 수 있는 각이 무게중심이 가운데일 때 넘어가는 각보다 이만큼 커야 굴린다. 그리퍼는 목표보다 2도쯤 덜 기운 채 놓고,
# 넘어가는 각을 5도 넘겨 놓은 박스(높이 25, 폭 30)는 두 번 다 제자리로 돌아왔고 10도 넘겨 놓은 박스(30x30)는 네 번 중 세 번 넘어갔다
ROLL_MARGIN = 8.0
ROLL_SPEED = 60.0  # 굴리는 각속도 (도/초)
ROLL_OPEN_WAIT = 0.2  # 굴린 끝에서 손을 연 뒤 다 열릴 때까지 기다리는 시간 (초)
ROLL_RETRACT_AWAY = 15.0  # 놓은 뒤 손을 뺄 방향: 그리퍼 축(박스 위쪽 축)에서 가까운 면 바깥으로 기울인 각 (도).
# 축을 따라만 빼면 면에 붙은 고정 손가락이 박스를 67도에서 60도로 끌어 되돌렸다 (seed 2 납작 박스)
ROLL_RETRACT_MORE = 12.0  # 잡은 깊이보다 이만큼 뺀다. 굴릴 수 있는 각은 이 자세에 팔이 닿는지로 정해진다. 깊이+5mm에서 멈추면
# 손가락 끝이 박스가 넘어가는 길에 남아 72도(높이 25)와 69도(높이 40, seed 1 정육면체)로 기댄 박스를 받쳤고, 팔이 대기 자세로
# 돌아가며 박스를 되돌렸다. 박스를 1도 덜 기울이더라도 끝까지 빼는 편이 낫다
PLATE_GAP = 35.0  # 받침에 놓은 박스의 가까운 아래 모서리와 경사가 시작하는 자리(incline.flip_edge_y) 사이. 팔에서 멀수록 더 기울일 수 있지만(경사 12도에서
# 30이면 높이 40 박스 64도, 35면 65도, 40이면 66도) 경사판은 멀수록 높아져 박스를 든 채 위에서 내려올 여유가 준다 (40이면 35mm)
PLATE_GAP_TALL = 30.0  # 높이가 40mm를 넘는 박스(끝면으로 선 50mm 박스). 35면 놓을 때 위로 들 여유가 35mm로 준다
PLATE_GAP_LOW = 40.0  # 높이 32mm 이하 박스(눕힌 납작 박스 25, 작은 박스 30). 들고 내려올 여유가 남아 더 멀리 놓고 2도 더 굴린다
# 속 물건을 무작위로 3000번 뽑으면 바닥에 깔린 속 물건 때문에 첫 굴리기의 넘어가는 각은 중앙값 51도, 95%가 62도 아래다.
# 그보다 큰 박스도 180도 돌려 반대로 굴리면 거의 모두 63도 안에서 넘어간다 (turn_around)
VIEW_CLEAR = 8.0  # 손목 카메라로 볼 때 그리퍼와 카메라가 박스에서 떨어져 있어야 하는 거리
VIEW_DISTS = (140.0, 160.0, 180.0, 200.0, 220.0)  # 손목 카메라와 보는 면 사이 거리 후보
VIEW_AIMS = ((0.5, 0.5), (0.5, 0.62), (0.5, 0.72), (0.5, 0.8), (0.35, 0.7), (0.65, 0.7))  # 보는 점을 둘 화면 자리 (손가락이 위쪽에 있어 아래로)
LONG_FACES = ("top", "bottom", "side", "side2")  # 굴려서 위로 올릴 수 있는 면 (끝면 front, back은 안 된다)
SIDE_VIEWS = ("far", "near", "plus_x", "minus_x")  # 윗면에서 못 읽으면 보는 면 (볼 자세가 있으면). 5축은 대개 far만 풀린다
GIF_STYLE = {  # 이름 앞부분 -> (가로 픽셀, 한 장 시간 ms, 최대 장 수, 장을 건너뛰면 그만큼 길게 보여 실제 속도를 지킬지)
    "overview": (480, 80, 160, False), "line": (480, 100, 120, False), "flip": (480, 66, 80, True), "wrist": (400, 100, 80, True),
    "table": (400, 100, 80, True),
}
DB_CACHE_VERSION = 8  # setup_db에서 찍는 자세나 편 영상 만드는 법을 바꾸면 올린다 (앞 실행의 등록 사진 캐시를 버린다)


def view_kind(which: str) -> str:
    """손목 카메라로 본 방향: 위에서(up) 또는 비스듬히 옆에서(side). 파손 검사는 같은 방향에서 찍은 등록 사진끼리 비교한다."""
    return "up" if which == "up" else "side"


FLAT_MARGIN = 6 * 8  # flow.flatten_face가 면 둘레에 남기는 여백 (6mm, 8px/mm). 파손 검사에서는 잘라 낸다
SPOT_FULL_WHY = "정상 상자를 놓을 자리가 찼습니다. 검사 카메라 앞 테이프 안의 상자를 모두 치워 주세요."
REMOVE_WHY = {  # 사람을 부르는 까닭(결과에 적는 말의 일부) -> 사람이 읽을 말
    "이중 들림": "상자를 들 때 이웃 상자까지 함께 들렸습니다",
    "집기 2회 실패": "상자를 두 번 집어 보았지만 잡히지 않습니다",
    "회 초과": "상자를 여러 번 옮겨도 줄을 맞추지 못했습니다",
    "밀기만 4번 이어짐": "상자를 네 번 밀어도 집을 수 있게 떨어지지 않습니다",
    "계획 시간 초과": "상자를 옮길 방법을 제시간에 찾지 못했습니다",
    "Arm 1 stuck": "Arm 1이 상자를 집을 수도 밀 수도 없습니다",
    "자리": "상자를 옮겨 놓을 빈자리가 없습니다",
}
ROOM_PUSH_LIMIT = 8  # 놓을 자리를 내려고 같은 상자들을 잇달아 미는 횟수 한도. 이 뒤로는 옮겨 두거나 사람을 부른다 (모의 셀 더미의 최대는 4번)
TABLE_WAIT_MAX = 10.0  # 팔이 턴테이블 화면을 이만큼(초) 넘게 가리면 기다리지 않고 찍는다
flow.TRAYS = {"new_product": "new_product", "barcode_damage": "barcode_damage", "item_damage": "item_damage", "hold": "barcode_damage"}
NO_WALLS = Tray(1e4, -1e4, -1e4)


class Movie:
    """영상(GIF)용으로 한 시점을 일정한 간격(틱)으로 찍어 out/flow_line/movie/<이름>/ 에 jpg로 저장한다."""

    def __init__(self, cell, name: str, cam: str, every: int, res=(640, 360)) -> None:
        self.cell, self.cam, self.every, self.res = cell, cam, every, res
        self.folder = flow.OUT / "movie" / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.count = len(list(self.folder.glob("*.jpg")))
        self.ticks = 0

    def on_tick(self) -> None:
        self.ticks += 1
        if self.ticks % self.every == 0:
            self.grab()

    def grab(self) -> None:
        rgb = self.cell.shoot(self.cam, subframes=2, res=self.res)["rgb"]
        cv2.imwrite(str(self.folder / f"{self.count:05d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.count += 1


class TableJob:
    """턴테이블을 30도씩 돌리며 고정 카메라로 12방향을 찍는 일. 셀의 틱마다 한 걸음씩 나아가, 그동안 팔은 다른 일을 한다.
    팔이 화면의 턴테이블 자리를 가리면 그 각도는 비킬 때까지(최대 TABLE_WAIT_MAX초) 기다렸다 찍는다."""

    def __init__(self, line, name: str, verdict: dict, feature: np.ndarray, flats: list) -> None:
        self.line, self.name, self.verdict, self.feature, self.flats = line, name, verdict, feature, list(flats)
        self.inspect_s = line._inspect_capture_s
        self.views: list[dict] = []
        self.done, self.waited, self.movie = False, 0, None
        self.identity_changed = False
        self.start = self.end = line.cell.ticks
        self.picks0, self.scanned0 = line.stats["picks"], line.stats["scanned"]
        b = line.cell.box(name)
        self.height = float(b.dims[2]) + 15
        self.roi_h = float(b.dims[2]) + 6.0
        self.roi_r = min(line.cfg["turntable"]["diameter"] / 2 + 5.0, math.hypot(*b.dims[:2]) / 2 + 15.0)
        self.hull = line.table_hull(self.height)
        self.steps = self._run()

    @property
    def seconds(self) -> float:
        return (self.end - self.start) / 60

    def on_tick(self) -> None:
        if self.done:
            return
        try:
            next(self.steps)
        except StopIteration:
            self.done, self.end = True, self.line.cell.ticks

    def _turn(self, degrees: float):
        cell = self.line.cell
        start = cell.turn_angle
        for i in range(1, 61):
            u = i / 60
            cell.turn_to(start + degrees * u * u * (3 - 2 * u))
            yield
        cell.turn_angle = start + degrees

    def _run(self):
        for k in range(12):
            if k:
                yield from self._turn(30)
            for _ in range(30):  # 박스가 멈추기를 기다린다
                yield
            waited = 0
            while waited < TABLE_WAIT_MAX * 60 and self.line.table_blocked(self.hull):
                waited += 1
                self.waited += 1
                yield
            self.views.append(self.line.table_shot(self.name, k, self.roi_h, self.roi_r))
        yield from self._turn(30)  # 한 바퀴를 채워 처음 각도로 (빈 턴테이블 사진과 각도가 맞는다)


def make_gifs() -> list[str]:
    """찍어 둔 영상 폴더마다 GIF를 만든다. 너무 길면 장을 건너뛴다.
    렌더 잡음 때문에 장마다 색이 조금씩 달라 GIF가 커지므로, 여러 장에서 뽑은 128색 공통 팔레트로 디더링 없이 줄인다."""
    made = []
    root = flow.OUT / "movie"
    if not root.exists():
        return made
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(folder.glob("*.jpg"))
        if len(files) < 3:
            continue
        width, ms, most, realtime = next(v for k, v in GIF_STYLE.items() if folder.name.startswith(k))
        step = max(1, math.ceil(len(files) / most))
        frames = []
        for f in files[::step]:
            im = Image.open(f).convert("RGB")
            frames.append(im.resize((width, round(im.height * width / im.width)), Image.LANCZOS))
        samples = frames[:: max(1, len(frames) // 6)][:6]
        board = Image.new("RGB", (width, frames[0].height * len(samples)))
        for i, im in enumerate(samples):
            board.paste(im, (0, i * frames[0].height))
        palette = board.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
        out = flow.OUT / "gif" / f"{folder.name}.gif"
        out.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=ms * step if realtime else ms, loop=0, optimize=True)
        made.append(f"{out.name} ({len(frames)}장, {out.stat().st_size / 1e6:.1f}MB)")
    return made


class InspectionInvalidated(RuntimeError):
    """판정에 쓰던 상자 이름을 다시 확인해야 한다."""


class WristRefPose(NamedTuple):
    """스캔 지점에서 손목 카메라로 찍을 등록 자세 하나."""

    product: int
    box_key: str
    barcode_face: str
    size: tuple[float, float, float]
    pose_index: int
    roll: float
    turn: float
    height: float
    gallery: bool
    up_has_barcode: bool
    far_has_barcode: bool

    @property
    def step_id(self) -> str:
        return f"wrist:{self.product}:{self.box_key}:{self.pose_index}"

    @property
    def expected_dims(self) -> tuple[float, float, float]:
        l, w, h = self.size
        horiz = (l, w) if abs(math.cos(self.roll)) > 0.5 else (l, h)
        a, b = sorted(horiz, reverse=True)
        return (float(a), float(b), float(self.height))


class InspectRefPose(NamedTuple):
    """아래 검사 카메라로 찍을 등록 면 하나."""

    product: int
    box_key: str
    barcode_face: str
    face: str
    size: tuple[float, float, float]
    has_barcode: bool

    @property
    def step_id(self) -> str:
        return f"inspect:{self.product}:{self.box_key}:{self.face}"


def reference_photo_plan(cfg: dict, known: tuple[int, ...] | None = None) -> tuple[list[WristRefPose], list[InspectRefPose]]:
    """등록 사진 촬영 순서(손목 카메라 자세 + 검사 카메라 면)를 만든다. 시뮬레이션과 실물이 같은 계획을 쓴다."""
    products = tuple(known_products(cfg) if known is None else known)
    wrist_poses: list[WristRefPose] = []
    inspect_poses: list[InspectRefPose] = []
    has_inspect = "inspect" in (cfg.get("cameras") or {})
    for p in products:
        size = tuple(float(v) for v in product_size(cfg, p))
        has_s = size[1] != size[2]
        raw = [
            (f"ref{p}", "top", 0.0, 0.0, size[2], True, True, False),
            (f"ref{p}s", "side", math.pi / 2, 0.0, size[1], True, True, False),
            (f"ref{p}", "top", math.pi, 0.0, size[2], False, False, False),
            (f"ref{p}", "top", math.pi / 2, 0.0, size[1], False, False, True),
            (f"ref{p}", "top", -math.pi / 2, 0.0, size[1], False, False, False),
            (f"ref{p}s", "side", 0.0, math.pi, size[2], False, False, True),
        ]
        idx = 0
        for box_key, bar_face, roll, turn, height, gallery, up_bar, far_bar in raw:
            if box_key.endswith("s") and not has_s:
                continue
            wrist_poses.append(WristRefPose(p, box_key, bar_face, size, idx, roll, turn, height, gallery, up_bar, far_bar))
            idx += 1
    if has_inspect:
        for p in products:
            size = tuple(float(v) for v in product_size(cfg, p))
            has_s = size[1] != size[2]
            has_e = len(set(size)) > 1 and barcode_scale(size[1], size[2]) is not None
            items = [(f"ref{p}", "top", "top", True), (f"ref{p}", "top", "bottom", False), (f"ref{p}", "top", "front", False)]
            if has_e:
                items.append((f"ref{p}e", "front", "front", True))
            if has_s:
                items.append((f"ref{p}", "top", "side", False))
                items.append((f"ref{p}s", "side", "side", True))
            for box_key, bar_face, face, has_bar in items:
                inspect_poses.append(InspectRefPose(p, box_key, bar_face, face, size, has_bar))
    return wrist_poses, inspect_poses


class _SimReferencePlacer:
    """시뮬레이션 기본 등록 촬영: 상자를 순간 이동해 찍고 보관 자리로 돌린다."""

    def __init__(self, line: "LineFlow") -> None:
        self.line = line
        self._r_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])

    def capture_wrist(self, pose: WristRefPose, shoot_fn) -> dict | None:
        cell = self.line.cell
        if pose.box_key not in cell.meta:
            return None
        sx, sy = self.line.scan_xy
        cell.teleport(pose.box_key, (sx, sy, self.line.z0 + pose.height / 2 + 1), self.line.scan_yaw + pose.turn, pose.roll)
        cell.wait(0.4)
        shot = shoot_fn(pose.box_key)
        bar_face = cell.meta[pose.box_key]["barcode"]
        ref_items = [(view, flat, face == bar_face) for face, view, flat, _ in shot["flats"]]
        cell.teleport(pose.box_key, cell.parking(cell.park_slot[pose.box_key]), math.radians(cell.parking_yaw))
        return {"feature": shot["feature"], "ref_items": ref_items}

    def capture_inspect(self, pose: InspectRefPose, shoot_fn) -> dict | None:
        cell = self.line.cell
        if pose.box_key not in cell.meta:
            return None
        cam = cell.camera_model("inspect")
        face_at = cam["eye"] + np.array([0.0, 0.0, 140.0])  # 검사 카메라 위 140mm (초점 범위 가운데)
        c, n, u, _ = face_frame(pose.face, pose.size)
        v = np.cross(n, u)
        rot = self._r_down @ np.column_stack([u, v, n]).T
        cell.teleport_pose(pose.box_key, face_at - rot @ c, rot)
        cell.tick()  # 1/60초 동안 약 1.4mm 내려오며 렌더 자세가 반영된다
        shot = shoot_fn(pose.box_key, pose.face)
        b = shot["box"]
        if np.linalg.norm(b.center[:2] - cam["eye"][:2]) > 10:
            raise RuntimeError(f"setup_db: {pose.box_key}이 검사 카메라 위로 옮겨지지 않았다 ({b.center})")
        cell.teleport(pose.box_key, cell.parking(cell.park_slot[pose.box_key]), math.radians(cell.parking_yaw))
        return shot


class LineFlow(Stage1Planning, flow.Flow):
    plan_log = staticmethod(log)

    cell: LineCellPort

    spot: SpotPlanner | None = None  # 정상 상자를 놓는 책상 위 구역. None이면 벨트 끝으로 내보낸다

    @staticmethod
    def _make_cell(cfg: dict) -> LineCellPort:
        from isaac_cell import LineCell

        return LineCell(cfg)

    def __init__(self, cfg: dict, cell: LineCellPort | None = None, *, defer_load: bool = False) -> None:
        self.basic = cfg.get("equipment_profile") == "basic"
        if self.basic and (not extra.stage1_only or extra.baseline or extra.only or extra.human_remove or extra.no_push):
            raise ValueError("기본 구성은 --stage1-only 단독으로 실행하세요 (sim2real.py basic).")
        super().__init__(cfg, cell)
        self.tray = Tray(1e4, self.z0, self.z0)  # 벽이 없는 벨트. 밀어도 되는 범위는 push_options에서 따로 정한다
        self.scan_yaw = 0.0  # 스캔 지점에서는 길이 방향이 벨트 방향 (막대가 검사 카메라 쪽으로 뻗는다)
        self.slot_name = "스캔 지점"
        self.scan_xy = np.array(cfg["scan_slot_xy"], float)
        if "inspect" in cfg["cameras"]:
            ins = cfg["cameras"]["inspect"]
            ix, iy = float(ins["eye"][0]), float(ins["eye"][1])
            plate_top = self.z0 + float(ins.get("plate_z", 0.0))
            self.show_hub = (ix, iy)
            self.show_keep_above = plate_top + 15.0
            self.show_grid = (np.arange(ix - 30, ix + 31, 15.0), np.arange(iy - 30, iy + 31, 15.0),
                              np.arange(plate_top + 45, plate_top + 205, 15.0))
            self.show_pose_kw = {"min_px": 3.0, "min_dist": 110.0, "max_roll": 90.0}
        else:
            self.show_hub = tuple(self.scan_xy)
            ax, ay = cfg["arm2"]["axis_xy"]
            self.show_grid = (np.arange(ax - 100, ax + 101, 15.0), np.arange(ay - 210, ay - 9, 20.0),
                              np.arange(self.z0 + 50, self.z0 + 270, 15.0))
        self.done: set[str] = set()  # 판정이 끝나 벨트 끝으로 나갈 박스
        self.buffered: list[tuple[str, str | None]] = []  # 다시 올리려고 신상품 트레이에 잠시 둔 박스 (이름, 까닭)
        self._active_inspections: dict[str, bool] = {}  # 진행 중 지역 판정을 취소해야 하는지
        self._pending_exits: dict[str, int] = {}  # 상자별 결과 목록의 배출 대기 위치
        self.finished: set[str] = set()  # 벨트를 떠났거나 격리된 박스
        self.leaving: list[str] = []  # 이번 이동에 벨트 끝을 지났지만 나간 것을 아직 확인하지 않은 박스
        self._exit_slack: dict[str, float] = {}  # 판정이 끝난 박스 -> 지금까지의 이동에서 덜 갔을 수 있는 거리의 합(mm)
        self.tray_box: dict[str, str] = {}  # 격리 트레이 -> 거기 격리해 둔 박스
        self.spot_boxes: dict[str, Box] = {}  # 책상 위 정상 자리에 놓은 박스 -> 놓고 나서 본 자세
        if cfg.get("normal_spot"):
            self.spot = SpotPlanner(cfg, self.cell.arms["arm2"].kin, self.grip_offset)
            self.stats |= {"spot_placed": 0, "spot_emptied": 0, "spot_emptied_boxes": []}
        self.pick_fails: dict[str, tuple[int, np.ndarray]] = {}  # 박스 -> (이 자리에서 집기 실패한 횟수, 그때 위치)
        self.step = 0
        self.stats |= {"line_picks": 0, "belt_moves": 0, "scanned": 0, "rolls": 0, "roll_fails": 0, "roll_unsure": 0, "wrist_shots": 0, "misplaced": 0, "straightened": 0,
                       "end_reads": 0, "unrollable": 0, "replaced": 0, "handed_off": 0, "tray_emptied": 0, "tray_emptied_boxes": []}
        self._inspect_dirty = False
        self._inspect_blocked = False
        self._inspect_view_unusable = False
        self._unusable_faces: tuple[str, set[str]] | None = None
        self._last_wrist_unusable = False
        if "inspect" in cfg["cameras"]:
            self.stats |= {"inspect_checks": 0, "inspect_blocked": 0, "inspect_cleared": 0, "inspect_check_s": 0.0}
        self.belt_start = cfg["belt"]["center_x"] - cfg["belt"]["length"] / 2
        self.kinematics = {n: a.kin for n, a in self.cell.arms.items()}
        self.stands = stand_blocks(cfg, "arm1") + stand_blocks(cfg, "arm2")
        self.stand_motions = {n: StandMotion(cfg, n, kin, self.stands) for n, kin in self.kinematics.items()} if self.stands else {}
        self.stand_keep_out = [b.keep_out(CLEAR) for b in self.stands]
        self.slot_xs = self.slot_band()
        self.table_cam = "table"
        self.views: dict = {}
        self._hidden = None
        self.roll_limits: dict = {}
        self.wrist_color_mode = "color"
        if not self.basic:
            self.wrist = cfg["cameras"]["wrist"]
            self.wrist_color_mode = normalize_camera_mode(self.wrist.get("color_mode", "color")) or "color"
            self.body, self.own = self.arm2_body()
            if cfg.get("arm_stands") is None:
                legacy = stand_blocks(cfg, "arm2", self.kinematics["arm2"].base)[0]
                self.riser = legacy.keep_out(4)
            self.roll_limit(40.0, 40.0)
        self.cell.movies = []
        self.cell.jobs = []
        self.clips = 0
        self.ref_flats: dict = {}  # (상품, 보는 방향 up/side/inspect, 편 면 영상 크기, 바코드 유무) -> 등록 사진 (파손 검사용, 여백을 잘라 낸 것)
        self.last_flat: np.ndarray | None = None  # 손목 카메라로 마지막에 편 윗면
        self.seen_flats: tuple[str, list] | None = None  # (박스, [(면, 보는 방향, 편 영상, 바코드 읽힘 여부)]): 판정할 박스에서 본 면들
        self.table_job: TableJob | None = None
        self.reinducted: dict[str, int] = {}  # 벨트에 다시 올린 박스 -> 횟수
        self.tracked: dict[str, str] = {}  # 다시 올린 박스에 붙여 둔 바코드 (턴테이블 판정에서 확정)
        self.registered: dict[int, int] = {}  # 상품 번호 -> 등록한 DB 번호
        self.registered_inspect: dict[int, tuple[str, set[str]]] = {}  # 등록 DB 번호 -> (등록 원본 상자 이름, 컬러 등록 면)
        self._inspect_capture_s: float | None = None  # 현재 상자의 검사 카메라 집기·촬영 시간
        self.gallery_start = None
        self.stats |= {"table_jobs": 0, "table_wait_s": 0.0, "reinducted": 0, "damage_checked": 0, "damage_faces": 0,
                       "inspect_boxes": 0, "inspect_shots": 0, "inspect_s": 0.0,
                       "register_inspect_boxes": 0, "register_inspect_shots": 0, "register_inspect_s": 0.0,
                       "one_grip_to_table": 0, "one_grip_to_tray": 0, "one_grip_to_exit": 0,
                       "prescan_calls": 0, "prescan_hits": 0}
        stage2_cfg = cfg.get("stage2") or {}
        self.one_grip = bool(stage2_cfg.get("one_grip", False))
        self.prescan_enabled = bool(stage2_cfg.get("prescan", False))
        self.prescan_min_px = float(stage2_cfg.get("prescan_min_px_per_bar", 2.0))
        self.prescan_cam_name = str(stage2_cfg.get("prescan_camera", "prescan"))
        self.prescan_mirror_cam_name = stage2_cfg.get("prescan_mirror_camera", "prescan_mirror")
        self.prescan_mirror_flip_x = bool(stage2_cfg.get("prescan_mirror_flip_x", True))
        self.handling_cards_enabled = bool(stage2_cfg.get("handling_cards", False))
        self.handling_cards_min_refs = int(stage2_cfg.get("handling_cards_min_refs", 2))
        self.handling_cards_path: Path | None = None
        self.handling_cards: dict = {}
        self.top_guesser: TopCameraGuesser | None = None
        self._box_rolls: list[tuple[str, float, bool]] = []
        self._box_top_feature: np.ndarray | None = None
        self._stage2_dropped = False
        self._inspect_attempted: set[str] = set()
        if self.handling_cards_enabled:
            raw_cards_path = stage2_cfg.get("handling_cards_path")
            if raw_cards_path:
                p = Path(str(raw_cards_path))
                self.handling_cards_path = p if p.is_absolute() else (flow.OUT / p)
            else:
                self.handling_cards_path = flow.OUT / "handling_cards.json"
            self.handling_cards = load_cards(self.handling_cards_path, missing_ok=True)
            self.top_guesser = TopCameraGuesser(min_refs=self.handling_cards_min_refs)
            self.stats |= {"handling_hints": 0, "handling_hint_hits": 0}
        raw_harvest_dir = stage2_cfg.get("harvest_dir")
        self.harvest_dir: Path | None = None
        self.harvester: BarcodeHarvester | None = None
        if raw_harvest_dir:
            hp = Path(str(raw_harvest_dir))
            self.harvest_dir = hp if hp.is_absolute() else (flow.OUT / hp)
            self.harvester = BarcodeHarvester(self.harvest_dir)
        self.perception = extra.perception
        self.sensor_plan = self.basic and self.perception == "model"
        self._rgbd_lift_guard = cfg.get("lift_guard_source") == "rgbd"
        if self._rgbd_lift_guard and (not self.sensor_plan or not self.cell.has_camera("support")):
            raise ValueError("RGB-D 들림 확인은 기본 model 구성과 측면 카메라가 필요합니다.")
        self._lift_probe = None
        self._lift_aborted = False
        self._lift_lowered = True
        self._last_double_lift_others: list[str] = []
        self.tracks = Tracks()
        self.cell.track_bodies = {}
        self._perc_rng = np.random.default_rng(0)
        self._perc_layer: dict[str, int] = {}
        self._perc_info: dict[str, dict] = {}
        self._perc_depth: np.ndarray | None = None
        self._perc_masks: dict[str, np.ndarray] = {}
        self._perc_step = 0
        self._perc_cam = perc.camera(cfg, "top") if self.perception != "gt" else None
        self._seg_model = None
        self._seg_device = "cuda"
        self._stage1_picks: dict[str, int] = {}
        self._stack_push_used = False
        self.no_push = bool(extra.no_push)
        self.push_lookahead = max(0, int(extra.push_lookahead))
        if extra.push_model:
            from push_scorer import PushScorer

            self.push_scorer = PushScorer(extra.push_model)
            log("Stage 1", f"밀기 후보 순위를 학습 모델로 매김: {extra.push_model}", push_model=extra.push_model)
        self._prep_pushes = 0
        if extra.grasp_clear:
            fixed_c, moving_c = (float(v) for v in extra.grasp_clear.split(","))
            if fixed_c < FIXED_GAP + 6.0 or moving_c < MOVING_PAD_OUT + 6.0:
                raise SystemExit(f"--grasp-clear가 손가락보다 좁습니다 (고정 {FIXED_GAP + 6.0:.0f}, 움직이는 {MOVING_PAD_OUT + 6.0:.0f}mm 이상)")
            self.grasp_clear = (fixed_c, moving_c)
        self.human_remove = bool(extra.human_remove)
        self.stage1_only = bool(extra.stage1_only)
        self.baseline = bool(extra.baseline)
        self.input_boxes = [] if defer_load else list(self.cell.loaded_boxes())
        self.box_pick_fails: dict[str, int] = {}
        self.human_removed_boxes: list[str] = []
        self.stage1_lined: set[str] = set()
        self._stage1_ticks = 0
        self._last_grasp_other_z0: tuple[str, str, dict[str, float]] | None = None
        self.first_pass_reads: dict[str, bool] = {}
        self.final_barcode_reads: dict[str, bool] = {}
        self.baseline_details: dict[str, dict] = {}
        self.stats |= {
            "input_boxes": len(self.input_boxes),
            "lined_up_boxes": 0,
            "pick_attempts": 0,
            "pick_successes": 0,
            "stage1_pick_attempts": 0,
            "stage1_pick_successes": 0,
            "double_picks": 0,
            "human_removed": 0,
            "human_removed_boxes": [],
            "stage1_sim_s": 0.0,
            "stage1_sim_s_per_box": 0.0,
            "first_pass_reads": 0,
            "final_reads": 0,
            "stage1_only": self.stage1_only,
            "stage1_stopped": False,
            "assumed_exits": 0,
            "baseline": self.baseline,
            "perception": self.perception,
            "no_push": self.no_push,
            "human_remove": self.human_remove,
        }
        if self.perception != "gt":
            self.stats |= {"perc_calls": 0, "perc_found": 0, "perc_visible": 0, "perc_ghosts": 0, "perc_time_s": 0.0}
        if self.perception == "model":
            import seg_train
            import torch

            self._seg_device = "cuda" if torch.cuda.is_available() else "cpu"
            here = Path(__file__).resolve().parent
            if extra.weights:
                wpath = Path(extra.weights)
            elif (here / "out" / "seg" / "model_v2.pt").exists():
                wpath = here / "out" / "seg" / "model_v2.pt"
            else:
                wpath = here / "out" / "seg" / "model.pt"
            self._seg_model = seg_train.load_model(wpath, device=self._seg_device)
            log("인지", f"상부 분할 모델 불러옴: {wpath.name} ({self._seg_device})", mode="model", weights=wpath.name, device=self._seg_device)

    # -- Stage 1 상부 RGB-D 인지 --
    @contextlib.contextmanager
    def using_perceived(self, boxes: list[Box], target: Box | None = None):
        """Arm 1 집기·운반·놓기 계산이 정답 대신 인지한 박스 값만 쓰도록 묶는다."""
        if self.perception == "gt":
            yield
            return
        prev_boxes, prev_map = self._plan_boxes, self._plan_box
        self._plan_boxes = list(boxes)
        self._plan_box = {b.id: b for b in boxes}
        if target is not None:
            self._plan_box[target.id] = target
        try:
            yield
        finally:
            self._plan_boxes, self._plan_box = prev_boxes, prev_map

    def perceive_belt(self) -> list[Box]:
        """상부 카메라 RGB+깊이를 새로 찍어 벨트 위 박스를 인지한다 (캐시하지 않음).
        기본 구성의 model 경로는 정답과 대응되지 않는 관측도 동작 후보에 포함한다."""
        gt_boxes = self.belt_boxes()
        while True:
            t0 = time.perf_counter()
            shot, usable = self._shoot_usable("top", depth=True, segment=True)
            t_render = time.perf_counter() - t0
            if usable:
                break
            self.cell.wait(0.2)
        rgb = shot["rgb"]
        depth_mm = np.where(np.isfinite(shot["depth"]), shot["depth"] * 1000.0, 0.0).astype(np.float32)
        noisy_depth = perc.astra_noise(depth_mm, self._perc_rng, self.cfg.get("depth_sigma_scale", 1.0))
        ids, labels = shot["seg"]
        gt_masks = []
        for b in gt_boxes:
            box_ids = [k for k, v in labels.items()
                       if "Boxes" in (parts := str(v).split("/")) and parts.index("Boxes") + 1 < len(parts)
                       and parts[parts.index("Boxes") + 1] == b.id]
            gt_masks.append(np.isin(ids, box_ids) if box_ids else np.zeros(ids.shape[:2], bool))
        visible_gt = sum(int(m.sum()) >= 40 for m in gt_masks)  # seg_train.MIN_AREA
        if self.perception == "mask":
            masks = gt_masks
            scores = [1.0] * len(masks)
        else:
            import seg_train

            preds = seg_train.predict(self._seg_model, rgb, device=self._seg_device)
            masks = [p["mask"] for p in preds]
            scores = [p["score"] for p in preds]
        side = {}
        if self.sensor_plan and self.cell.has_camera("support") and self.cfg.get("side_support_planning", True):
            side_t0 = time.perf_counter()
            shot_side = self.cell.shoot("support", depth=True)
            t_render += time.perf_counter() - side_t0
            side = dict(side_rgb=shot_side["rgb"],
                        side_depth_mm=np.where(np.isfinite(shot_side["depth"]), shot_side["depth"] * 1000, 0))
        if self.sensor_plan:
            found, est_boxes = self.observe(noisy_depth, masks, side.get("side_depth_mm"))
            self.cell.observed = {b.id: b for b in est_boxes}
        else:
            if self.perception == "model":
                masks, sources = perc.split_stacked_masks(self._perc_cam, noisy_depth, masks, self.z0)
                scores = [scores[i] for i in sources]
                recovered = perc.recover_unmasked_tops(self.cfg, self._perc_cam, noisy_depth, masks)
                masks.extend(recovered)
                scores.extend([None] * len(recovered))
            found = perc.perceive_belt(self.cfg, noisy_depth, masks)
            for f in found:
                if scores[f["mask_index"]] is None:
                    f["source"] = "depth"
            est_boxes = []
            self._perc_layer = {}
            self._perc_depth = noisy_depth
            self._perc_masks = {}
        dt = time.perf_counter() - t0
        t_infer = dt - t_render
        pairs, ghost_indices = perc.match_detections(found, masks, gt_boxes, gt_masks, iou_thr=0.3, dist_thr=30.0)
        self._perc_info = {}
        self.cell.track_bodies = {}
        matched_gt: set[int] = set()
        matched_names: dict[int, str] = {}
        for fi, gi, method, mscore in pairs:
            f, gt_b = found[fi], gt_boxes[gi]
            matched_gt.add(gi)
            matched_names[fi] = gt_b.id
            if self.sensor_plan:
                est_b = est_boxes[fi]
                self.cell.track_bodies[est_b.id] = gt_b.id
            else:
                est_b = perc.perceived_box(f, gt_b.id, self.cfg, self.z0)
                est_boxes.append(est_b)
                self._perc_layer[gt_b.id] = int(f["layer"])
                self._perc_masks[gt_b.id] = masks[f["mask_index"]]
            gt_type = self.cfg["products"][gt_b.product]["type"]
            gt_layer = int(gt_b.bottom >= self.z0 + 5)
            pos_mm = float(np.linalg.norm(est_b.center[:2] - gt_b.center[:2]))
            yaw_deg = float(perc.yaw_error(f["yaw"], gt_b.rot, perc.gt_top_dims({"rot": gt_b.rot, "size": gt_b.size}), gt_b.size))
            self._perc_info[est_b.id] = {
                "sim_box": gt_b.id,
                "pos_mm": round(pos_mm, 2),
                "yaw_deg": round(yaw_deg, 2),
                "est_type": f["type"],
                "gt_type": gt_type,
                "type_ok": f["type"] == gt_type,
                "est_layer": int(f["layer"]),
                "gt_layer": gt_layer,
                "layer_ok": int(f["layer"]) == gt_layer,
                "tilt_deg": round(float(f["tilt"]), 1),
                "match": method,
                "match_score": round(float(mscore), 3),
            }
            if f.get("source") == "depth":
                self._perc_info[est_b.id].update(source="depth", score=None)
        ghost_info = []
        for fi in ghost_indices:
            f = found[fi]
            score = scores[f["mask_index"]]
            info = {"xy": [round(float(x), 1) for x in f["center"][:2]], "type": f["type"],
                    "score": round(float(score), 3) if score is not None else None}
            if f.get("source") == "depth":
                info["source"] = "depth"
            ghost_info.append(info)
        missed = [gt_boxes[j].id for j in range(len(gt_boxes)) if j not in matched_gt]
        self._perc_step += 1
        self.stats["perc_calls"] += 1
        self.stats["perc_found"] += len(pairs)
        self.stats["perc_visible"] += visible_gt
        self.stats["perc_ghosts"] += len(ghost_indices)
        self.stats["perc_time_s"] = round(self.stats["perc_time_s"] + dt, 3)
        if extra.save_rgbd:
            # 계획에 넣은 관측값만 저장한다. 정답 자세와 정답 대응표는 포함하지 않는다.
            path = flow.OUT / "perception" / f"step_{self._perc_step:02d}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            # 점수가 없는 깊이 마스크는 인덱스를 유지하고 NaN으로 저장한다.
            np.savez_compressed(path, rgb=rgb, depth_mm=noisy_depth, scores=np.asarray(scores, dtype=float),
                                masks=np.asarray(masks, dtype=bool).reshape(-1, *noisy_depth.shape), **side)
        if side and (self._perc_step == 1 or self.side_blocked):
            save(f"perception/step_{self._perc_step:02d}_side.png", side["side_rgb"])
        if side:
            log("측면 확인", "상부 검출의 받침·위쪽 점과 마스크 내 윗면 확인", frame=self._perc_step,
                evidence=self.side_evidence, blocked=sorted(self.side_blocked))
        if self._perc_step <= 5:
            save(f"perception/step_{self._perc_step:02d}_overlay.png",
                 perc.draw_overlay(rgb, self._perc_cam, found, masks, self.cfg, self.z0, gt_boxes=None, matched_names=matched_names))
            save(f"perception/step_{self._perc_step:02d}_compare.png",
                 perc.draw_overlay(rgb, self._perc_cam, found, masks, self.cfg, self.z0, gt_boxes=gt_boxes, matched_names=matched_names))
        ghost_txt = f", 유령 {len(ghost_indices)}개 {ghost_info}" if ghost_indices else ""
        missed_txt = f", 미검출 {missed}" if missed else ""
        depth_found = sum(f.get("source") == "depth" for f in found)
        depth_txt = f", 깊이 보완 {depth_found}개" if depth_found else ""
        log("인지", f"[{self.perception}] {len(pairs)}/{visible_gt}개 찾음 (벨트 {len(gt_boxes)}개){ghost_txt}{missed_txt}, "
                    f"{dt * 1000:.0f}ms (렌더 {t_render * 1000:.0f} + 추론·깊이 {t_infer * 1000:.0f}ms){depth_txt}",
            mode=self.perception, step=self._perc_step, found=len(pairs), visible=visible_gt, gt_total=len(gt_boxes),
            ghosts=len(ghost_indices), ghost_info=ghost_info, missed=missed,
            time_s=round(dt, 4), render_s=round(t_render, 4), infer_s=round(t_infer, 4),
            boxes=self._perc_info)
        # 전체 구성과 정답 마스크 대조군은 기존 동점 순서를 유지한다.
        if not self.sensor_plan:
            est_boxes.sort(key=lambda b: b.id)
        return est_boxes

    def _log_planned(self, action: str, name: str) -> None:
        if self.perception == "gt":
            return
        info = self._perc_info.get(name)
        if not info:
            return
        log("인지 계획", f"{action} 대상 {name}: 위치 오차 {info['pos_mm']:.1f}mm, 방향 오차 {info['yaw_deg']:.1f}도, "
                        f"종류 {info['est_type']}(정답 {info['gt_type']}, {'맞음' if info['type_ok'] else '틀림'}), "
                        f"층 {info['est_layer']}(정답 {info['gt_layer']}, {'맞음' if info['layer_ok'] else '틀림'})",
            mode=self.perception, action=action, box=name, **info)

    # -- 영상 --
    @contextlib.contextmanager
    def film(self, name: str, cam: str, every: int, res=(640, 360)):
        """이 구간을 영상으로 찍는다 (--no-movie거나 그 카메라가 없으면 찍지 않는다)."""
        if extra.no_movie or not self.cell.has_camera(cam):
            yield None
            return
        self.clips += 1
        movie = Movie(self.cell, name, cam, every, res)
        movie.grab()
        self.cell.movies.append(movie)
        try:
            yield movie
        finally:
            self.cell.movies.remove(movie)
            movie.grab()

    # -- Arm 2 손목 카메라 --
    def arm2_body(self) -> tuple[dict, dict]:
        """손목 카메라 자세를 찾을 때 볼 손·카메라 점들과 같은 팔의 몸통 상자들. 손가락은 닫은 상태로 본다."""
        def points(center, size, n=4):
            g = np.linspace(-0.5, 0.5, n)
            return np.array([[x, y, z] for x in g for y in g for z in g]) * np.asarray(size, float) + np.asarray(center, float)

        hand = [points(c, sz) for _, c, sz, _ in self.col_boxes["gripper_link"]]
        hand += [points((0, 0, -82 + self.finger_trim / 2), (20, 18, max(20.0, 46.0 - self.finger_trim))),
                 points(self.wrist["eye"], (34, 34, 34)), points((2.5, 55, -7), (36, 67, 44))]  # 닫은 턱, 카메라, 받침
        body = {"gripper_link": np.vstack(hand), "wrist_link": np.vstack([points(c, sz) for _, c, sz, _ in self.col_boxes["wrist_link"]]),
                "lower_arm_link": np.vstack([points(c, sz, 6) for _, c, sz, _ in self.col_boxes["lower_arm_link"]])}
        own = {n: [(np.array(c, float), np.array(sz, float) / 2 + 4) for _, c, sz, _ in self.col_boxes[n]]
               for n in ("base_link", "shoulder_link", "upper_arm_link")}
        return body, own

    def wrist_keep_out(self) -> list:
        stands = self.stand_keep_out if self.cfg.get("arm_stands") is not None else [self.riser]
        return [*stands, *self.arm1_boxes(self.cfg["arm1"]["park_pan"])]

    def arm1_boxes(self, pan: float) -> list:
        """어깨를 pan도로 돌리고 접은 Arm 1의 링크 상자들 (가운데, 회전, 10mm 넓힌 반쪽 크기). Arm 2 카메라 자세가 피해야 한다.
        넣지 않았을 때 턴테이블 촬영 자세의 카메라가 Arm 1 아래팔 속에 들어가 화면이 모두 검었다."""
        kin = self.cell.arms["arm1"].kin
        links = {"base_link": kin.base, **kin.links(park_q(kin, pan))}
        return [(links[n][:3, :3] @ np.array(c, float) + links[n][:3, 3], links[n][:3, :3], np.array(sz, float) / 2 + 10)
                for n, parts in self.col_boxes.items() if n in links for _, c, sz, _ in parts]

    def wrist_mask_path(self) -> Path:
        """손목 카메라 설정(자리·화각·해상도)과 손가락 각·모양별 손가락 가림 마스크 파일 경로."""
        return OUT_ROOT / "db_cache" / f"{wrist_mask_key(self.wrist, CLOSED, (self.finger_trim, self.finger_thickness))}.png"

    def hidden(self) -> np.ndarray:
        """손목 카메라 화면에서 손가락(닫은 상태)이 늘 가리는 자리.

        순서: ① 저장된 마스크 파일이 있으면 읽는다 ② 분할이 있는 셀이면 구해서 저장한다
        ③ 둘 다 없으면 만드는 방법을 안내하며 준비 단계에서 멈춘다.
        """
        if self._hidden is None:
            cache = self.wrist_mask_path()
            if cache.exists():
                mask = load_wrist_mask(cache)
                if not 0.002 < mask.mean() < 0.6:
                    raise RuntimeError(f"저장된 손목 마스크({cache})의 가림 비율이 비정상입니다 (화면의 {mask.mean():.0%}). 다시 만드세요")
                self._hidden = mask
                save("wrist/hidden.png", mask.astype(np.uint8) * 255)
                log("손목 카메라", f"손가락이 가리는 자리: 화면의 {mask.mean():.0%}, 위에서 {np.nonzero(mask)[0].max() / mask.shape[0]:.0%}까지 "
                                f"(저장된 마스크 {cache.name}). 볼 자세를 찾을 때 피한다", hidden=float(mask.mean()), mask=cache.name)
                return self._hidden
            self.cell.arms["arm2"].gripper(CLOSED, 0.4)
            self.cell.arms["arm2"].wait(0.3)
            shot = self.cell.shoot("wrist", segment=True, res=(648, 486))
            seg = shot.get("seg")
            if seg is None:
                raise RuntimeError(
                    f"손목 카메라의 손가락 가림 마스크 파일({cache})이 없고 이 셀은 정답 분할을 제공하지 않습니다. "
                    f"손가락을 닫은 채 여러 자세로 찍은 사진으로 `python -m real.wrist_mask <사진 폴더> --out {cache}`를 실행해 마스크를 만든 뒤 다시 시작하세요"
                )
            ids, labels = seg
            mask = np.isin(ids, [k for k, v in labels.items() if "/arm2/" in v and ("gripper_link" in v or "moving_jaw" in v)])
            if not 0.002 < mask.mean() < 0.5:
                raise RuntimeError(f"손목 카메라에서 손가락 자리를 찾지 못했다 (화면의 {mask.mean():.0%})")
            self._hidden = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            save_wrist_mask(cache, self._hidden)
            save("wrist/hidden.png", mask.astype(np.uint8) * 255)
            log("손목 카메라", f"손가락이 가리는 자리: 화면의 {mask.mean():.0%}, 위에서 {np.nonzero(mask)[0].max() / mask.shape[0]:.0%}까지. "
                            f"볼 자세를 찾을 때 피한다", hidden=float(mask.mean()), mask=cache.name)
        return self._hidden

    def wrist_look(self, b: Box, which: str):
        """손목 카메라로 박스의 면 하나를 볼 자세. which: LOOK의 이름 (up 윗면, far 먼 쪽, near Arm 2 쪽, plus_x와 minus_x 벨트 방향).
        반환: (면 이름, ViewPose 또는 None). 윗면과 먼 쪽 면은 예전 그대로 촘촘히 찾고, 나머지는 성기게 찾는다."""
        face = face_toward(b, LOOK[which])
        c, n, u, (fw, fh) = face_frame(face, b.size)
        center, normal = b.rot @ c + b.center, b.rot @ n
        uu, vv = b.rot @ u, b.rot @ np.cross(n, u)
        grid = np.linspace(-1, 1, 9)
        corners = np.array([center + uu * a * fw / 2 + vv * k * fh / 2 for a in grid for k in grid])
        key = (which, b.dims, round(b.center[0] / 5), round(b.center[1] / 5), round(math.degrees(math.remainder(b.yaw, math.pi)) / 5))
        if key not in self.views:
            keep = [(o.center, o.rot, np.asarray(o.size) / 2 + VIEW_CLEAR) for o in self.belt_boxes()]
            if not any(o.id == b.id for o in self.belt_boxes()):
                keep.append((b.center, b.rot, np.asarray(b.size) / 2 + VIEW_CLEAR))
            keep += self.wrist_keep_out()
            kin = self.cell.arms["arm2"].kin
            fine = which in ("up", "far")
            self.views[key] = view_pose(kin, self.wrist, center, normal, corners, self.body, keep, self.z0 + 5,
                                        dists=VIEW_DISTS if fine else VIEW_DISTS[::2], max_angle=35 if which == "up" else 60,
                                        bars_across_tilt=which in ("far", "near"), aims=VIEW_AIMS if fine else VIEW_AIMS[::2],
                                        hidden=self.hidden(), own=self.own, step=(5, 15) if fine else (10, 30))
        return face, self.views[key]

    def _camera_color_mode(self, cam: str) -> str:
        if cam == "wrist":
            return normalize_camera_mode(getattr(self, "wrist_color_mode", "color")) or "color"
        cfg_cam = (self.cfg.get("cameras") or {}).get(cam, {})
        return normalize_camera_mode(cfg_cam.get("color_mode", "color")) or "color"

    def _mark_unusable_face(self, name: str, face: str) -> None:
        unusable = getattr(self, "_unusable_faces", None)
        if unusable is not None and unusable[0] == name:
            unusable[1].add(face)

    def _is_unusable_face(self, name: str, face: str) -> bool:
        unusable = getattr(self, "_unusable_faces", None)
        return bool(unusable is not None and unusable[0] == name and face in unusable[1])

    def wrist_read(self, name: str, which: str) -> tuple[str | None, np.ndarray | None, str]:
        """손목 카메라로 면 하나를 찍어 알고 있는 박스 자세로 펴고 바코드를 읽는다. 반환: (바코드, 편 영상, 면 이름)"""
        self._last_wrist_unusable = False
        self._last_wrist_capture = None
        arm = self.cell.arms["arm2"]
        b = self.cell.box(name)
        face, pose = self.wrist_look(b, which)
        if pose is None:
            log("손목 카메라", f"{name} {FACE_KO[face]}({face})을 볼 자세가 없다", box=name, face=face)
            return None, None, face
        arm.gripper(CLOSED, 0.3)  # 손가락을 오므려 화면을 덜 가린다
        arm.move(pose.q, 0.7)
        arm.wait(0.4)
        shot, usable = self._shoot_usable("wrist", subframes=24)
        if not usable:
            self._last_wrist_unusable = True
            self._mark_unusable_face(name, face)
            self.stats["wrist_shots"] += 1
            log("손목 카메라", f"{name} {FACE_KO[face]}({face}) 영상이 비어 있어 보지 못함",
                box=name, face=face, reason="unusable_photo")
            return None, None, face
        rgb = shot["rgb"]
        if self.wrist_color_mode == "mono":
            rgb = to_grayscale_rgb(rgb)
        cam = self.cell.camera_model("wrist")
        b = self.cell.box(name)
        c, n, u, size_uv = face_frame(face, b.size)
        flat = flatten_face(rgb, cam, b.rot @ c + b.center, b.rot @ u, b.rot @ np.cross(n, u), size_uv)
        code = decode([flat])
        self._last_wrist_capture = (rgb, cam, b, face, flat)
        if self.seen_flats is not None and self.seen_flats[0] == name:
            self.seen_flats[1].append((face, view_kind(which), flat[FLAT_MARGIN:-FLAT_MARGIN, FLAT_MARGIN:-FLAT_MARGIN].copy(), code is not None))
            if hasattr(self, "_pose_seen_faces"):
                self._pose_seen_faces.add(face)
        self.stats["wrist_shots"] += 1
        k = self.stats["wrist_shots"]
        save(f"wrist/{k:02d}_{name}_{which}_{face}.jpg", cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        save(f"wrist/{k:02d}_{name}_{which}_{face}_flat.png", flat)
        log("손목 카메라", f"{name} {FACE_KO[face]}({face})을 {pose.angle:.0f}도 비스듬히 {pose.dist:.0f}mm에서 봄 "
                        f"(막대당 {pose.px_per_bar:.1f}px): {'읽음 ' + code if code else '못 읽음'}", box=name, face=face, code=code)
        return code, flat, face

    # -- 바코드 면 위로: 뒤집기 받침에서 굴리기 --
    def roll_path(self, kin, grip_point: np.ndarray, pivot: np.ndarray, spin: float, tcp, upto: float, start: float = 0.0) -> list | None:
        """잡는 점을 가까운 아래 모서리(pivot, x축과 나란)를 축으로 1도씩 upto도까지 돌리는 관절값 목록. 닿지 않으면 None.
        각은 수직에서 잰 그리퍼의 기운 각이다. start: 지금 기운 각 (기울어진 받침에 놓인 박스는 받침 기울기에서 시작한다)."""
        rel = grip_point - pivot
        path = []
        for deg in np.arange(start + 1.0, upto + 0.01, 1.0):
            a = math.radians(deg)
            d = math.radians(deg - start)
            point = pivot + [rel[0], rel[1] * math.cos(d) + rel[2] * math.sin(d), -rel[1] * math.sin(d) + rel[2] * math.cos(d)]
            q = kin.solve(point, math.pi / 2 - a, spin, tcp)
            if q is None:
                return None
            path.append(q)
        return path

    @property
    def plate_incline(self) -> float:
        """뒤집기 받침 경사부의 기울기 (도). 먼 쪽으로 갈수록 높다."""
        return float(self.cfg["flip_plate"].get("incline", 0.0))

    def plate_z(self, y: float) -> float:
        """받침(벨트 쪽은 벨트) 윗면의 높이. flip_edge_y(설정에 없으면 벨트 가장자리)에서부터 먼 쪽으로 오르막이다.
        굴리는 축(가까운 아래 모서리)보다 벨트 쪽 바닥이 낮아 고정 손가락이 늦게 닿는다. 경사 앞 35mm를 평평하게 두면
        넘어간 박스는 반듯이 눕지만 손가락이 평평한 받침과 같은 각(63도, 낮은 박스 57도)에서 닿아 얻는 것이 없었다."""
        return self.z0 + max(0.0, flip_edge_y(self.cfg) - y) * math.tan(math.radians(self.plate_incline))

    def plate_pivot(self, height: float = 40.0) -> np.ndarray:
        """받침에 놓은 박스의 가까운 아래 모서리 (굴리는 축). 경사가 시작하는 자리에서 PLATE_GAP 떨어진 받침 위."""
        y = flip_edge_y(self.cfg) - (PLATE_GAP_LOW if height <= 32 else PLATE_GAP if height <= 40.5 else PLATE_GAP_TALL)
        return np.array([self.scan_xy[0], y, self.plate_z(y)])

    @staticmethod
    def tilt_about_x(v, deg: float) -> np.ndarray:
        """수직(z)이 +y 쪽으로 deg도 기울도록 x축 둘레로 돌린 벡터."""
        a = math.radians(deg)
        return np.array([v[0], v[1] * math.cos(a) + v[2] * math.sin(a), -v[1] * math.sin(a) + v[2] * math.cos(a)])

    def plate_center(self, width: float, height: float) -> np.ndarray:
        """받침에 놓인 박스(폭 width는 벨트 폭 방향)의 가운데."""
        return self.plate_pivot(height) + self.tilt_about_x([0.0, -width / 2, height / 2], self.plate_incline)

    def plate_y(self, width: float, height: float = 40.0) -> float:
        """뒤집기 받침에 놓을 박스 가운데의 y. 가까운 아래 모서리가 경사 시작에서 PLATE_GAP 떨어지게 한다."""
        return float(self.plate_center(width, height)[1])

    def roll_depth(self, height: float) -> float:
        """굴릴 때 잡는 깊이. 낮은 박스는 얕게 잡아 손끝을 바닥에서 ROLL_TIP 위에 둔다. 손끝이 낮으면 기울일 때 고정 손가락이
        받침에 먼저 닿는다 (높이 30 박스를 바닥 12mm 위에서 잡으면 약 57도에서 닿아 박스를 들어 올렸고, 놓자 제자리로 돌아왔다)."""
        return min(ROLL_DEPTH, max(MIN_ROLL_DEPTH, height - ROLL_TIP))

    def roll_retract(self, height: float) -> float:
        """굴린 뒤 빼는 거리: 잡은 깊이 + ROLL_RETRACT_MORE."""
        return self.roll_depth(height) + ROLL_RETRACT_MORE

    @staticmethod
    def roll_back(a: float) -> np.ndarray:
        """그리퍼를 수직에서 a(라디안) 기울여 굴린 뒤 손을 뺄 방향: 박스 위쪽 축에서 가까운 면 바깥으로 ROLL_RETRACT_AWAY 기울인 방향."""
        e = math.radians(ROLL_RETRACT_AWAY)
        return np.array([0.0, math.sin(a), math.cos(a)]) * math.cos(e) + np.array([0.0, math.cos(a), -math.sin(a)]) * math.sin(e)

    def finger_low(self, kin, q) -> float:
        """그리퍼(손바닥, 고정 손가락) 충돌 상자와 그 아래 받침(벨트 쪽은 벨트) 윗면 사이의 가장 좁은 높이. 굴릴 때 받침에 닿는지 본다."""
        g = kin.links(q)["gripper_link"]
        corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
        pts = np.vstack([corners * np.asarray(sz, float) + c for _, c, sz, _ in self.col_boxes["gripper_link"]])
        pts = pts @ g[:3, :3].T + g[:3, 3]
        return float(min(z - self.plate_z(y) for _, y, z in pts))

    def roll_limit(self, height: float, width: float) -> float:
        """받침에 놓은 이 폭(벨트 폭 방향)과 높이의 박스를 굴릴 때 팔이 닿는 가장 큰 각 (놓은 뒤 뒤로 뺄 거리까지 남는 각)."""
        key = (round(height), round(width))
        if key in self.roll_limits:
            return self.roll_limits[key]
        kin = self.cell.arms["arm2"].kin
        tcp = self.grip_offset(width)
        beta = self.plate_incline
        pivot = self.plate_pivot(height)
        grip = pivot + self.tilt_about_x([0.0, -width / 2, height - self.roll_depth(height) + GRIP_DEPTH], beta)
        best, why = 0.0, "팔이 닿지 않는다"
        for deg in range(30, 90):
            path = self.roll_path(kin, grip, pivot, 0.0, tcp, deg, start=beta)
            if path is None:
                break
            if self.finger_low(kin, path[-1]) < 1:
                why = "고정 손가락이 받침에 닿는다"
                break
            a = math.radians(deg)
            end = kin.grip(path[-1], tcp)[:3, 3] + self.roll_back(a) * self.roll_retract(height)
            if kin.solve(end, math.pi / 2 - a, 0.0, tcp) is None:
                break
            best = float(deg)
        y = self.plate_y(width, height)
        log("뒤집기", f"폭 {width:.0f}, 높이 {height:.0f}mm 박스: 뒤집기 받침(기울기 {beta:.0f}도, 박스 가운데 y {y:.0f}, Arm 2 어깨에서 {150 - y:.0f}mm)에서 "
                    f"윗면에서 {self.roll_depth(height):.0f}mm 깊이로 잡아 수직에서 {best:.0f}도까지 굴리고 {self.roll_retract(height):.0f}mm 뒤로 뺄 수 있다 "
                    f"(더 기울이면 {why}). 무게중심이 가운데면 {math.degrees(math.atan2(width, height)):.0f}도에서 넘어간다",
            roll_deg=best, height=height, width=width, depth=self.roll_depth(height))
        self.roll_limits[key] = best
        return best

    def roll_up(self, name: str, target: str) -> bool | None:
        """target 면(긴 옆면이나 바닥면을 지금 먼 쪽에 둔 면)이 위로 오게 한 번 굴리고, 스캔 지점 가운데로 돌려놓는다. 성공하면 True.
        박스는 봤지만 넘어갔는지 구별하지 못하면(두 치수가 같은 박스 등) 돌려놓은 뒤 None. 부른 쪽이 바코드를 읽어 가린다."""
        arm = self.cell.arms["arm2"]
        b = self.cell.box(name)
        w = face_normal(b, target)
        if abs(w[2]) > 0.5:
            raise RuntimeError(f"{name}의 {target}면이 위나 아래를 보고 있어 한 번에 굴려 올릴 수 없다")
        yaw = b.yaw + math.atan2(-1.0, 0.0) - math.atan2(w[1], w[0])  # target이 먼 쪽(-y)을 보게 돌린 길이 방향
        # 받침에서는 손가락 방향이 -90도 근처여야 놓고 손을 뺄 수 있다. 끝면으로 선 박스는 어느 두 면으로도 집을 수 있어,
        # 다른 두 면을 집으면 받침에서 손가락이 0도나 180도가 된다. 0도는 쥔 채로는 닿지만 손을 벌려 빼는 자세와 그 위 운반 높이에
        # 닿지 않아 놓지 못했다 (pile4, 받침 y -130). 놓고 손을 빼는 데까지 풀리는 집기만 쓴다
        tcp = self.grip_offset(b.dims[1])
        plate_y = self.plate_y(b.dims[1], b.dims[2])
        # 기울어진 받침에는 수직으로 든 채 오르막 쪽 아래 모서리가 받침 1mm 위에 오게 내려 놓는다. 박스는 받침 기울기만큼 돌아 눕는다
        surface = self.plate_z(plate_y - b.dims[1] / 2)
        point = np.array([self.scan_xy[0], plate_y, surface + b.dims[2] + 1 - grip_depth(b, self.depth) + GRIP_DEPTH])
        options = []
        for g in self.reachable("arm2", b, self.cell.pile()):
            fy = g.finger_yaw + yaw - b.yaw
            if all(arm.kin.solve_down(point + [0, 0, up], fy, tcp) is not None for up in (0, 40)) and \
                    self.release_tcp(arm, point, fy, b.dims[1]) is not None:
                options.append(g)
        named_faces = getattr(self.cell, "observes_face_ids", True)
        if not options and not named_faces:
            self._last_scan_placement = b
            log("뒤집기", f"{name}을 받침에 놓을 경로가 없어 스캔 지점에서 판독을 이어 갑니다.", box=name)
            return False
        box_in_grip = self.grasp_box(arm, name, options, record=False)
        if box_in_grip is None:
            raise RuntimeError(f"Arm 2가 {name}을 받침에 놓을 수 있게 집지 못했다 (뒤집기 받침으로 옮기기)")
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        self.place(arm, name, box_in_grip, (self.scan_xy[0], plate_y), yaw, surface, turns=(0.0,), zone="plate")
        self.cell.wait(0.3)
        placed = self.confirmed_pose(Ask.PLACED, name, arm=arm)
        # 위에서 잰 윤곽은 반대쪽 면을 구별하지 못한다. 위치·방향의 윤곽은 PLACED가 확인한다.
        if placed is not None and ((named_faces and face_toward(placed, (0, -1, 0)) != target)
                                   or abs(math.degrees(placed.tilt) - self.plate_incline) > 6):
            raise RuntimeError(f"{name}을 뒤집기 받침에 {target}면이 먼 쪽을 보게 놓지 못했다")
        b = placed if placed is not None else self.cell.box(name)
        self.stats["rolls"] += 1
        roll_depth_mm = float(self.roll_depth(b.dims[2]))
        limit = self.roll_limit(b.dims[2], b.dims[1])
        with self.film(f"flip_{self.stats['rolls']:02d}_{name}", "movie_flip", 4):
            self.roll(name, limit)
        verdict = self.confirm(Ask.ROLLED, name, arm=arm)
        b = verdict.pose
        if verdict.check is Check.UNKNOWN or (verdict.check is Check.YES and not named_faces):
            if b is None:
                raise Unconfirmed(Ask.ROLLED, name, verdict)
            self.stats["roll_unsure"] += 1
            log("뒤집기", f"{name}을 받침에서 {limit:.0f}도까지 굴리고 놓음: 목표 면을 확인 못 함 ({verdict.reason}). "
                        "스캔 지점에 돌려놓고 바코드로 가린다", box=name, target=target, check=verdict.check.value, center=b.center)
            self.recenter(name)
            if hasattr(self, "_pose_seen_faces"):
                self._pose_seen_faces.clear()
            return None
        # 넘어간 박스는 받침 경사에 걸쳐 기울곤 한다 (seed 1: 목표 면이 위인데 18도 기울어 실패로 셌다). 반듯이 눕히는 것은
        # 아래 recenter가 하고, 눕히지 못하면 예외가 난다. 그래서 성공은 위를 보는 면으로만 가린다
        ok = verdict.check is Check.YES and (b is None or face_toward(b, (0, 0, 1)) == target)
        if self.handling_cards_enabled:
            self._box_rolls.append((target, roll_depth_mm, ok))
        if not ok:
            self.stats["roll_fails"] += 1
        if b is not None:
            log("뒤집기", f"{name}을 받침에서 {limit:.0f}도까지 굴리고 놓음: 위를 보는 면 {face_toward(b, (0, 0, 1))}"
                        f"{'' if ok else ' (목표 ' + target + ', 실패)'}, 기운 각 {math.degrees(b.tilt):.0f}도, 놓인 자리 y {b.center[1]:.0f}",
                box=name, target=target, ok=ok, center=b.center)
        self.recenter(name)
        if hasattr(self, "_pose_seen_faces"):
            self._pose_seen_faces.clear()
        if verdict.check is Check.NO and b is None:
            raise Unconfirmed(Ask.ROLLED, name, verdict)
        return ok

    @staticmethod
    def box_axes_yz(b: Box) -> tuple[np.ndarray, np.ndarray]:
        """박스 축 중 위쪽에 가장 가까운 것(up)과 +y에 가장 가까운 것(side), 둘 다 그쪽을 향하게."""
        axes = [b.rot[:, i] for i in range(3)]
        up = max(axes, key=lambda a: abs(a[2]))
        up = up if up[2] > 0 else -up
        side = max((a for a in axes if a is not up and not np.allclose(np.abs(a), np.abs(up))), key=lambda a: abs(a[1]))
        return up, (side if side[1] > 0 else -side)

    def box_tilt_x(self, b: Box) -> float:
        """박스 위쪽 축이 +y 쪽으로 기운 각 (도, x축 둘레)."""
        up, _ = self.box_axes_yz(b)
        return math.degrees(math.atan2(up[1], up[2]))

    def near_bottom_edge(self, b: Box) -> np.ndarray:
        """+y 쪽 아래 모서리의 가운데 (굴리는 축)."""
        up, side = self.box_axes_yz(b)
        return b.center + side * b.dims[1] / 2 - up * b.dims[2] / 2

    def roll(self, name: str, limit: float) -> None:
        """받침 위 박스의 긴 옆면 두 개를 쥐고(고정 손가락이 가까운 면) 가까운 아래 모서리를 축으로 Arm 2 쪽으로 기울인다.
        끝까지 쥐고 있다가 무게중심이 모서리를 넘은 뒤 열고, 그리퍼 축을 따라 뒤로 빼서 가까운 면에 붙은 손가락이 빠져나오게 한다.
        마지막 4도 동안 미리 열었을 때는 58도에서 넘어가는 박스(pile2)가 제자리로 돌아온 적이 있다."""
        arm = self.cell.arms["arm2"]
        kin = arm.kin
        b = self.cell.box(name)
        width = float(b.dims[1])  # 벨트 폭 방향의 두께. 굴리면 높이와 바뀐다 (단면이 정사각형이 아닌 박스)
        tcp_open, tcp_hold = self.grip_offset(width + 2 * FIXED_GAP), self.grip_offset(width)
        fy = -math.pi / 2  # 고정 손가락 -> 움직이는 손가락이 -y: 고정 손가락이 가까운 면(+y)
        start = self.box_tilt_x(b)  # 받침 기울기만큼 이미 기울어 있다
        k_up = int(np.argmax(np.abs(b.rot[2])))  # 굴리기 전 위쪽 축. 45도를 넘으면 box_tilt_x는 다른 축을 위쪽으로 잡는다
        s_up = 1.0 if b.rot[2, k_up] > 0 else -1.0
        pivot = self.near_bottom_edge(b)
        depth = self.roll_depth(b.dims[2])
        at = pivot + self.tilt_about_x([0.0, -width / 2, b.dims[2] - depth + GRIP_DEPTH], start)
        q_down = kin.solve_down(b.center + [0, 0, 60], fy, tcp_open)
        if q_down is None:
            raise Unreachable(f"Arm 2가 받침 위 {name}의 위쪽에 닿지 않는다")
        spin0 = float(q_down[-1]) - kin.roll0
        pose = lambda p, tcp: kin.solve(p, math.pi / 2 - math.radians(start), spin0, tcp)  # noqa: E731  박스 윗면에 수직인 그리퍼
        # 손끝이 윗면보다 7mm 넘게 위에 있으면 된다. 끝면으로 선 50mm 박스에서는 60mm 위가 닿지 않는다
        above = next((a for up in range(60, 24, -5)
                      if pose(a := pivot + self.tilt_about_x([0.0, -width / 2, b.dims[2] - depth + GRIP_DEPTH + up], start), tcp_open) is not None),
                     None)
        if above is None:
            raise Unreachable(f"Arm 2가 받침 위 {name}의 위쪽에 닿지 않는다")
        side = pivot + self.tilt_about_x([0.0, -width / 2 + FIXED_GAP, b.dims[2] - depth + GRIP_DEPTH], start)  # 고정 손가락을 가까운 면에서 띄운 자리
        arm.gripper(self.jaw_angle(OPEN_GAP), 0.4)
        arm.move(pose(above, tcp_open))
        arm.line(lambda p: pose(p, tcp_open), above, at, 60)
        arm.line(lambda p: pose(p, tcp_hold), side, at, 20)
        self.cell.gripping(arm, name)
        self._set_holding(arm.name, name)
        arm.gripper(CLOSED, 0.6)
        arm.wait(0.3)
        b = self.cell.box(name)
        pivot = self.near_bottom_edge(b)
        start = self.box_tilt_x(b)
        q0 = arm.joints()[:-1]
        hand_at = kin.grip(q0, tcp_hold)
        box_at = np.eye(4)
        box_at[:3, :3], box_at[:3, 3] = b.rot, b.center
        self.cell.gripped(arm, name, np.linalg.inv(hand_at) @ box_at)
        spin = float(q0[-1]) - kin.roll0
        path = self.roll_path(kin, hand_at[:3, 3], pivot, spin, tcp_hold, limit, start=start)
        if path is None:
            raise Unreachable(f"Arm 2가 {name}을 {limit:.0f}도까지 굴릴 자세가 없다")
        per_deg = 60.0 / ROLL_SPEED
        qs = [q0, *path]
        steps = round((len(qs) - 1) * per_deg)
        def box_rolled() -> float:  # 실험 기록용 각도
            axis = self.cell.box(name).rot[:, k_up] * s_up
            return math.degrees(math.atan2(axis[1], axis[2]))

        trace = []  # (그리퍼 각, 박스 각) 10도마다. 박스가 손에서 미끄러지는지 본다
        for i in range(1, steps + 1):
            u = (len(qs) - 1) * i / steps  # 각도 (1도 간격 목록의 위치)
            k = min(int(u), len(qs) - 2)
            arm.hold(qs[k] + (qs[k + 1] - qs[k]) * (u - k))
            if i % round(10 * per_deg) == 0:
                trace.append((round(start + u), round(box_rolled())))
        arm.wait(0.4)  # 박스 무게로 그리퍼가 목표보다 2~3도 덜 기운다. 잠깐 기다려 따라오게 한 뒤 놓는다
        hand = math.degrees(math.acos(np.clip(kin.grip(arm.joints()[:-1], tcp_hold)[:3, 2] @ [0, 0, 1], -1, 1)))
        rolled = box_rolled()
        log("뒤집기", f"{name}: 놓기 직전 그리퍼 {hand:.0f}도, 박스 {rolled:.0f}도 기움 (수직에서 Arm 2 쪽으로). 굴리는 동안 (그리퍼, 박스) {trace}",
            box=name, hand=hand, box_tilt=rolled, trace=trace)
        arm.gripper(self.jaw_angle(OPEN_GAP), 0.15)
        roll90 = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        goal = replace(b, center=pivot + roll90 @ (b.center - pivot), rot=roll90 @ b.rot)
        self.cell.placed(arm, name, goal, "plate")
        self._clear_holding(arm.name)
        arm.wait(ROLL_OPEN_WAIT)
        after = [round(box_rolled())]
        a = math.radians(limit)
        start = kin.grip(qs[-1], tcp_hold)[:3, 3]
        back = self.roll_back(a)
        retract = []
        back_by = depth + ROLL_RETRACT_MORE  # 기운 박스의 dims는 높이와 폭이 바뀌어 있을 수 있어 처음에 정한 깊이를 쓴다
        for d in np.arange(2.5, back_by + 0.01, 2.5):
            q = kin.solve(start + back * d, math.pi / 2 - a, spin, tcp_hold)
            if q is None:
                break
            retract.append(q)
        arm.follow(retract, 120.0, 2.5 * len(retract))
        after.append(round(box_rolled()))
        self.let_go(name)
        # 바로 arm.park()를 부르면 손목이 +165도 펴지며 고정 손가락이 -y 쪽으로 5~7mm 내려와 넘어가는 박스를 되돌릴 수 있다.
        # 어깨(-d)·팔꿈치(+d)를 같은 각만큼 움직여 그리퍼 기울기를 유지한 채 위로 먼저 뺀 뒤 대기 자세로 간다
        q_ret = retract[-1] if retract else qs[-1]
        delta = min(math.radians(30.0), float(kin.upper[2] - q_ret[2]), float(q_ret[1] - kin.lower[1]))
        if delta > 0.05:
            q_clear = q_ret.copy()
            q_clear[1] -= delta
            q_clear[2] += delta
            arm.move(q_clear, 0.3)
        # 팔을 대기 자세로 빼고, 손가락에 기댄 채 PhysX에서 잠든(sleep) 박스를 깨워 완전히 넘어가게 한다 (seed 9, 13, 17)
        arm.park()
        self.cell.settle_box(name)
        arm.wait(0.8)
        after.append(round(box_rolled()))
        log("뒤집기", f"{name}: 놓은 뒤 박스 각 (연 직후, 뒤로 뺀 뒤, 1초 뒤) {after}", box=name, after=after)

    def turn_feasible(self, name: str, sign: int) -> bool:
        """sign 쪽으로 90도 돌려 놓은 뒤 다시 집어 90도 더 돌릴 집기가 있는가. 바로 뒤에 줄 선 박스가 가까우면 벨트를 가로질러 놓인
        박스의 한쪽 손가락 자리가 막혀, 남은 쪽 손가락 방향으로는 두 번째 90도를 놓을 자세(손가락 Arm 2 쪽)가 나온다 (seed 17).
        첫 90도를 놓을 때 몇 mm 어긋나도 두 번째 집기가 남도록 상류(-x) 쪽으로 4mm 당긴 자리까지 함께 본다 (seed 6)."""
        arm, b = self.cell.arms["arm2"], self.cell.box(name)
        yaw0 = b.yaw
        tcp = self.grip_offset(b.dims[1])
        z = self.z0 + b.dims[2] - grip_depth(b, self.depth) + GRIP_DEPTH + 1
        if not any(arm.kin.solve_down([*self.scan_xy, z], g.finger_yaw + sign * math.pi / 2, tcp) is not None
                   for g in self.reachable("arm2", b, self.cell.pile())):
            return False
        for dx in (0.0, -4.0):
            mid = replace(b, center=np.array([self.scan_xy[0] + dx, self.scan_xy[1], b.center[2]]),
                          rot=rot_z(sign * math.pi / 2) @ b.rot)
            layout = [o for o in self.cell.pile() if o.id != name] + [mid]
            pt = np.array([*self.scan_xy, z])
            ok = any(arm.kin.solve_down(pt, fy2, tcp) is not None and self.release_tcp(arm, pt, fy2, mid.dims[1]) is not None
                     for g in self.reachable("arm2", mid, layout)
                     for fy2 in (g.finger_yaw + (yaw0 + sign * math.pi) - mid.yaw,))
            if not ok:
                return False
        return True

    def clear_view(self, arm_name: str) -> None:
        """상자를 쥐고 있지 않은 팔을 비켜, 위 카메라로 놓인 자리를 볼 수 있게 한다. 쥐고 있으면 그대로 둔다."""
        if not self.is_holding(arm_name):
            self.cell.arms[arm_name].park()

    def turn_around(self, name: str) -> bool:
        """스캔 지점의 박스를 제자리에서 180도 돌린다. 스캔 지점에서는 손가락 방향이 Arm 2 쪽(75~105도)인 자세에 닿지 않아,
        벨트를 따라 누운 박스(손가락 -90도로 집음)를 한 번에 180도 돌리지 못한다. 90도씩 두 번 놓는다.
        두 번째 90도까지 될 방향을 먼저 고르고(상류 이웃 쪽에 얇은 고정 손가락이 오는 -90도부터), 어느 쪽도 안 되면 돌리지 않는다."""
        if not getattr(self.cell, "observes_face_ids", True):
            log("Stage 2", f"{name}: 위 카메라에서 180도 회전을 구별할 수 없어 다른 판독 경로를 씁니다.", box=name)
            return False
        arm = self.cell.arms["arm2"]
        yaw0 = self.cell.box(name).yaw
        signs = [sign for sign in (-1, 1) if self.turn_feasible(name, sign)]
        if not signs:
            log("Stage 2", f"{name}: 제자리에서 180도 돌릴 수 없다 (90도 돌린 뒤 다시 집을 손가락 자리가 이웃 박스에 막힘). 돌리지 않는다", box=name)
            return False
        for sign in signs:
            try:
                for step in (1, 2):
                    self.recenter(name, "180도 돌려", yaw=yaw0 + sign * step * math.pi / 2)
                break
            except Unconfirmed:
                raise
            except (Unreachable, RuntimeError) as error:
                self.clear_view("arm2")
                pose = self.confirmed_pose(Ask.PLACED, name, arm=arm)
                if pose is not None and abs(math.remainder(pose.yaw - yaw0, math.pi)) > 0.3:
                    # 첫 90도는 놓았는데 두 번째 90도 집기가 막혔다: 원래 방향으로 돌려놓고 굴리기로 넘긴다
                    log("경로", f"{name} 180도 돌리기 두 번째 단계 실패 ({error}). 원래 방향으로 되돌린다", box=name)
                    arm.park()
                    self.recenter(name, "180도 취소", yaw=yaw0)
                    return False
                if sign == signs[-1]:
                    raise
                log("경로", f"{name}을 {sign * 90:+d}도로 돌리지 못함 ({error}). 반대 방향으로", box=name)
                arm.park()
        b = self._last_scan_placement
        if b is not None:
            log("Stage 2", f"{name}을 제자리에서 돌림: 길이 방향 {math.degrees(math.remainder(b.yaw - yaw0, 2 * math.pi)):.0f}도", box=name)
        return True

    def inspect_far(self, name: str, code: str) -> None:
        """윗면에서 바코드를 읽었을 때, 아직 보지 않은 먼 쪽 면을 한 장 더 찍어 파손 검사에 넣는다. 윗면만 보면 다른 면의 파손을
        놓친다 (이전 20배치에서 바코드가 아닌 면의 파손은 1/12). 굴린 뒤라면 먼 쪽 면은 처음의 바닥면이다. 옆에서 찍은 등록 사진이
        없는 상품(DB에 없거나 턴테이블에서 새로 등록한 상품)은 비교할 수 없으므로 찍지 않는다."""
        if code not in self.db or self.seen_flats is None or self.seen_flats[0] != name \
                or not any(k[0] == self.db[code] and k[1] == "side" and k[3] is False for k in self.ref_flats):
            return
        face = face_toward(self.cell.box(name), LOOK["far"])
        if getattr(self.cell, "observes_face_ids", True):
            if any(f == face for f, _, _, _ in self.seen_flats[1]):
                return
        elif hasattr(self, "_pose_seen_faces") and face in self._pose_seen_faces:
            return
        self.wrist_read(name, "far")

    def turn_quarter(self, name: str) -> bool:
        """스캔 지점의 정육면체에 가까운 박스를 제자리에서 90도 돌린다. 어느 쪽으로도 집어 놓지 못하면 (박스를 건드리지 않았을 때) False."""
        b = self.cell.box(name)
        if not getattr(self.cell, "observes_face_ids", True) and abs(b.dims[0] - b.dims[1]) < 3:
            log("Stage 2", f"{name}: 길이와 폭이 같은 상자의 90도 회전을 구별할 수 없어 다른 판독 경로를 씁니다.", box=name)
            return False
        yaw0 = b.yaw
        for sign in (1, -1):
            try:
                self.recenter(name, "90도 돌려", yaw=yaw0 + sign * math.pi / 2)
            except Unconfirmed:
                raise
            except (Unreachable, RuntimeError) as error:
                self.clear_view("arm2")
                pose = self.confirmed_pose(Ask.PLACED, name, arm=self.cell.arms["arm2"])
                if pose is not None and (abs(math.remainder(pose.yaw - yaw0, math.pi / 2)) > 0.3
                                         or np.linalg.norm(pose.center[:2] - self.scan_xy) > 20):
                    raise  # 박스를 움직인 뒤에 실패했으면 흐름의 실패로 남긴다
                log("경로", f"{name}을 {sign * 90:+d}도로 돌리지 못함 ({error})", box=name)
                self.cell.arms["arm2"].park()
                continue
            b = self._last_scan_placement
            if b is not None:
                log("Stage 2", f"{name}을 제자리에서 돌림: 길이 방향 {math.degrees(math.remainder(b.yaw - yaw0, 2 * math.pi)):.0f}도", box=name)
            return True
        return False

    def recenter(self, name: str, phase: str = "굴린 뒤", yaw: float | None = None, retry: bool = True, to=None) -> None:
        """박스를 다시 집어 스캔 지점 가운데에 놓는다. yaw가 없으면 길이 방향을 벨트에 맞추고, 있으면 그 방향으로 놓는다.
        놓을 자세까지 풀리는 집기만 쓴다. to: 스캔 지점 대신 놓을 벨트 위 xy (놓은 자리는 확인하지 않는다)."""
        xy = self.scan_xy if to is None else np.asarray(to, float)
        arm = self.cell.arms["arm2"]
        b = self.cell.box(name)
        yaw_arg = yaw
        if yaw is None:
            yaw = self.scan_yaw
            turns = [k * math.pi / 2 for k in range(4)] if b.dims[0] - b.dims[1] < 1 else [0.0, math.pi]
        else:
            turns = [0.0]
        # 뒤집기 받침(12도 경사)에서 넘어가지 못하고 돌아온 박스와 경사에 걸쳐 넘어간 박스는 12~14도 기운다. 받침 근처에서는 20도까지 집는다.
        # Arm 1이 맞추지 못해 더미에서 바로 집어 올 때는 기운 위층 박스(PILE_MAX_TILT)도 받아들인다 (seed 1 pile3)
        def recenter_options(cur: Box) -> list:
            t_ok = PILE_MAX_TILT if phase == "Arm 1이 맞추지 못해" else (PLATE_MAX_TILT if cur.center[1] < flip_edge_y(self.cfg) + 20 else MAX_TILT)
            s_lim = self.open_gap(cur.dims[1]) - 6.0 if cur.tilt > MAX_TILT and phase == "Arm 1이 맞추지 못해" else None
            c_tcp = self.grip_offset(cur.dims[1])
            return [g for g in self.reachable("arm2", cur, self.cell.pile(), t_ok)
                    if (s_lim is None or self._span_along(cur, g.finger_yaw) <= s_lim)
                    and any(arm.kin.solve_down([*xy, self.z0 + self.held_dims(name)[1] + 1], g.finger_yaw + yaw - cur.yaw + t, c_tcp) is not None
                            for t in turns)]

        options = recenter_options(b)
        box_in_grip = self.grasp_box(arm, name, options, record=False, refresh=lambda: recenter_options(self.cell.box(name)))
        if box_in_grip is None:
            b = self.cell.box(name)
            tilt_ok = PILE_MAX_TILT if phase == "Arm 1이 맞추지 못해" else (PLATE_MAX_TILT if b.center[1] < flip_edge_y(self.cfg) + 20 else MAX_TILT)
            options = recenter_options(b)
            every = grasps(b, self.cell.pile(), self.tray, self.depth, GRIP_DEPTH, tilt_ok)
            reach = self.reachable("arm2", b, self.cell.pile(), tilt_ok)
            log("집기", f"{name} 다시 놓기 집기 후보: 전부 {len(every)}개 (손가락 {sorted({round(math.degrees(g.finger_yaw)) for g in every})}), "
                       f"팔이 닿는 것 {len(reach)}개, 놓을 자세까지 풀리는 것 {len(options)}개. 박스 길이 방향 {math.degrees(b.yaw):.0f}도, "
                       f"놓을 방향 {math.degrees(yaw):.0f}도, 가운데 {np.round(b.center, 1).tolist()}, 기운 각 {math.degrees(b.tilt):.1f}도", box=name)
            raise RuntimeError(f"Arm 2가 {name}을 스캔 지점에 맞춰 놓으려고 집지 못했다 ({phase})")
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        extra_z = max(0.0, float(np.abs(box_in_grip[2, :3]) @ (np.asarray(b.size) / 2)) - b.dims[2] / 2) if b.tilt > MAX_TILT else 0.0
        self.place(arm, name, box_in_grip, tuple(xy), yaw, self.z0 + extra_z, turns=tuple(turns))
        placed = self.confirmed_pose(Ask.PLACED, name, arm=arm)
        self._last_scan_placement = placed
        if to is not None:
            return
        try:
            self.check_placed(name, f"{phase} 스캔 지점에 놓기", placed)
        except RuntimeError as error:
            # 경사 받침에서 기운 채(15도) 집은 박스는 놓을 때 손 안에서 돌아 가운데에서 어긋나곤 한다 (seed 4: 29mm).
            # 벨트 위에 반듯이 누웠으면 한 번 더 집어 놓는다
            if not retry or placed.tilt > MAX_TILT or np.linalg.norm(placed.center[:2] - self.scan_xy) > 80:
                raise
            log("Stage 2", f"{name}: {error}. 반듯이 누웠으니 한 번 더 집어 스캔 지점 가운데에 놓는다", box=name)
            self.stats["replaced"] += 1
            self.recenter(name, phase, yaw_arg, retry=False)

    def check_placed(self, name: str, phase: str, b: Box | None) -> None:
        """스캔 지점에 제대로 누웠는가. 아니면 사람을 부른다 (흐름에서는 실패로 남기고 치운다)."""
        if b is None:
            return
        off = float(np.linalg.norm(b.center[:2] - self.scan_xy))
        if off > 20 or b.tilt > MAX_TILT:
            raise RuntimeError(f"{phase}: {name}이 스캔 지점에서 {off:.0f}mm, {math.degrees(b.tilt):.0f}도 기운 채 놓임")

    # -- 배치에 따라 바뀌는 것 --
    def _check_double_pick(self, arm_name: str, target_name: str, other_z0: dict[str, float]) -> bool:
        """집어 올린 직후 다른 박스가 10mm 넘게 같이 들렸는지 확인해 stats에 세고 로그로 남긴다.
        든 박스의 자세까지 답하는 셀에서만 이웃의 높이를 잰다. 그리퍼로만 아는 셀은 놓은 뒤 PLACED 답의 neighbors로 안다."""
        lifted = []
        arm = self.cell.arms[arm_name]
        if not self.sensor_plan and self.confirmed_pose(Ask.LIFTED, target_name, arm=arm) is None:
            self._last_double_lift_others = []
            return False
        for oid, z0_o in other_z0.items():
            if oid in self.finished:
                continue
            dz = float(self.cell.box(oid).center[2] - z0_o)
            if dz > 10.0:
                lifted.append((oid, round(dz, 1)))
        self._last_double_lift_others = [oid for oid, _ in lifted]
        if lifted:
            self.stats["double_picks"] += 1
            log("이중 처리", f"{arm_name}가 {target_name}을 들어 올릴 때 다른 박스 {lifted}가 10mm 넘게 같이 들림",
                arm=arm_name, box=target_name, others=[oid for oid, _ in lifted], rises=dict(lifted))
            return True
        return False

    def lift_rise(self, name: str, z_before: float, *, arm=None) -> float | Check:
        if not self.sensor_plan:
            return super().lift_rise(name, z_before, arm=arm)
        # 물리 측정은 선택이 끝난 뒤에만 한다. 정답 분할과 대응되지 않아도 실제로 든 물체를 찾는다.
        after = {n: self.cell.box(n).center[2] for n in self._pickup_heights}
        body, rise = lifted_body(self._pickup_heights, after, self.cell.track_bodies.get(name), flow.LIFT_OK)
        if body is not None:
            self.cell.track_bodies[name] = body
        return rise

    def _lift_side_boxes(self, target, phase: str, travel_mm: float = 0.0):
        import seg_train

        shot = self.cell.shoot("support", depth=True)
        rgb = shot["rgb"]
        depth = np.where(np.isfinite(shot["depth"]), shot["depth"] * 1000, 0).astype(np.float32)
        found = seg_train.predict(self._seg_model, rgb, device=self._seg_device)
        masks = np.asarray([d["mask"] for d in found], bool).reshape(-1, *depth.shape)
        if extra.save_rgbd:
            folder = Path(flow.OUT) / "lift_rgbd"
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder / f"step_{self._perc_step:02d}_{phase}.npz", rgb=rgb, depth_mm=depth,
                                masks=masks, center=target.center, rotation=target.rot, size=target.size,
                                travel_mm=travel_mm)
        return side_boxes(perc.camera(self.cfg, "support"), depth, masks, target, travel_mm), depth

    def before_test_lift(self, arm, name: str) -> None:
        if not self._rgbd_lift_guard or arm.name != "arm1":
            return
        target = self._plan_box[name]
        xy = target.footprint()
        margin = 35
        low, high = xy.min(axis=0) - margin, xy.max(axis=0) + margin
        before, side_depth = self._lift_side_boxes(target, "before")
        support = perc.side_support(self.cfg, side_depth, [target])[name]["below"] if before else 0
        # 집은 뒤에는 팔이 목표 위에 있다. 위쪽 증거는 접근 전 관측에서만 읽는다.
        above = self.side_evidence.get(name, {}).get("above", 0)
        neighbor_expected = (support >= 24 or above >= 24 or
                             any(b.id != name and np.all((b.center[:2] >= low) & (b.center[:2] <= high))
                                 for b in self._plan_boxes))
        if not neighbor_expected:
            neighbor_expected = bool(perc.mask_top_levels(self._perc_cam, self._perc_depth,
                                                          self._perc_masks[name], self.z0))
        self._lift_probe = (target, before, neighbor_expected)

    def _read_lift_probe(self, arm, name: str, phase: str):
        target, before, neighbor_expected = self._lift_probe
        tcp = self.tcp_of(name)
        actual_z = arm.kin.grip(arm.joints()[:-1], tcp)[2, 3]
        travel = max(0.0, float(actual_z - self.last_grasp_point[2]))
        after, _ = self._lift_side_boxes(target, phase, travel)
        result = check_lift(before, after, target, travel, neighbor_expected=neighbor_expected)
        log("측면 들림 확인", "측면 RGB-D로 수직 이동 확인", box=name, phase=phase,
            travel_mm=round(travel, 2), before_count=len(before), after_count=len(after),
            neighbor_expected=neighbor_expected, **result)
        # 이중 들림 정답값은 실험 채점에만 남긴다.
        if not self._lift_gt_counted:
            others = {n: z for n, z in self._pickup_heights.items() if n != self.cell.track_bodies.get(name, name)}
            self._lift_gt_counted = self._check_double_pick(arm.name, name, others)
        return result

    def test_lift_rise(self, arm, name: str, z_before: float) -> float | Check | None:
        if self._lift_probe is None:
            if self.sensor_plan:
                return self.lift_rise(name, z_before, arm=arm)
            verdict = self.confirm(Ask.LIFTED, name, arm=arm)
            if verdict.check is Check.NO and verdict.neighbors:
                self._last_double_lift_others = list(verdict.neighbors)
                self.stats["double_picks"] += 1
                self.abort_double_lift(arm, name)
                return None
            if verdict.check is Check.UNKNOWN:
                raise Unconfirmed(Ask.LIFTED, name, verdict)
            self._rejected_lift = verdict if verdict.check is Check.NO else None
            return self.lift_result(verdict, z_before)
        result = self._read_lift_probe(arm, name, "test")
        if result["result"] != "single":
            self.abort_double_lift(arm, name, reason=result["result"], source="rgbd")
            return None
        return result["rise_mm"]

    def grasp_box(self, arm, name: str, options, record: bool, refresh=None):
        """좁은 박스(25~30mm)가 더미에서 이웃과 가까울 때만(반듯하고 주변 45mm 안에 이웃 있음) 덜 벌려 내려간다.
        뒤집기 받침에서 12도 기운 채 혼자 놓인 박스는 여유가 필요하므로 폭+20mm를 그대로 쓴다 (seed 9 pile0)."""
        b = self._plan_box[name] if name in self._plan_box else self.cell.box(name)
        pool = self._plan_boxes if self._plan_boxes is not None else self.cell.pile()
        near_other = any(o.id != name and np.linalg.norm(o.center[:2] - b.center[:2]) < (b.dims[0] + o.dims[0]) / 2 + 45.0
                         for o in pool)
        self._tight_open = b.tilt <= math.radians(5.0) and near_other
        picks0, retries0 = self.stats["picks"], self.stats["pick_retries"]
        other_z0 = {o.id: float(o.center[2]) for o in self.cell.pile()}
        if self.sensor_plan:
            self._pickup_heights = other_z0
        self._last_grasp_other_z0 = None
        self._lift_aborted = False
        self._lift_lowered = True
        self._last_double_lift_others = []
        self._lift_probe = None
        self._lift_gt_counted = False
        try:
            # 기본 구성은 한 시도마다 팔을 치우고 새 프레임으로 전체 후보와 측정 대상을 다시 고른다.
            res = super().grasp_box(arm, name, options, record, refresh=refresh,
                                    attempts=1 if self.sensor_plan else 4)
        finally:
            self._tight_open = False
        dpicks = self.stats["picks"] - picks0
        dretries = self.stats["pick_retries"] - retries0
        attempts = dpicks + dretries + int(self._lift_aborted and self._lift_probe is not None)
        self.stats["pick_attempts"] += attempts
        self.stats["pick_successes"] += dpicks
        if arm.name == "arm1" and record:
            self.stats["stage1_pick_attempts"] += attempts
            self.stats["stage1_pick_successes"] += dpicks
        if res is not None and self._lift_probe is None:
            other_z0.pop(self.cell.track_bodies.get(name, name), None)
            doubled = self._check_double_pick(arm.name, name, other_z0)
            if doubled and record and arm.name == "arm1" and self.cfg.get("guard_double_lift"):
                self.abort_double_lift(arm, name)
                return None
            if not doubled:
                self._last_grasp_other_z0 = (arm.name, name, other_z0)
        return res

    def abort_double_lift(self, arm, name, *, reason="double", source="sim"):
        """운반 전 수직으로 원래 집은 위치까지 돌아가 내려놓는다."""
        self._lift_aborted = True
        self._lift_lowered = False
        self.stats["guarded_lifts"] = self.stats.get("guarded_lifts", 0) + 1
        if source == "rgbd":
            self.stats["rgbd_lift_stops"] = self.stats.get("rgbd_lift_stops", 0) + 1
        message = "이중 들림" if reason == "double" else "측면 RGB-D에서 단일 집기를 확인하지 못함"
        cam = "support" if self.cell.has_camera("support") else "pile_side"
        if self.cell.has_camera(cam):
            save("double_lift_before.png", self.cell.shoot(cam)["rgb"])
        tcp = self.tcp_of(name)
        now = arm.kin.grip(arm.target[:-1], tcp)
        yaw = math.atan2(now[1, 0], now[0, 0])
        try:
            arm.line(lambda p: arm.kin.solve_down(p, yaw, tcp), now[:3, 3], self.last_grasp_point, 40)
        except Unreachable as error:
            log("운반 중단", f"{message}. 제자리 내리기 경로 불가, 그리퍼를 유지하고 중단 ({error})",
                box=name, lowered=False, source=source, reason=reason)
            self._lift_lowered = self.rescue_held(arm.name, error, f"{message} 뒤 제자리에 내려놓지 못함")
            return
        self.release_attach(name)
        arm.gripper(self.jaw_angle(OPEN_GAP), 0.4)
        self.let_go(name)
        arm.park()
        self._lift_lowered = True
        if self.cell.has_camera(cam):
            save("double_lift_after.png", self.cell.shoot(cam)["rgb"])
        log("운반 중단", f"{message}. 제자리에 내려놓고 운반 중단", box=name, lowered=True, source=source, reason=reason)

    def lift_to_carry(self, arm, keep_above: float, exclude: str, box_in_grip: np.ndarray | None = None) -> None:
        super().lift_to_carry(arm, keep_above, exclude, box_in_grip)
        if self._lift_probe is not None:
            result = self._read_lift_probe(arm, exclude, "carry")
            self._lift_probe = None
            if result["result"] != "single":
                self.abort_double_lift(arm, exclude, reason=result["result"], source="rgbd")
            return
        if self._last_grasp_other_z0 is not None:
            arm_n, target_n, other_z0 = self._last_grasp_other_z0
            self._last_grasp_other_z0 = None
            if arm_n == arm.name and target_n == exclude:
                doubled = self._check_double_pick(arm.name, exclude, other_z0)
                if doubled and arm.name == "arm1" and self.cfg.get("guard_double_lift"):
                    self.abort_double_lift(arm, exclude)

    def open_gap(self, width: float) -> float:
        """집으러 내려갈 때 벌리는 간격. 좁은 박스(25~30mm)가 이웃 옆에 반듯이 놓였을 때 폭+20mm(50mm)까지 벌리면
        짧은 손가락(trim 18mm)의 턱 패드가 MOVING_CLEAR(30mm) 밖(30.5mm)으로 나가고 턱 뿌리가 높은 이웃에 걸린다 (seed 1, 13 pile0).
        그때는 폭+15mm(고정 6mm + 움직이는 쪽 9mm 여유)만 벌리고, 혼자 있거나 기운 박스는 폭+20mm를 쓴다."""
        if self.grasp_clear is not None:
            # 움직이는 턱 패드는 손가락 안쪽 면보다 MOVING_PAD_OUT 바깥까지 나온다 (폭+20으로 벌리면 면에서 30.5mm).
            # 비워 둘 폭을 줄였으면 패드가 그 안에 들어오도록 덜 벌린다 (고정 쪽 틈 FIXED_GAP은 그대로)
            return min(OPEN_GAP, width + FIXED_GAP + self.grasp_clear[1] - MOVING_PAD_OUT)
        if getattr(self, "_tight_open", False) and width < 38.0:
            return min(OPEN_GAP, width + 15.0)
        return min(OPEN_GAP, width + 20.0)

    def carry_height(self, keep_above: float, exclude: str = "") -> float:
        """들고 지나갈 잡는 점의 높이: 든 박스 아랫면이 벨트 위 박스보다 BELT_CLEAR, 놓을 면보다 CLEAR_ABOVE 위. 격리 트레이는 벽이 없는 받침이다."""
        pool = self._plan_boxes if self._plan_boxes is not None else self.cell.pile()
        tops = [b.top + BELT_CLEAR - CLEAR_ABOVE for b in pool if b.id != exclude]
        # 가린 아래 박스가 분할에서 빠져도 위층 박스를 집기 전 아랫면이 지지면의 높이를 알려 준다.
        # 놓으러 갈 때 다시 낮춰 아래 박스를 끌고 가지 않게 이 높이도 운반 경로에 반영한다.
        target = self._plan_box.get(exclude)
        if target is not None and not self.is_layer0(target):
            tops.append(target.bottom + BELT_CLEAR - CLEAR_ABOVE)
        return max([keep_above, self.z0, *tops]) + CLEAR_ABOVE + (self.held_dims(exclude)[1] if exclude else self.grip_h)

    def show_keep_out(self, name: str) -> list:
        """턴테이블과 스캔 앞 박스의 원기둥. 받침 미설정 시 기존 Arm 2 원기둥도 둔다."""
        tt = np.array(self.cfg["turntable"]["center_xy"], float)
        line = [(np.array([x, 0.0]), 60.0, self.z0 + 50) for x in np.arange(SLOT_MIN_X, self.scan_xy[0] - 60, 40.0)]
        riser = [] if self.cfg.get("arm_stands") is not None else [
            (self.riser[0][:2], 70.0, self.z0 + self.cfg["arm_riser"] + 10)]
        return [(tt, self.cfg["turntable"]["diameter"] / 2 + 10, self.table_z + 10), *riser, *line]

    def inspect_stand_check(self, arm, hub_q, size, box_in_grip, tcp):
        """검사 시작 자세에서 기울였다가 돌아올 때 손목·카메라·상자가 두 받침을 피하는지 본다."""
        if self.cfg.get("arm_stands") is None:
            return None
        half = np.asarray(size, float) / 2

        def clear(q, box):
            if gaps([(box[:3, 3], box[:3, :3], half)], self.stands).min(initial=np.inf) < CLEAR:
                return False
            rolled_q = hub_q.copy()
            rolled_q[-1] = q[-1]
            for a, b in ((hub_q, rolled_q), (rolled_q, q)):
                count = max(1, math.ceil(np.max(np.abs(b - a)) / math.radians(5)))
                for t in np.linspace(0, 1, count + 1):
                    pose = a + (b - a) * t
                    links = arm.kin.links(pose)
                    points = np.vstack([pts @ links[n][:3, :3].T + links[n][:3, 3] for n, pts in self.body.items()])
                    if any(np.all(np.abs(points - c) < h, axis=1).any() for c, _, h in self.stand_keep_out):
                        return False
                    held = arm.kin.grip(pose, tcp) @ box_in_grip
                    if gaps([(held[:3, 3], held[:3, :3], half)], self.stands).min(initial=np.inf) < CLEAR:
                        return False
            return True

        return clear

    def table_stand_gap(self, height: float) -> float:
        """회전 중 상자가 닿을 높이에서 턴테이블 중심과 두 받침 사이의 최소 거리."""
        xy = self.cfg["turntable"]["center_xy"]
        if self.cfg.get("arm_stands") is None:
            return abs(xy[0] - self.riser[0][0]) - LEGACY_WIDTH / 2
        return min((b.distance_xy(xy) for b in self.stands
                    if b.z[1] > self.table_z and b.z[0] < self.table_z + height), default=math.inf)

    def on_inspect_flat(self, name: str, face: str, flat: np.ndarray) -> None:
        if self.seen_flats is not None and self.seen_flats[0] == name:
            self.seen_flats[1].append((face, "inspect", flat[FLAT_MARGIN:-FLAT_MARGIN, FLAT_MARGIN:-FLAT_MARGIN].copy(), False))
        self.stats["inspect_shots"] += 1

    def _refs_for(self, product_id: int, view: str, shape: tuple[int, int], want_bar: bool | None) -> list:
        """같은 상품·방향·크기·바코드 유무의 등록 사진 목록. 바코드 유무를 모르면(None) 유·무 둘 다 등록된 DB 상품일 때만 비교한다."""
        if want_bar is not None:
            return self.ref_flats.get((product_id, view, shape, want_bar), [])
        r0 = self.ref_flats.get((product_id, view, shape, False), [])
        r1 = self.ref_flats.get((product_id, view, shape, True), [])
        return r0 + r1 if (r0 and r1) else []

    def check_flats_damage(self, name: str, product_id: int, flats: list, save_imgs: bool = True, *,
                           unreadable: bool = False) -> tuple[float, list[str], str | None, bool]:
        """본 면(flats)을 상품 product_id의 같은 크기·방향·바코드 유무 등록 사진과 비교해
        (대표 면의 바뀐 자리 비율, 면별 기록, 대표 면, 파손 여부)를 돌려준다.
        흑백 면(0.5%)과 컬러 면(1%)이 섞일 수 있으므로 면마다 자기 기준으로 파손 여부를 정하고,
        대표 면은 기준 대비 비율(score / 기준)이 가장 큰 면으로 고른다."""
        faces_checked: list[str] = []
        scored: list[tuple[str, float, np.ndarray, bool]] = []
        named_faces = getattr(self.cell, "observes_face_ids", True)
        barcode_faces = {f for f, _, _, hb in flats if hb} if named_faces else set()
        for face, view, flat, hb in flats:
            # 끝까지 못 읽었으면 바코드가 있는 등록 사진에서 라벨 자리를 찾아 제외한다.
            if unreadable:
                want_bar = True
            elif named_faces:
                want_bar = (face in barcode_faces) if barcode_faces else None
            else:
                want_bar = True if hb else None
            refs = self._refs_for(product_id, view, flat.shape[:2], want_bar)
            if not refs:
                continue
            mono = self._camera_color_mode("inspect" if view == "inspect" else "wrist") == "mono"
            score, dmask = damage_score(flat, refs, EDGE_PX_SIDE if view == "side" else EDGE_PX,
                                        unreadable=unreadable, mono=mono)
            if dmask is None:
                continue
            limit = area_limit(flat, mono=mono)
            faces_checked.append(f"{face}/{view} {score:.1%}")
            if save_imgs and score > limit / 4:
                shown_damage = flat.copy()
                shown_damage[dmask] = (0.4 * shown_damage[dmask] + [153, 0, 0]).astype(np.uint8)
                save(f"damage/{name}_{self.stats['scanned']:02d}_{face}_{view}.png", shown_damage)
            scored.append((face, score, flat, mono))
        damage, damage_face, damaged = summarize_faces_damage(scored)
        return damage, faces_checked, damage_face, damaged

    def _place_held_at_scan(self, name: str, box_in_grip: np.ndarray, yaw0: float, turns: tuple[float, ...],
                            phase: str = "검사 카메라 후") -> None:
        """검사 카메라 촬영 뒤 들고 있는 박스를 스캔 지점 가운데에 내려놓는다."""
        arm = self.cell.arms["arm2"]
        target_xy = tuple(self.scan_xy)
        if not getattr(self.cell, "observes_face_ids", True):
            # 제자리에 도로 놓으면 상부 카메라로 안 집은 실패와 구분할 수 없으므로 벨트 폭 안에서 살짝 비켜 놓는다.
            half_w = float(((getattr(self, "cfg", None) or {}).get("belt") or {}).get("width", 150.0)) / 2
            shift = min(16.0, max(0.0, half_w - 24.0))
            if shift >= 14.0:
                target_xy = (float(self.scan_xy[0]), float(self.scan_xy[1]) + shift)
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        self.place(arm, name, box_in_grip, target_xy, yaw0, self.z0, turns=turns)
        placed = self.confirmed_pose(Ask.PLACED, name, arm=arm)
        try:
            self.check_placed(name, f"{phase} 스캔 지점에 놓기", placed)
        except RuntimeError as error:
            now = placed
            if now.tilt > MAX_TILT or np.linalg.norm(now.center[:2] - self.scan_xy) > 80:
                raise
            log("검사 카메라", f"{name}: {error}. 반듯이 누웠으니 한 번 더 집어 스캔 지점 가운데에 놓는다", box=name)
            self.stats["replaced"] += 1
            self.recenter(name, phase, yaw=yaw0, retry=False)

    def _shoot_empty_inspect(self) -> np.ndarray:
        # Arm 2의 접힌 링크 일부가 화면 모서리에 보인다. 두 팔을 같은 대기 자세로 두고 찍어
        # 기준 영상과 실제 확인 영상에 그 부분이 같은 위치에 오게 한다.
        moved = False
        for arm in self.cell.arms.values():
            if not np.allclose(arm.target[:-1], arm.park_q, atol=1e-6):
                arm.park()
                moved = True
        arm = self.cell.arms["arm2"]
        jaw = math.radians(PARK_GRIPPER_DEG)
        if not math.isclose(arm.target[-1], jaw, abs_tol=1e-6):
            arm.gripper(jaw, 0.3)
            moved = True
        if moved:
            self.cell.wait(0.2)  # 관절이 목표각에 안착할 시간을 준다.
        shot, _ = self._shoot_usable("inspect", subframes=24)
        return shot["rgb"]

    def _inspect_removal_candidates(self) -> list[Box]:
        """정답 자세는 사람 역할이 치울 격리 상자를 고르는 데만 쓴다."""
        cam = self.cell.camera_model("inspect")
        eye, look = cam["eye"], cam["look"]
        right = np.cross(look, cam["up"])
        right /= np.linalg.norm(right)
        down = np.cross(look, right)
        tx = math.tan(math.radians(cam["hfov"] / 2))
        ty = tx * cam["res"][1] / cam["res"][0]
        planes = np.array([right - tx * look, -right - tx * look, down - ty * look, -down - ty * look, -look, look])
        limits = np.array([0, 0, 0, 0, -1, 225])  # 실제로 면을 보여 주는 최대 거리 225mm까지의 시야.
        candidates = []
        for name in sorted(self.finished):
            try:
                box = self.cell.box(name)
            except KeyError:  # 벨트 끝으로 나갔거나 사람이 치워 셀이 더는 모르는 상자
                continue
            near = planes @ (box.center - eye) - np.abs(planes @ box.rot) @ (np.asarray(box.size) / 2)
            if np.all(near <= limits):
                candidates.append(box)
        return sorted(candidates, key=lambda box: np.linalg.norm(box.center - eye))

    def _inspect_view_clear(self) -> bool:
        self._inspect_view_unusable = False
        if not (self._inspect_dirty or self._inspect_blocked):
            return True

        start = self.cell.ticks

        def compare() -> float | None:
            self.stats["inspect_checks"] += 1
            current = self._shoot_empty_inspect()
            if is_unusable_image(current):
                self._inspect_view_unusable = True
                log("검사 카메라", "빈 화면 확인 촬영이 비어 있어 보지 못함으로 보류", reason="unusable_photo")
                return None
            return inspect_blockage(self._inspect_empty, current)

        changed = compare()
        if changed is None:
            self.stats["inspect_check_s"] += (self.cell.ticks - start) / 60
            return False
        if changed >= BLOCKED_AREA:
            self.stats["inspect_blocked"] += not self._inspect_blocked  # 이어지는 가림은 한 번으로 센다
            log("검사 카메라", f"빈 화면과 비교해 가려짐 ({changed:.1%})", changed=changed, reason="inspect_blocked")
            if self.human_remove:
                for victim in self._inspect_removal_candidates():
                    # 이미 판정이 끝난 상자라 결과(outcome)와 더미에서 치운 수(human_removed)는 바꾸지 않는다
                    self.call_person(victim.id, "검사 카메라 앞을 가리고 있습니다. 이 상자를 치워 주세요.")
                    self.tray_box = {tray: name for tray, name in self.tray_box.items() if name != victim.id}
                    self.cell.wait(0.3)  # 기대어 있던 박스가 가라앉게
                    self.stats["inspect_cleared_boxes"] = [*self.stats.get("inspect_cleared_boxes", []), victim.id]
                    log("사람 개입", f"사람이 검사 카메라 앞의 격리 상자 {victim.id}을 치움", box=victim.id, reason="inspect_blocked")
                    changed = compare()
                    if changed is None:
                        self.stats["inspect_check_s"] += (self.cell.ticks - start) / 60
                        return False
                    if changed < BLOCKED_AREA:
                        self.stats["inspect_cleared"] += 1
                        log("검사 카메라", f"사람이 치운 뒤 시야 회복 ({changed:.1%})", changed=changed)
                        break
        self._inspect_blocked = changed >= BLOCKED_AREA
        self._inspect_dirty = False
        self.stats["inspect_check_s"] += (self.cell.ticks - start) / 60
        return not self._inspect_blocked

    def show_at_inspect(self, name: str, known_code: str | None = None,
                        appearance: tuple[int | None, float | None] | None = None,
                        keep_held: bool = False):
        """손목 카메라로 아직 보지 못한 바닥면·끝면이 있으면 Arm 2가 고정 검사 카메라(inspect) 위에 들고 보여 준다.
        keep_held=False(기본): 스캔 지점에 다시 놓고 (읽은 바코드, 바코드 면, 본 면 목록, 떨어뜨렸는가)를 반환한다.
        keep_held=True(one-grip): 든 채로 (읽은 바코드, 바코드 면, 본 면 목록, 떨어뜨렸는가, (box_in_grip, yaw0, turns) 또는 None)를 반환한다.
        흑백 손목 구성의 신상품은 등록 사진을 위해 계속 찍고, 재투입한 등록 원본은 한 면만 찍는다.
        그 외에는 외관 불일치나 파손이 확인되면 남은 면을 건너뛴다."""
        if "inspect" not in self.cfg["cameras"]:
            return (None, None, [], False, None) if keep_held else (None, None, [], False)
        b = self.cell.box(name)
        named_faces = getattr(self.cell, "observes_face_ids", True)
        if named_faces or not hasattr(self, "_pose_seen_faces"):
            seen = {f for f, _, _, _ in self.seen_flats[1]} if self.seen_flats and self.seen_flats[0] == name else set()
        else:
            seen = set(self._pose_seen_faces)
        seen |= self._inspect_attempted
        bot = face_toward(b, (0, 0, -1))
        ends = [f for f in FACES if f not in rollable_faces(b)]
        is_cube = max(b.size) - min(b.size) < 1
        if is_cube:
            up = face_toward(b, (0, 0, 1))
            unseen = [f for f in (bot, *(f for f in FACES if f not in (up, bot))) if f not in seen]
        else:
            unseen = [f for f in (bot, *ends) if f not in seen]
        if not unseen:
            return (None, None, [], False, None) if keep_held else (None, None, [], False)
        view_clear = self._inspect_view_clear()
        self._require_inspection_identity(name)
        if not view_clear:
            if getattr(self, "_inspect_view_unusable", False):
                skipped = [{"face": "inspect", "result": "보지 못함", "reason": "unusable_photo"}]
            else:
                skipped = [{"face": "inspect", "result": "가려짐", "reason": "inspect_blocked"}]
            return (None, None, skipped, False, None) if keep_held else (None, None, skipped, False)
        if keep_held and (prep := getattr(self.cell, "prepare_place_view", None)) is not None:
            if self.table_job is None and (tt := self.cfg.get("turntable")):
                prep(tt["center_xy"], b.dims[:2], self.table_z)
            if self.reinducted.get(name):
                for tray in self.cfg.get("isolation", {}).get("trays", ()):
                    if tray["name"] not in self.tray_box:
                        prep(tray["xy"], b.dims[:2], self.tray_z)
        t0 = self.cell.ticks
        mono_wrist = self.wrist_color_mode == "mono"
        registered_name, registered_faces = self.registered_inspect.get(self.db.get(known_code), (None, ()))
        is_registration_box = registered_name == name
        arm = self.cell.arms["arm2"]
        yaw0 = b.yaw
        turns = tuple(k * math.pi / 2 for k in range(4)) if b.dims[0] - b.dims[1] < 1 else (0.0, math.pi)
        tcp = self.grip_offset(b.dims[1])
        options = [g for g in self.reachable("arm2", b, self.cell.pile())
                   if any(arm.kin.solve_down([*self.scan_xy, self.z0 + self.held_dims(name)[1] + 1], g.finger_yaw + t, tcp) is not None
                          for t in turns)]
        if is_cube and not named_faces:
            up_f = face_toward(b, (0, 0, 1))
            side_seen = [b.rot @ face_frame(f, b.size)[1] for f in seen if f not in (up_f, bot)]
            if side_seen:
                # 이미 본 옆면을 손가락이 쥐는 잡기를 우선 골라 검사 카메라에 안 본 면 3개가 모두 드러나게 한다.
                def _clamps_seen(g):
                    axis = np.array([math.cos(g.finger_yaw), math.sin(g.finger_yaw)])
                    return 0 if any(abs(float(axis @ n[:2])) > 0.7 for n in side_seen) else 1

                options.sort(key=_clamps_seen)
        box_in_grip = self.grasp_box(arm, name, options, record=False)
        if box_in_grip is None:
            if mono_wrist:
                self._inspect_capture_s = (self._inspect_capture_s or 0.0) + (self.cell.ticks - t0) / 60
            log("검사 카메라", f"Arm 2가 {name}을 검사 카메라에 보이려고 집지 못했다. 건너뛴다", box=name)
            return (None, None, [], False, None) if keep_held else (None, None, [], False)
        if getattr(self, "_active_inspections", {}).get(name, False):
            self._place_held_at_scan(name, box_in_grip, yaw0, turns)
            self._require_inspection_identity(name)
        if is_cube:
            revealed = [
                f for f in (bot, *(x for x in FACES if x != bot))
                if abs((box_in_grip[:3, :3] @ face_frame(f, b.size)[1])[0]) <= 0.7
                and (box_in_grip[:3, :3] @ face_frame(f, b.size)[1])[2] <= 0.7
            ]
            unseen = [f for f in revealed if f not in seen]
            if not unseen:
                if not keep_held:
                    self._place_held_at_scan(name, box_in_grip, yaw0, turns)
                return (None, None, [], False, (box_in_grip, yaw0, turns)) if keep_held else (None, None, [], False)
        found_ref = [known_code]

        def should_stop(face: str, read_code: str | None, flat: np.ndarray) -> bool:
            if read_code is not None and self.seen_flats and self.seen_flats[0] == name:
                for idx in range(len(self.seen_flats[1]) - 1, -1, -1):
                    f, v, fl, _ = self.seen_flats[1][idx]
                    if f == face and v == "inspect":
                        self.seen_flats[1][idx] = (f, v, fl, True)
                        break
            if found_ref[0] is None and read_code is not None:
                found_ref[0] = read_code
            c_eff = found_ref[0]
            if c_eff is None:
                return False
            if c_eff not in self.db:
                return not mono_wrist
            pid = self.db[c_eff]
            origin, _ = self.registered_inspect.get(pid, (None, ()))
            if origin == name:
                return True  # 재투입된 등록 원본은 한 면으로 비교한다
            if appearance is not None and appearance[1] is not None and (appearance[0] != pid or appearance[1] < MATCH_THRESHOLD):
                return True  # 외관 불일치로 이미 item_damage
            if origin is None and not any(k[0] == pid and k[1] == "inspect" for k in self.ref_flats):
                return True  # 검사 카메라 등록 사진이 없는 상품
            cropped = flat[FLAT_MARGIN:-FLAT_MARGIN, FLAT_MARGIN:-FLAT_MARGIN]
            want_bar = True if read_code is not None else (False if found_ref[0] is not None else None)
            refs = self._refs_for(pid, "inspect", cropped.shape[:2], want_bar)
            ins_mono = self._camera_color_mode("inspect") == "mono"
            if refs and is_damaged(damage_score(cropped, refs, EDGE_PX, mono=ins_mono)[0], cropped, mono=ins_mono):
                return True  # 이 면에서 이미 파손 확인
            if known_code is None and read_code is not None and self.seen_flats and self.seen_flats[0] == name:
                _, _, _, seen_damaged = self.check_flats_damage(name, pid, self.seen_flats[1], save_imgs=False)
                if seen_damaged:
                    return True
            return False

        code, shown, lost, box_in_grip = self.show_faces(
            name, box_in_grip, only_faces=unseen, stop_on_code=False, should_stop=should_stop,
            preferred_faces=registered_faces if is_registration_box else (),
            allow_capture_failure=mono_wrist and (known_code not in self.db or is_registration_box),
        )
        code_face = self.last_show_code_face
        if lost:
            self.dropped(name, "검사 카메라에 면 보여 주기")
            return (None, None, shown, True, None) if keep_held else (None, None, shown, True)
        for item in shown:
            face_i = item.get("face")
            if face_i in FACES and item.get("result") != "떨어뜨림":
                self._inspect_attempted.add(str(face_i))
        self._clear_box_history()
        if not keep_held or getattr(self, "_active_inspections", {}).get(name, False):
            self._place_held_at_scan(name, box_in_grip, yaw0, turns)
        self._require_inspection_identity(name)
        dt = (self.cell.ticks - t0) / 60
        if mono_wrist:
            self._inspect_capture_s = (self._inspect_capture_s or 0.0) + dt
        self.stats["inspect_boxes"] += 1
        self.stats["inspect_s"] = round(self.stats["inspect_s"] + dt, 1)
        tail = "든 채로 판정" if keep_held else "스캔 지점에 다시 놓음"
        log("검사 카메라", f"{name}: 보지 못한 면 {unseen}을 검사 카메라에 보이고 {tail} ({dt:.1f}초, "
                        f"{'바코드 ' + code + '(' + str(code_face) + ')' if code else '바코드 없음'})",
            box=name, faces=unseen, code=code, code_face=code_face, inspect_s=round(dt, 1))
        if keep_held:
            return code, code_face, shown, False, (box_in_grip, yaw0, turns)
        return code, code_face, shown, False

    def scan(self, name: str) -> tuple[str | None, np.ndarray | None]:
        """Arm 2 손목 카메라로 스캔 지점 박스의 윗면을 찍어, 알고 있는 박스 자세로 펴서 바코드를 읽고 외관 특징을 낸다.

        cameras.wrist.color_mode가 mono면 바코드 판독·파손 확인은 흑백으로 하고 외관 특징은 뽑지 않는다(None).
        """
        code, flat, _ = self.wrist_read(name, "up")
        if flat is None:
            if getattr(self, "_last_wrist_unusable", False):
                self.last_flat = None
                return None, None
            raise RuntimeError(f"손목 카메라로 {name} 윗면을 볼 자세가 없다")
        self.last_flat = flat[FLAT_MARGIN:-FLAT_MARGIN, FLAT_MARGIN:-FLAT_MARGIN].copy()
        if self.wrist_color_mode == "mono":
            return code, None
        return code, self.features(flat, np.ones(flat.shape[:2], bool))

    def setup_db(self) -> None:
        """DB 상품의 정상 사진을 스캔 지점에서 찍어 외관 목록과 파손 검사용 등록 사진에 넣는다.

        외관 목록에는 바코드 면이 위인 사진만 넣는다 (ref{p}: 윗면, ref{p}s: 옆면에 바코드). 파손 검사용으로는 ref{p}를 네 자세
        (바로, 뒤집어, 양옆으로 눕혀)로 놓고 윗면과 먼 쪽 옆면을 찍어, 바코드 면과 바코드 없는 면을 위에서 본 것과 비스듬히 본 것으로
        모두 모은다. 판정할 박스에서 손목 카메라로 본 면은 모두 같은 크기, 같은 방향에서 찍은 등록 사진과 비교한다 (끝면은 빠진다).
        """
        cache = self.db_cache_path()
        if cache.exists():  # 같은 상품, 같은 카메라와 스캔 지점이면 앞 실행에서 찍은 등록 사진을 쓴다 (실제 셀도 DB는 한 번 등록해 둔다)
            data = pickle.loads(cache.read_bytes())
            for feature, p, size in data["gallery"]:
                self.gallery.add(feature, p, size)
            self.ref_flats = data["refs"]
            self.gallery_start = self.gallery.copy()
            log("DB", f"정상 사진 등록: 상품 {list(self.known)}, 앞 실행에서 찍어 둔 사진 (파손 검사용 {sum(map(len, self.ref_flats.values()))}장, "
                      f"{cache.name})", products=list(self.known))
            return
        with self.cell.clear_pile_for_reference_photos():
            shots, entries = self.capture_reference_photos()
        self.gallery_start = self.gallery.copy()
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")  # 두 실행이 함께 써도 깨지지 않게 다른 이름으로 쓰고 바꾼다
        tmp.write_bytes(pickle.dumps({"gallery": entries, "refs": self.ref_flats}))
        os.replace(tmp, cache)
        log("DB", f"정상 사진 등록: 상품 {list(self.known)}, 파손 검사용 {shots}장 (손목 카메라 + 검사 카메라)",
            products=list(self.known))

    def add_inspect_appearance(self, product: int, cropped: np.ndarray, size: tuple) -> list:
        """흑백 손목 구성에서 여백을 잘라 낸 검사 카메라 면을 밝기별로 외관 목록에 등록한다."""
        if self.wrist_color_mode != "mono" or self.features is None:
            return []
        mode = normalize_camera_mode(self.cfg["cameras"]["inspect"].get("color_mode", "color")) or "color"
        if is_monochrome(cropped, camera_mode=mode):
            return []
        mask = np.ones(cropped.shape[:2], bool)
        pixels = cropped.astype(np.float32)
        entries = []
        for brightness in (0.7, 0.85, 1.0, 1.2, 1.4):
            rgb = np.clip(pixels * brightness, 0, 255).astype(np.uint8)
            feature = self.features(rgb, mask)
            self.gallery.add(feature, product, size)
            entries.append((feature, product, size))
        return entries

    def capture_reference_photos(self, placer=None) -> tuple[int, list]:
        """등록 사진(손목 카메라 4~6자세 + 검사 카메라 3~6면)을 찍어 gallery와 ref_flats에 채운다.

        placer는 상자를 놓는 일만 갈아 끼운다(None이면 시뮬레이션 teleport). 찍기·펴기·등록은 함께 쓴다.
        """
        active_placer = _SimReferencePlacer(self) if placer is None else placer
        wrist_poses, inspect_poses = reference_photo_plan(self.cfg, self.known)
        shots, entries = 0, []

        def shoot_wrist(box_name: str) -> dict:
            self.seen_flats = (box_name, [])
            try:
                up_code, feature = self.scan(box_name)
                up_cap = getattr(self, "_last_wrist_capture", None)
                far_code, far_flat, _ = self.wrist_read(box_name, "far")
                far_cap = getattr(self, "_last_wrist_capture", None)
                flats = list(self.seen_flats[1])
            finally:
                self.seen_flats = None
            return {
                "feature": feature,
                "flats": flats,
                "up_code": up_code,
                "far_code": far_code,
                "up": up_cap,
                "far": far_cap,
                "far_flat": far_flat,
            }

        def shoot_inspect(box_name: str, face_name: str) -> dict:
            cam = self.cell.camera_model("inspect")
            shot, usable = self._shoot_usable("inspect", subframes=24)
            if not usable:
                raise RuntimeError(f"setup_db: 검사 카메라가 {box_name}의 등록 사진을 찍지 못했다")
            rgb = shot["rgb"]
            b = self.cell.box(box_name)
            c, n, u, size_uv = face_frame(face_name, b.size)
            v = np.cross(n, u)
            flat = flatten_face(rgb, cam, b.rot @ c + b.center, b.rot @ u, b.rot @ v, size_uv)
            cropped = flat[FLAT_MARGIN:-FLAT_MARGIN, FLAT_MARGIN:-FLAT_MARGIN].copy()
            return {"rgb": rgb, "cam": cam, "box": b, "face": face_name, "flat": flat, "cropped": cropped}

        for pose in wrist_poses:
            result = active_placer.capture_wrist(pose, shoot_wrist)
            if result is None:
                continue
            if pose.gallery and result.get("feature") is not None:
                self.gallery.add(result["feature"], pose.product, pose.size)
                entries.append((result["feature"], pose.product, pose.size))
            for view, flat, has_bar in result["ref_items"]:
                self.ref_flats.setdefault((pose.product, view, flat.shape[:2], has_bar), []).append(flat)
                shots += 1
        self.cell.arms["arm2"].park()
        if inspect_poses:
            for pose in inspect_poses:
                result = active_placer.capture_inspect(pose, shoot_inspect)
                if result is None:
                    continue
                cropped = result["cropped"]
                self.ref_flats.setdefault((pose.product, "inspect", cropped.shape[:2], pose.has_barcode), []).append(cropped)
                if "gallery_entries" in result:
                    for feat, prod, sz in result["gallery_entries"]:
                        self.gallery.add(feat, prod, sz)
                        entries.append((feat, prod, sz))
                else:
                    entries.extend(self.add_inspect_appearance(pose.product, cropped, pose.size))
                shots += 1
        self.cell.wait(0.3)
        return shots, entries

    def db_cache_path(self):
        """등록 사진 캐시 파일. 더미(pile)와 속 물건만 다른 설정은 같은 파일을 쓴다. 텍스처를 그리는 코드가 바뀌면 새로 찍는다."""
        here = Path(__file__).resolve().parent
        same = {k: v for k, v in self.cfg.items() if k not in ("pile", "content")}
        code = b"".join((here / f).read_bytes() for f in ("box_model.py", "surface_check.py"))
        key = hashlib.sha1(json.dumps([DB_CACHE_VERSION, same], sort_keys=True, default=str).encode() + code).hexdigest()[:12]
        return OUT_ROOT / "db_cache" / f"{key}.pkl"

    @contextlib.contextmanager
    def aside(self, name: str):
        """다른 팔이 턴테이블을 쓰는 동안 이 팔의 어깨를 돌려 팔꿈치를 턴테이블 위에서 뺀다."""
        arm = self.cell.arms[name]
        arm.move(park_q(arm.kin, ASIDE_PAN[name]), 0.6)
        try:
            yield
        finally:
            arm.park()

    def finish(self, name: str) -> None:
        """벨트 끝으로 나간 상자를 마무리한다."""
        self.cell.put_away(name)
        self.finished.add(name)

    def person_takes(self, name: str, why: str) -> None:
        """셀 안에 남은 상자를 사람이 치운다."""
        self.call_person(name, why)
        self.finished.add(name)

    def record_taken(self, names, note: str) -> None:
        """사람이 손에서 받아 간 상자를 끝난 것으로 적는다."""
        for name in names:
            self.finished.add(name)
            self.human_removed_boxes.append(name)
            self.stats["human_removed"] = len(self.human_removed_boxes)
            self.stats["human_removed_boxes"] = list(self.human_removed_boxes)
            pending = self._pending_exits.pop(name, None)
            if pending is None:
                self.outcome(name, "사람이 치움", note)
            else:
                self.outcomes[pending].update(result="사람이 치움", note=note)

    def free_arms(self, why: str, names=("arm1", "arm2"), angle: float | None = None) -> list[str]:
        taken = super().free_arms(why, names, angle)
        if taken:
            self._clear_box_history()
        return taken

    def rescue_held(self, arm_name: str, error: Exception, note: str) -> bool:
        """쥔 채 더 움직일 수 없을 때 상자를 사람에게 건네고 팔을 비킨다. 받을 사람이 없으면(시뮬레이션) 아무것도 하지 않고 False."""
        name = self.give_to_person(arm_name, person_why(error))
        if name is None:
            return False
        self.free_arms(person_why(error), (arm_name,))
        self.record_taken([name], f"{note} ({error})")
        self.cell.look()
        self._clear_box_history()
        return True

    def call_person(self, name: str, why: str) -> None:
        super().call_person(name, why)
        self._clear_box_history()

    def _require_inspection_identity(self, name: str) -> None:
        self._clear_box_history()
        if getattr(self, "_active_inspections", {}).get(name, False):
            raise InspectionInvalidated(f"{name}: 상자 이름이 확실하지 않아 처음부터 검사해야 합니다.")

    def confirm_exit(self, name: str) -> None:
        """벨트가 멈춘 뒤 나간 것을 확인해야 정상 완료로 적는다."""
        self.confirmed_pose(Ask.EXITED, name)
        pending = self._pending_exits.pop(name, None)
        if pending is not None:
            self.outcomes[pending]["result"] = "normal"

    def confirm(self, ask: Ask, name: str, *, arm: ArmPort | None = None) -> Verdict:
        verdict = super().confirm(ask, name, arm=arm)
        if name in self._clear_box_history() and ask in (Ask.EXITED, Ask.PLACED, Ask.ROLLED) and verdict.check is Check.YES:
            return Verdict(Check.UNKNOWN, "동작 뒤 상자의 이름이 확실하지 않습니다.")
        return verdict

    def _clear_box_history(self) -> set[str]:
        """관측에서 이름이 달라졌을 수 있는 상자는 같은 이름으로 처음부터 검사한다."""
        take = getattr(self.cell, "take_identity_changes", None)
        changed = take() if take is not None else set()
        delivered = (set(getattr(self, "tray_box", {}).values()) | getattr(self, "spot_boxes", {}).keys()
                     if changed else set())
        for name in changed:
            active = getattr(self, "_active_inspections", {})
            if name in active:
                active[name] = True
            self.done.discard(name)
            if name not in delivered or name in self._pending_exits:
                self.finished.discard(name)
            for history in (self.tracked, self.pick_fails, self._exit_slack, self.reinducted,
                            self.first_pass_reads, self.final_barcode_reads, self.box_pick_fails):
                history.pop(name, None)
            getattr(self, "_stage1_picks", {}).pop(name, None)
            if self.seen_flats is not None and self.seen_flats[0] == name:
                self.seen_flats = None
                if hasattr(self, "_pose_seen_faces"):
                    self._pose_seen_faces.clear()
                getattr(self, "_inspect_attempted", set()).clear()
            if self.table_job is not None and self.table_job.name == name:
                self.table_job.identity_changed = True
            pending = self._pending_exits.pop(name, None)
            if pending is not None:
                self.outcomes[pending].update(result="판정 취소", note="같은 상자인지 확인할 수 없어 검사 기록을 해제함")
            for pid, (origin, _) in list(self.registered_inspect.items()):
                if origin == name:
                    del self.registered_inspect[pid]
            if name in getattr(self, "input_boxes", ()):
                try:
                    self.cell.box(name)
                except KeyError:
                    self.input_boxes.remove(name)
                    if hasattr(self, "stats") and "input_boxes" in self.stats:
                        self.stats["input_boxes"] = len(self.input_boxes)
        if changed and getattr(self, "buffered", None):
            self.buffered[:] = [(name, None if name in changed else why) for name, why in self.buffered]
        return changed

    @property
    def exit_whole(self) -> bool:
        return self.cfg.get("belt", {}).get("exit_by", "center") == "whole"

    def _exit_edge(self, b: Box) -> float:
        """박스의 뒤쪽 끝이 닿아야 하는 x. 위치 여유와 벨트 정지 오차, 앞선 이동에서 쌓인 오차를 더한다."""
        belt = self.cfg["belt"]
        end = float(belt.get("exit_x", belt_center(belt) + belt["length"] / 2))
        return end + FOOTPRINT_MARGIN_MM + self._belt_error(0.0) + self._exit_slack.get(b.id, 0.0)

    def _belt_error(self, travel: float) -> float:
        """벨트를 travel(mm)만큼 한 번 움직였을 때 덜 갔을 수 있는 거리."""
        belt = self.cfg["belt"]
        return float(belt.get("error_mm", DEFAULT_BELT_ERROR_MM)) + float(belt.get("error_ratio", DEFAULT_BELT_ERROR_RATIO)) * abs(travel)

    def exit_travel(self, b: Box) -> float:
        """b가 벨트 끝으로 나갔다고 볼 때까지 벨트를 더 움직여야 하는 거리(mm)."""
        if not self.exit_whole:
            return EXIT_X - b.center[0]
        ratio = self._belt_error(1.0) - self._belt_error(0.0)
        return (self._exit_edge(b) - x_span(b)[0]) / (1.0 - ratio)

    def exited(self, b: Box, dx: float = 0.0, *, moved: float = 0.0) -> bool:
        """b가 앞으로 dx만큼 더 가면 벨트 끝으로 나갔다고 볼 수 있는가. moved: b의 자세에 이미 들어 있는 이번 이동 거리."""
        if not self.exit_whole:
            return b.center[0] + dx > EXIT_X
        return x_span(b)[0] + dx - (self._belt_error(moved + dx) - self._belt_error(0.0)) >= self._exit_edge(b)

    def off_the_end(self, name: str, b: Box) -> bool:
        """판정이 끝나 벨트 끝에서 떨어졌을 상자인가. 나간 것을 아직 확인할 수 없을 뿐이라 잃어버린 상자로 세지 않는다."""
        belt = self.cfg["belt"]
        return self.exit_whole and name in self.done and \
            b.center[0] > belt_center(belt) + belt["length"] / 2 - self._belt_error(0.0) - self._exit_slack.get(name, 0.0)

    def discharge(self, name: str) -> None:
        self.done.add(name)
        log("벨트", f"{name}은 다음 박스를 옮길 때 벨트 끝으로 나간다", box=name)

    def dropped(self, name: str, phase: str) -> None:
        self._inspect_dirty = True
        self.stats["dropped"] += 1
        self.release_attach(name)
        taken = self.free_arms(DROPPED_WHY)
        self.cell.wait(1.0)
        log("떨어뜨림", f"{name}을 {phase}에 놓침. 사람이 치운 것으로 처리", box=name, at=self.cell.box(name).center)
        self.outcome(name, "떨어뜨림", phase)
        self.close_failed(name, taken, DROPPED_WHY, phase)

    def close_failed(self, name: str, taken: list[str], why: str, note: str) -> None:
        """실패한 상자를 사람이 치운다. 손에서 이미 받아 갔으면 다시 부르지 않고, 다른 상자를 쥐고 있었으면 그것도 적는다."""
        if name in taken:
            self.finished.add(name)
        else:
            self.person_takes(name, why)
        if others := [n for n in taken if n != name]:
            self.record_taken(others, f"{name} 처리 실패 때 손에 쥐고 있던 상자 ({note})")

    # -- Stage 3: 턴테이블 고정 카메라. Arm 2가 놓고 돌아가면 팔이 다른 일을 하는 동안 턴테이블이 돌며 찍는다 --
    def to_turntable(self, name: str) -> None:
        if (prep := getattr(self.cell, "prepare_place_view", None)) is not None:
            prep(self.cfg["turntable"]["center_xy"], self.cell.box(name).dims[:2], self.table_z)
        arm = self.cell.arms["arm2"]
        with self.aside("arm1"):
            b = self.cell.box(name)
            box_in_grip = self.grasp_box(arm, name, grasps(b, self.cell.pile(), self.tray, self.depth, GRIP_DEPTH), record=False)
            if box_in_grip is None:
                raise RuntimeError(f"Arm 2가 스캔 지점의 {name}을 집지 못했다")
            self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
            self.place(arm, name, box_in_grip, self.cfg["turntable"]["center_xy"], 0.0, self.table_z, zone="table")
        b = self.confirmed_pose(Ask.PLACED, name, arm=arm)
        off = float(np.linalg.norm(b.center[:2] - self.cfg["turntable"]["center_xy"])) if b is not None else 0.0
        if b is not None and (off > 20 or b.tilt > MAX_TILT):
            raise RuntimeError(f"{name}을 턴테이블에 놓지 못했다 (가운데에서 {off:.0f}mm, {math.degrees(b.tilt):.0f}도 기움)")
        log("Stage 3", f"Arm 2가 {name}을 턴테이블로 옮김: 가운데에서 {off:.1f}mm", box=name)

    def empty_turntable(self) -> None:
        """빈 턴테이블을 고정 카메라로 12각도에서 찍어 둔다 (셀을 켤 때 한 번). 팔은 움직이지 않는다."""
        super().empty_turntable()
        log("Stage 3", "빈 턴테이블 12각도 사진 (턴테이블 카메라)")

    def table_hull(self, height: float, radius: float | None = None) -> np.ndarray:
        """턴테이블 위 공간(지름+20mm 또는 지정 반지름, 높이 height)이 턴테이블 카메라 화면에 차지하는 볼록 다각형 (픽셀)."""
        cam = self.cell.camera_model("table")
        tx, ty = self.cfg["turntable"]["center_xy"]
        r = (self.cfg["turntable"]["diameter"] / 2 + 10) if radius is None else radius
        ring = [(tx + r * math.cos(a), ty + r * math.sin(a), self.table_z + h)
                for a in np.linspace(0, 2 * math.pi, 32, endpoint=False) for h in (0.0, height)]
        px = project(cam["eye"], cam["look"], cam["up"], np.array(ring), cam["hfov"], cam["res"])
        return cv2.convexHull(px.astype(np.int32))

    def table_roi(self, cam: dict, shape, height: float, radius: float | None = None) -> np.ndarray:
        roi = np.zeros(shape[:2], np.uint8)
        cv2.fillConvexPoly(roi, self.table_hull(height, radius), 1)
        return roi.astype(bool)

    def table_blocked(self, hull: np.ndarray) -> bool:
        """팔이 턴테이블 카메라 화면의 턴테이블 자리(hull)에 들어와 있는가. 지금 관절값으로 링크 상자의 꼭짓점을 비춰 본다.
        실물에서도 제어기가 관절값을 알고 있어 같은 계산을 할 수 있다."""
        cam = self.cell.camera_model("table")
        pts = []
        for arm in self.cell.arms.values():
            links = arm.kin.links(arm.joints()[:-1])
            for n, parts in self.col_boxes.items():
                if n not in links or n == "base_link":  # 받침은 기다려도 비키지 않고, 빈 턴테이블 사진에도 똑같이 있다
                    continue
                for _, c, sz, _ in parts:
                    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * sz + c
                    pts.append(corners @ links[n][:3, :3].T + links[n][:3, 3])
        px = project(cam["eye"], cam["look"], cam["up"], np.vstack(pts), cam["hfov"], cam["res"])
        return any(cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0 for x, y in px)

    @staticmethod
    def shadow(rgb: np.ndarray, bg: np.ndarray) -> np.ndarray:
        """박스 그림자가 진 자리: 빈 턴테이블 사진보다 세 채널이 같은 비율로 어두워진 곳 (색은 그대로, 밝기만 준다).
        색 차이만 쓰면 턴테이블에 진 그림자까지 박스로 잡혀 정답 분할과의 IoU가 0.67에 그쳤다."""
        ratio = (rgb.astype(np.float32) + 8) / (bg.astype(np.float32) + 8)
        mean = ratio.mean(axis=2)
        return (mean > 0.2) & (mean < 0.95) & (np.abs(ratio - mean[..., None]).max(axis=2) < 0.1)

    @staticmethod
    def solid(mask: np.ndarray) -> np.ndarray:
        """가장 큰 덩어리의 구멍을 메운다 (박스의 흰 무늬가 배경과 비슷해 빠진 자리)."""
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        mask = flow.Flow.largest(mask > 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
        return filled.astype(bool)

    def table_shot(self, name: str, k: int, height: float, radius: float | None = None) -> dict:
        """턴테이블 카메라로 한 각도를 찍고 자동 라벨(색 차이)을 만든다. 정답 분할과의 IoU, 비교용 깊이 차이 라벨의 IoU를 함께 잰다."""
        shot, usable = self._shoot_usable("table", depth=True, segment=True)
        cam = self.cell.camera_model("table")
        bg = self.backgrounds[k % 12]
        rgb = shot["rgb"]
        if not usable:
            empty_mask = np.zeros(rgb.shape[:2], dtype=bool)
            small = cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            img = save(f"stage3/{name}/view{k:02d}.jpg", small)
            cv2.imwrite(str(flow.OUT / f"stage3/{name}/view{k:02d}_mask.png"),
                        cv2.resize(empty_mask.astype(np.uint8) * 255, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST))
            iou = 0.0 if shot.get("seg") is not None else None
            return {"angle": 30 * k, "image": img, "bbox": None, "iou": iou, "iou_depth": iou,
                    "code": None, "rgb": rgb, "mask": empty_mask, "unusable": True}
        roi = self.table_roi(cam, rgb.shape, height, radius)
        by_color = self.solid((np.abs(rgb.astype(int) - bg["rgb"].astype(int)).sum(axis=2) > 45) & ~self.shadow(rgb, bg["rgb"]) & roi)
        tt = np.array(self.cfg["turntable"]["center_xy"], float)
        with np.errstate(invalid="ignore"):
            closer = (bg["depth"] - shot["depth"]) > 0.003
        pts = flow.back_project(shot["depth"], cam)
        above = (np.hypot(pts[..., 0] - tt[0], pts[..., 1] - tt[1]) < self.cfg["turntable"]["diameter"] / 2 + 15) & \
                (pts[..., 2] > self.table_z + 1.5) & (pts[..., 2] < self.table_z + 150)
        by_depth = self.largest(closer & above & np.isfinite(shot["depth"]))
        seg = shot.get("seg")
        if seg is not None:
            ids, labels = seg
            truth = np.isin(ids, [i for i, v in labels.items() if f"/Boxes/{name}/" in v])
            iou_color = round(float((by_color & truth).sum() / max(1, (by_color | truth).sum())), 3)
            iou_depth = round(float((by_depth & truth).sum() / max(1, (by_depth | truth).sum())), 3)
        else:
            iou_color = iou_depth = None

        ys, xs = np.nonzero(by_color)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None
        code = None
        if bbox:
            x0, y0, x1, y1 = bbox
            crop = rgb[max(0, y0 - 20): y1 + 20, max(0, x0 - 20): x1 + 20]
            code = flow.decode([crop, np.rot90(crop)])
        if code is None:
            ry, rx = np.nonzero(roi)
            if len(rx):
                crop = rgb[int(ry.min()): int(ry.max()) + 1, int(rx.min()): int(rx.max()) + 1]
                code = flow.decode([crop, np.rot90(crop)])
        small = cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        img = save(f"stage3/{name}/view{k:02d}.jpg", small)
        cv2.imwrite(str(flow.OUT / f"stage3/{name}/view{k:02d}_mask.png"),
                    cv2.resize(by_color.astype(np.uint8) * 255, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST))
        return {"angle": 30 * k, "image": img, "bbox": bbox, "iou": iou_color, "iou_depth": iou_depth,
                "code": code, "rgb": rgb, "mask": by_color}

    def start_table_job(self, name: str, verdict: dict, feature: np.ndarray, flats: list) -> None:
        self.table_job = TableJob(self, name, verdict, feature, flats)
        self.cell.jobs.append(self.table_job)
        self.stats["table_jobs"] += 1
        if not extra.no_movie:
            self.table_job.movie = Movie(self.cell, f"table_{name}", "table", 6, (480, 360))
            self.cell.movies.append(self.table_job.movie)
        log("Stage 3", f"{name}: 턴테이블이 돌며 12방향을 찍기 시작. 그동안 팔은 다음 박스를 처리한다", box=name)

    def wait_table(self) -> None:
        """턴테이블 촬영이 끝날 때까지 기다렸다가 마무리한다 (다음 예외 박스가 턴테이블을 써야 하거나 벨트가 비었을 때)."""
        if self.table_job is None:
            return
        t0 = self.cell.ticks
        while not self.table_job.done:
            self.cell.tick()
        if self.cell.ticks > t0:
            log("Stage 3", f"턴테이블 촬영이 끝나기를 {(self.cell.ticks - t0) / 60:.1f}초 기다림", waited=(self.cell.ticks - t0) / 60)
        self.cell.look()  # 턴테이블이 도는 동안 돌아간 상자를 집기 전에 새로 본다
        self.finish_table()

    def finish_table(self) -> None:
        """촬영이 끝난 박스를 마무리한다: 자동 라벨 저장, 신상품 등록, 벨트에 다시 올리거나 트레이로 옮기기."""
        self._clear_box_history()
        job, self.table_job = self.table_job, None
        self.cell.jobs.remove(job)
        if job.movie is not None:
            self.cell.movies.remove(job.movie)
        name = job.name
        if not hasattr(self, "_active_inspections"):
            self._active_inspections = {}
        self._active_inspections[name] = getattr(job, "identity_changed", False)
        try:
            self._require_inspection_identity(name)
            self._finish_table_inspection(job)
        except InspectionInvalidated as error:
            self.fail(name, error)
        finally:
            self._active_inspections.pop(name)

    def _finish_table_inspection(self, job: TableJob) -> None:
        name, verdict, views = job.name, job.verdict, job.views
        inspect_blocked = verdict.get("reason") == "inspect_blocked"
        unusable_photo = verdict.get("reason") == "unusable_photo"
        reason = "검사 카메라 가려짐으로 보류. " if inspect_blocked else ("촬영 영상 비어 있음으로 보류. " if unusable_photo else "")
        size = self.cell.box(name).size
        ans = self.answer(name)
        if ans is not None and "product" in ans:
            want_code = ean13(ans["product"])[0]
            if any(v["code"] == want_code for v in views):
                self.final_barcode_reads[name] = True
        unknown = sorted({v["code"] for v in views if v["code"] and v["code"] not in self.db})
        if verdict["result"] == "hold" and unknown:
            # 스캔 지점에서 바코드가 보이지 않던 신상품(바코드가 끝면): 턴테이블에서 DB에 없는 바코드를 읽었다
            log("판정", f"{name}: 턴테이블에서 DB에 없는 바코드 {unknown[0]}를 읽음. hold → new_product로 정정", box=name, code=unknown[0])
            verdict = {"result": "new_product", "product": None, "code": unknown[0]}
        ious = [v["iou"] for v in views if v.get("iou") is not None]
        depth_ious = [v["iou_depth"] for v in views if v.get("iou_depth") is not None]
        read = [v["angle"] for v in views if v["code"]]
        iou_text = (f"자동 라벨(색 차이) IoU 평균 {np.mean(ious):.3f}, 최소 {min(ious):.3f}. 비교용 깊이 차이 {np.mean(depth_ious):.3f}. "
                    if ious and depth_ious else "")
        log("Stage 3", f"{name} 12방향 촬영 끝: {job.seconds:.1f}초 걸림 (팔이 화면을 가려 기다린 시간 {job.waited / 60:.1f}초). "
                      f"그동안 팔이 한 일: 집기 {self.stats['picks'] - job.picks0}번, 판정 {self.stats['scanned'] - job.scanned0}개. "
                      f"{iou_text}바코드를 읽은 방향 {read}",
            box=name, seconds=job.seconds, waited=job.waited / 60, ious=ious, ious_depth=depth_ious, codes=[v["code"] for v in views],
            picks=self.stats["picks"] - job.picks0, scanned=self.stats["scanned"] - job.scanned0)
        self.stats["table_wait_s"] += job.waited / 60
        product = verdict.get("product")
        if verdict["result"] == "barcode_damage" and not inspect_blocked and not unusable_photo and not read and product is not None:
            dmg, checked, dface, damaged = self.check_flats_damage(name, product, job.flats, unreadable=True)
            if checked:
                self.stats["damage_checked"] += 1
                self.stats["damage_faces"] += len(checked)
                log("판정", f"{name}: 턴테이블에서 바코드를 못 읽음. 라벨 밖 파손 검사 "
                            f"({', '.join(checked)}) → {'item_damage' if damaged else 'barcode_damage'}",
                    box=name, damage=dmg, damage_face=dface, faces_checked=checked)
            if damaged:
                verdict = verdict | {"result": "item_damage"}
                reason = f"바코드 미판독, 라벨 밖 파손 확인({dface} {dmg:.1%}). "
        label = {"box": name, "result": verdict["result"], "product": verdict.get("product"), "code": verdict.get("code"),
                 "views": [{k: v for k, v in view.items() if k not in ("rgb", "mask")} for view in views],
                 "labeler": "턴테이블 고정 RGB 카메라, 같은 각도의 빈 턴테이블과의 색 차이 (Grounding DINO, SAM 2 아님)"}
        if inspect_blocked:
            label["reason"] = "inspect_blocked"
        elif unusable_photo:
            label["reason"] = "unusable_photo"
        (flow.OUT / f"stage3/{name}/label.json").write_text(__import__("json").dumps(label, ensure_ascii=False, indent=1), encoding="utf-8")
        if verdict["result"] == "new_product":
            new_id = 100 + len(self.db)
            self.db[verdict["code"]] = new_id
            if ans is not None and "product" in ans:
                self.registered[ans["product"]] = new_id
            for view in views:
                if view["bbox"]:
                    self.gallery.add(self.features(view["rgb"], view["mask"]), new_id, size)
            if job.feature is not None:
                self.gallery.add(job.feature, new_id, size)
            if self.wrist_color_mode == "mono" and "inspect" in self.cfg["cameras"]:
                inspect_faces = set()
                inspect_shots = 0
                for face, view, flat, _ in job.flats:
                    if view == "inspect" and self.add_inspect_appearance(new_id, flat, size):
                        inspect_faces.add(face)
                        inspect_shots += 1
                self.registered_inspect[new_id] = (name, inspect_faces)
                self.tracked[name] = verdict["code"]
                if job.inspect_s is not None:
                    self.stats["register_inspect_boxes"] += 1
                    self.stats["register_inspect_s"] += job.inspect_s
                self.stats["register_inspect_shots"] += inspect_shots
                msg = f"검사 카메라 컬러 사진 {inspect_shots}장 추가" if inspect_shots else "검사 카메라 컬러 사진을 얻지 못해 턴테이블 사진만으로 외관 등록"
                log("등록", f"{name}: {msg}", box=name, product=new_id,
                    register_inspect_shots=inspect_shots, register_inspect_s=job.inspect_s)
            barcode_faces = {f for f, _, _, hb in job.flats if hb}
            added_refs = 0
            if barcode_faces:
                for face, view, flat, _ in job.flats:
                    self.ref_flats.setdefault((new_id, view, flat.shape[:2], face in barcode_faces), []).append(flat)
                    added_refs += 1
            log("등록", f"{name}을 신상품 {new_id}(바코드 {verdict['code']})로 등록: 턴테이블 사진 {sum(bool(v['bbox']) for v in views)}장 + "
                       f"파손 검사용 면 사진 {added_refs}장. 사람의 첫 등록 승인은 자동으로 승인한 것으로 처리", box=name, product=new_id)
            self.outcome(name, "registered", f"{reason}신상품 {new_id}로 등록")
            self.reinduct(name, "등록한 신상품")
            return
        codes = {v["code"] for v in views if v["code"]}
        known = [c for c in codes if c in self.db and self.db[c] == verdict.get("product")]
        if verdict["result"] in ("barcode_damage", "hold") and not unusable_photo and known:
            # 턴테이블에서 바코드를 읽어 상품을 알았으니, 첫 판정 때 못 했던 파손 검사를 먼저 돌린다 (seed 5 pile4)
            dmg, checked, dface, damaged = self.check_flats_damage(name, self.db[known[0]], job.flats)
            if damaged:
                log("판정", f"{name}: 턴테이블에서 바코드 {known[0]}를 읽었으나 앞서 본 면에서 파손 확인 "
                           f"({dface} {dmg:.1%}, {', '.join(checked)}) → item_damage", box=name, code=known[0], damage=dmg, damage_face=dface, faces_checked=checked)
                self.isolate(name, "item_damage")
                self.outcome(name, "item_damage", f"{reason}턴테이블 바코드 정정 후 파손 확인({dface} {dmg:.1%}), item_damage 트레이로 격리")
                return
            # 집게나 끝면 때문에 못 읽었던 바코드를 턴테이블에서 읽었고 외관과도 맞는다: 그 바코드를 붙여 둔 채 다시 줄에 넣는다
            self.tracked[name] = known[0]
            log("판정", f"{name}: 턴테이블에서 바코드 {known[0]}를 읽음. 외관과 같은 상품 {self.db[known[0]]}이라 "
                       f"{verdict['result']} → 정정. 바코드를 붙여 두고 벨트에 다시 올린다", box=name, code=known[0], faces_checked=checked)
            self.outcome(name, "corrected", f"{reason}{verdict['result']}에서 턴테이블 바코드로 정정")
            self.reinduct(name, "바코드를 정정한 박스")
            return
        self.isolate(name, verdict["result"])
        self.outcome(name, verdict["result"], f"{reason}{flow.TRAYS[verdict['result']]} 트레이로 격리")

    def pile_left(self) -> bool:
        """벨트에 아직 줄 세우지 않은 더미 박스가 있는가."""
        boxes = self.belt_boxes()
        state = self.lined_up(boxes)
        return any(not state[b.id] for b in boxes if b.id not in self.done)

    def reinduct(self, name: str, why: str) -> None:
        """턴테이블의 박스를 Arm 1이 벨트 상류의 빈자리에 길이 방향으로 다시 올린다.
        턴테이블에서 하류(+x)로 바로 옮기면 Arm 1 호 경로가 Arm 2 베이스·팔을 스쳐 떨어뜨렸다 (seed 5, 17). 그래서 상류(REINDUCT_MAX_X 이하)만
        바로 올리고, 더미가 남아 있거나 상류에 자리가 없으면 신상품 트레이에 잠시 두었다가 자리가 나면 올린다 (트레이에서는 Arm 2와 멀다)."""
        slot = None if self.pile_left() else self.free_slot(self.belt_boxes(), name, max_x=REINDUCT_MAX_X, off_belt=self.cell.box(name))
        if slot is None and not self.buffered:
            tray = next(t for t in self.cfg["isolation"]["trays"] if t["name"] == flow.TRAYS["new_product"])
            self._empty_tray(tray["name"])
            self._require_inspection_identity(name)
            with self.aside("arm2"):
                self.move_box("arm1", name, tray["xy"], zone="storage")
            self.confirmed_pose(Ask.PLACED, name, arm=self.cell.arms["arm1"])
            self.buffered.append((name, why))
            reason = "벨트에 아직 줄 세울 더미가 있어" if self.pile_left() else "턴테이블에서 바로 놓을 상류 빈자리가 없어"
            log("재투입", f"{name}({why}): {reason} 신상품 트레이에 잠시 둔다. 자리가 나면 다시 올린다", box=name)
            return
        if slot is None:
            log("재투입", f"{name}({why})을 다시 올릴 빈자리가 벨트에 없다. 신상품 트레이로 옮긴다", box=name)
            self.isolate(name, "new_product")
            return
        with self.aside("arm2"):
            self.move_box("arm1", name, (slot, 0.0))
        self.count_reinduct(name, why, slot)

    def reinduct_buffered(self) -> bool:
        """신상품 트레이에 잠시 둔 박스를, 더미를 다 세웠고 벨트에 빈자리가 있으면 다시 올린다. 올렸으면 True."""
        if not self.buffered or self.pile_left():
            return False
        name, why = self.buffered[0]
        slot = self.free_slot(self.belt_boxes(), name, off_belt=self.cell.box(name))
        if slot is None:
            return False
        self.buffered.pop(0)
        try:
            self.move_box("arm1", name, (slot, 0.0))
            self.count_reinduct(name, why + ", 신상품 트레이에서" if why is not None else None, slot)
        except (Unreachable, RuntimeError) as error:
            self.fail(name, error)
            return True
        return True

    def move_box(self, arm_name: str, name: str, xy, *, zone: str = "belt") -> None:
        """박스를 집어 xy에 길이 방향을 벨트에 맞춰 놓는다."""
        arm = self.cell.arms[arm_name]
        b = self.cell.box(name)
        box_in_grip = self.grasp_box(arm, name, self.reachable(arm_name, b, [b]), record=False)
        if box_in_grip is None:
            raise RuntimeError(f"{arm_name}가 {name}을 집지 못했다 (다시 올리기)")
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        self.place(arm, name, box_in_grip, tuple(xy), 0.0, self.tray_z if zone == "storage" else self.z0, zone=zone)

    def count_reinduct(self, name: str, why: str | None, slot: float) -> None:
        verdict = self.confirm(Ask.PLACED, name, arm=self.cell.arms["arm1"])
        if verdict.check is Check.UNKNOWN:
            raise Unconfirmed(Ask.PLACED, name, verdict)
        if verdict.check is Check.NO:
            self.dropped(name, f"다시 올리기 ({why}, {verdict.reason})")
            self.recheck_neighbors(verdict)
            return
        b = verdict.pose
        off = 0.0
        if b is not None:
            half_l, half_w = self.cfg["belt"]["length"] / 2, self.cfg["belt"]["width"] / 2
            off = float(np.linalg.norm(b.center[:2] - [slot, 0.0]))
            on_belt = abs(b.center[0] - self.cfg["belt"]["center_x"]) <= half_l and abs(b.center[1]) <= half_w and b.bottom >= self.z0 - 5
            if not on_belt or off > 30.0 or b.tilt > MAX_TILT:
                self.dropped(name, f"다시 올리기 ({why}, 목표 x {slot:.0f}에서 {off:.0f}mm, 자리 ({b.center[0]:.0f}, {b.center[1]:.0f}), {math.degrees(b.tilt):.0f}도 기움)")
                return
        if why is not None:
            self.reinducted[name] = self.reinducted.get(name, 0) + 1
        why = why or "이름 변경 뒤 처음부터 검사"
        self.stats["reinducted"] += 1
        log("재투입", f"Arm 1이 {name}({why})을 벨트 x {slot:.0f}에 다시 올림: 목표에서 {off:.1f}mm. "
                    f"줄을 따라 스캔 지점으로 다시 간다", box=name, slot=slot)

    def _empty_tray(self, tray: str) -> None:
        """트레이에 먼저 격리한 박스가 있으면 사람이 비운 것으로 처리한다. 공정 뒤의 일이라 사람 개입 집계에 넣지 않는다.
        다시 올리려고 잠시 둔 박스(buffered)는 tray_box에 적지 않으므로 치우지 않는다."""
        name = self.tray_box.pop(tray, None)
        if name is None:
            return
        self.call_person(name, "격리 트레이에 다음 상자를 놓아야 합니다. 트레이의 상자를 비워 주세요.")
        self.cell.wait(0.3)
        self.stats["tray_emptied"] += 1
        self.stats["tray_emptied_boxes"].append(name)
        log("격리", f"사람이 {tray} 트레이의 {name}을 비움", box=name, tray=tray, reason="tray_empty")

    def isolate(self, name: str, kind: str) -> None:
        tray = next(t for t in self.cfg["isolation"]["trays"] if t["name"] == flow.TRAYS[kind])
        self._empty_tray(tray["name"])
        self._require_inspection_identity(name)
        if (prep := getattr(self.cell, "prepare_place_view", None)) is not None:
            prep(tray["xy"], self.cell.box(name).dims[:2], self.tray_z)
        arm_name = TRAY_ARM[tray["name"]]
        arm = self.cell.arms[arm_name]
        with self.aside("arm2" if arm_name == "arm1" else "arm1"):
            b = self.cell.box(name)
            box_in_grip = self.grasp_box(arm, name, grasps(b, [b], NO_WALLS, self.depth, GRIP_DEPTH), record=False)
            if box_in_grip is None:
                raise RuntimeError(f"{arm_name}가 턴테이블의 {name}을 집지 못했다")
            self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
            if arm_name == "arm2":
                self._inspect_dirty = True
            self.place(arm, name, box_in_grip, tray["xy"], 0.0, self.tray_z, zone="storage")
        self.confirmed_pose(Ask.PLACED, name, arm=arm)
        if name not in self.finished:  # 놓다가 떨어뜨린 박스는 이미 치워졌다
            self.finished.add(name)
            self.tray_box[tray["name"]] = name
        log("격리", f"{'Arm 1' if arm_name == 'arm1' else 'Arm 2'}가 {name}을 {tray['name']} 트레이로 옮김", box=name, tray=tray["name"])

    def stage3(self, name: str, verdict: dict, slot_feature: np.ndarray, flats: list | None = None) -> None:
        dims = self.cell.box(name).dims
        radius = math.hypot(*dims[:2]) / 2
        gap = self.table_stand_gap(dims[2])
        reason = (
            "검사 카메라 가려짐으로 보류. " if verdict.get("reason") == "inspect_blocked"
            else ("촬영 영상 비어 있음으로 보류. " if verdict.get("reason") == "unusable_photo" else "")
        )
        if radius > gap - 5:
            # 긴 박스(150mm)는 두 팔의 받침 사이(138mm)에서 돌지 못하고, 옮기다 받침에 부딪혀 떨어졌다
            log("Stage 3", f"{name}은 돌 때 반지름이 {radius:.0f}mm라 턴테이블에서 돌릴 수 없다 (받침까지 {gap:.0f}mm). 사람 호출", box=name, verdict=verdict)
            self.outcome(name, "사람 호출", f"{reason}{verdict['result']} 판정, 턴테이블에 들어가지 않는 크기")
            self.person_takes(name, "상자가 길어 턴테이블에서 확인할 수 없습니다. 상자를 가져가 직접 확인해 주세요.")
            return
        if self.reinducted.get(name):
            # 다시 올린 박스가 또 예외: 되풀이하지 않고 판정대로 트레이로 보낸다
            log("Stage 3", f"{name}은 이미 다시 올린 박스다. {verdict['result']} 판정대로 트레이로 보낸다", box=name)
            self.isolate(name, verdict["result"] if verdict["result"] in flow.TRAYS else "hold")
            self.outcome(name, verdict["result"], f"{reason}다시 올린 뒤에도 예외. {flow.TRAYS.get(verdict['result'], 'barcode_damage')} 트레이로 격리")
            return
        self.wait_table()  # 앞 박스가 턴테이블을 쓰고 있으면 끝나기를 기다린다
        self._require_inspection_identity(name)
        if not self.backgrounds:
            self.empty_turntable()
        self.to_turntable(name)
        self.start_table_job(name, verdict, slot_feature, flats or [])

    # -- 벨트 --
    def run_belt(self, stop, reason: str, ref: str | None = None, limit_s: float = 10.0, *,
                 distance_mm: float | None = None, confirm_exits: bool = True) -> float:
        """stop() 또는 거리 한도까지 돌린다. 음수 거리는 역방향이다.
        confirm_exits=False: 팔이 벨트를 가리고 있다. 팔을 비킨 뒤 부른 쪽이 confirm_leaving을 부른다."""
        self._clear_box_history()
        self._perc_depth = None
        self._perc_masks = {}
        x0 = self.cell.box(ref).center[0] if ref else 0.0
        speed = self.cfg["belt"]["speed"]
        ticks = 0
        max_ticks = round(limit_s * 60)
        direction = -1 if distance_mm is not None and distance_mm < 0 else 1
        if distance_mm is not None:
            max_ticks = min(max_ticks, math.floor(abs(distance_mm) * 60 / speed))
        # 벨트가 도는 동안에는 예상 자세만 안다. 끝을 지난 상자는 따로 적어 두고, 멈춘 뒤 확인해야 끝난 것(finished)으로 한다
        self.leaving = []
        try:
            self.cell.belt_run(direction)
            for _ in range(max_ticks):
                if direction < 0 and any(x_span(b)[0] <= self.belt_start + END_MARGIN + speed / 60
                                         for b in self.belt_boxes()):
                    log("벨트", "상류 끝 여유가 부족해 역방향 이동을 멈춤")
                    break
                self.cell.tick()
                ticks += 1
                for o in sorted(self.done - self.finished - set(self.leaving)):
                    if self.exited(self.cell.box(o), moved=ticks * speed / 60):
                        self.cell.put_away(o)
                        self.leaving.append(o)
                if stop():
                    break
        finally:
            self.cell.belt_stop()
        self.cell.wait(0.4)
        if self.exit_whole:
            for o in self.done - self.finished - set(self.leaving):
                self._exit_slack[o] = self._exit_slack.get(o, 0.0) + self._belt_error(ticks * speed / 60)
        if confirm_exits:
            if self.leaving:
                self.confirm_leaving()
            elif ref is None:
                self.cell.look()
                self._clear_box_history()
        # 멈춘 뒤 관측 자세로 이동량을 잰다. 배출됐거나 자세가 없으면 벨트의 명령 이동량을 기록한다.
        pose = self.confirmed_pose(Ask.ARRIVED, ref) if ref and ref not in self.finished and ref not in self.done else None
        moved = pose.center[0] - x0 if pose is not None else direction * ticks * speed / 60
        self.stats["belt_moves"] += 1
        log("벨트", f"{reason}: {moved:.0f}mm 이동", moved=moved)
        return moved

    def confirm_leaving(self) -> None:
        """벨트 끝을 지난 상자가 정말 나갔는지 확인해 정상 완료로 적는다. 확인하지 못하면 사람을 부른다."""
        while self.leaving:
            o = self.leaving.pop(0)
            if o not in self.done:
                continue
            try:
                self.confirm_exit(o)
            except Unconfirmed as error:
                if o in self.done:
                    self.fail(o, error)
            else:
                self.finished.add(o)
                log("벨트", f"{o}이 벨트 끝으로 나감 (다음 공정으로 넘어간 것으로 처리)", box=o)

    def all_exited(self) -> bool:
        """벨트를 도는 동안 묻는다: 판정이 끝난 상자가 모두 벨트 끝을 지났는가."""
        return self.done <= self.finished | set(self.leaving)

    def _remember_boxes(self, boxes: list[Box]) -> None:
        known = getattr(self, "input_boxes", None)
        if known is None:
            return
        changed = False
        for b in boxes:
            if b.id not in known:
                known.append(b.id)
                changed = True
        if changed and hasattr(self, "stats") and "input_boxes" in self.stats:
            self.stats["input_boxes"] = len(known)

    def belt_boxes(self) -> list[Box]:
        self._clear_box_history()
        boxes = [b for b in self.cell.pile() if b.id not in self.finished]
        self._remember_boxes(boxes)
        return boxes

    # -- Stage 1: Arm 1이 한 줄로 늘어놓기 --
    def loose_front(self, boxes: list[Box]) -> Box | None:
        """Arm 1이 더 손댈 수 없지만, 벨트 방향으로 맨 앞에 혼자 있어 스캔 지점으로 보내면 Arm 2가 바로 놓을 수 있는 박스."""
        waiting = [b for b in boxes if b.id not in self.done]
        if not waiting:
            return None
        front = max(waiting, key=lambda b: b.center[0])
        lo = x_span(front)[0]
        if front.tilt > MAX_TILT or not self.is_layer0(front) or covered(front, boxes) or front.center[0] > self.scan_xy[0]:
            return None
        return front if all(x_span(b)[1] <= lo for b in waiting if b.id != front.id) else None

    def arm2_direct(self, boxes: list[Box]) -> Box | None:
        """스캔 지점이 비어 있을 때 Arm 2가 더미에서 바로 집어 올 수 있는 박스 (하류 쪽부터). 반듯한 후보가 없으면 기운 위층 박스도 본다 (seed 1 pile3)."""
        for max_tilt in (MAX_TILT, PILE_MAX_TILT):
            for b in sorted(boxes, key=lambda b: -b.center[0]):
                free = self.scan_xy[0] - b.dims[0] / 2 - LINE_GAP_OK
                if b.id in self.done or not all(x_span(o)[1] <= free for o in boxes if o.id != b.id):
                    continue
                opts = self.reachable("arm2", b, boxes, max_tilt)
                if max_tilt > MAX_TILT:
                    limit = self.open_gap(b.dims[1]) - 6.0
                    opts = [g for g in opts if self._span_along(b, g.finger_yaw) <= limit]
                if opts:
                    return b
        return None

    def hand_off(self, boxes: list[Box]) -> bool:
        """판정이 끝나 벨트에 남은 박스를 Arm 2가 집어 벨트로 내보냈을 때의 자리(EXIT_X 너머)로 옮긴다. 더미가 스캔 지점 가까이 있어
        벨트를 돌려 내보낼 수 없고(clear_scan), 그 박스 때문에 Arm 2가 더미에서 바로 집어 올 박스도 없을 때만 쓴다.
        seed 1에서 정상 판정한 정육면체가 스캔 지점에 남아 나머지 5개를 사람에게 넘겼다."""
        done = sorted((b for b in boxes if b.id in self.done), key=lambda b: -b.center[0])
        if self.exit_whole:  # 벨트를 움직이지 않고는 상자 전체가 벨트 끝을 넘은 것을 확인할 수 없다
            return False
        if not done or self.arm2_direct([b for b in boxes if b.id not in self.done]) is None:
            return False
        for b in done:
            try:
                self.recenter(b.id, "판정이 끝나 벨트 끝으로 옮기려고", to=(EXIT_X + 10.0, self.scan_xy[1]))
                self.confirm_exit(b.id)
            except Unconfirmed as error:
                self.fail(b.id, error)
                continue
            except (Unreachable, RuntimeError) as error:
                log("벨트", f"{b.id}을 Arm 2가 벨트 끝으로 옮기지 못했다: {error}", box=b.id)
                return self.rescue_held("arm2", error, "벨트 끝으로 옮기지 못함")
            self.stats["handed_off"] += 1
            self.finish(b.id)
            log("벨트", f"더미가 스캔 지점 가까이 있어 벨트를 돌리지 않고 Arm 2가 {b.id}을 벨트 끝으로 옮김 (다음 공정으로 넘어간 것으로 처리)", box=b.id)
        return True

    def clear_scan(self, boxes: list[Box]) -> bool:
        """판정이 끝나 스캔 지점에 남은 박스를 벨트 끝으로 내보낸다. 줄 서지 않은 박스가 스캔 지점까지 밀려오지 않을 때만."""
        done = [b for b in boxes if b.id in self.done]
        if not done:
            return False
        need = max(self.exit_travel(b) for b in done) + 1
        if any(x_span(b)[1] + need > self.scan_xy[0] for b in boxes if b.id not in self.done):
            return False
        self.run_belt(self.all_exited, "판정이 끝난 박스를 먼저 벨트 끝으로 내보냄")
        return True

    def exit_done_after_stall(self, todo: list[Box], done_boxes: list[Box]) -> str:
        """막혔을 때 자리를 차지한, 판정이 끝난 박스를 내보낸다.
        exited: 하나 이상 나감. stayed: 벨트를 돌렸지만 나가지 않음. unsafe: 줄 서지 않은 박스가 Arm 1 범위를 벗어나 돌리지 않음."""
        ids = {b.id for b in done_boxes}
        # 배출되면 바로 멈춘다. 미끄러져 늦게 나가도 distance까지만 돌리고, 정지 오차 여유는 안전 검사가 그 위에 더 본다
        distance = max(1.0, max(self.exit_travel(b) for b in done_boxes) + 2) + BELT_MOVE_MARGIN
        if not self._todo_safe_after_belt(todo, distance):
            log("Stage 1", "판정이 끝난 박스를 내보내면 미정렬 박스가 Arm 1 범위를 벗어나 벨트를 움직이지 않는다",
                done=sorted(ids), todo=[b.id for b in todo])
            return "unsafe"
        dx = self.run_belt(lambda: ids <= self.finished | set(self.leaving), "Arm 1이 막혀 판정이 끝난 박스를 먼저 내보냄",
                           todo[0].id if todo else None, distance_mm=distance)
        if ids & self.finished:
            return "exited"
        log("Stage 1", "벨트를 돌려도 판정이 끝난 박스가 나가지 않아 후속 동작으로 넘어간다", done=sorted(ids), moved=dx)
        return "stayed"

    def check_lost(self) -> None:
        """벨트 밖으로 떨어진 박스를 찾아 떨어뜨림으로 남긴다."""
        support = input_area(self.cfg)
        named_faces = getattr(self.cell, "observes_face_ids", True)
        for b in self.belt_boxes():
            if not landed_on_belt(b, support, self.z0) and not self.off_the_end(b.id, b):
                if (not named_faces
                        and abs(b.center[0] - support["center_x"]) <= support["length"] / 2
                        and abs(b.center[1]) <= support["width"] / 2
                        and b.top > self.z0 + 10.0):
                    continue
                self.confirm_lost(b.id, lambda pose: not landed_on_belt(pose, support, self.z0))
        # 벨트에서 멀리 떨어진 박스는 pile()에 들지 않아 위에서 보지 못한다 (seed 19: 미처리로만 남았다). 판정 전 박스가
        # 벨트, 뒤집기 받침, 턴테이블, 트레이, 팔에 없으면 떨어뜨림으로 남긴다
        on_belt = {b.id for b in self.cell.pile()}
        spots = []
        if plate := self.cfg.get("flip_plate"):
            spots.append((np.array(plate["center_xy"], float), np.array(plate["size"], float) / 2 + 30))
        if self.table_job is not None:  # 턴테이블이 비어 있을 때 그 근처에 떨어진 박스를 놓치지 않는다 (seed 5, 17)
            tt = np.array(self.cfg["turntable"]["center_xy"], float)
            spots.append((tt, np.full(2, self.cfg["turntable"]["diameter"] / 2 + 15.0)))
        spots += [(np.array(t["xy"], float), np.array(self.cfg["isolation"]["size"], float) / 2 + 30) for t in self.cfg["isolation"]["trays"]]
        for name in list(self.input_boxes):
            if name in on_belt or name in self.finished or name in self.done or name in self.attached:
                continue
            try:
                c = self.cell.box(name).center
            except KeyError:
                continue
            def outside(pose):
                return not any(np.all(np.abs(pose.center[:2] - at) < half) for at, half in spots)
            if not any(np.all(np.abs(c[:2] - at) < half) for at, half in spots):
                self.confirm_lost(name, outside, include_height=True)

    def confirm_lost(self, name: str, outside, *, include_height: bool = False) -> None:
        verdict = self.confirm(Ask.ARRIVED, name)
        if verdict.check is Check.UNKNOWN:
            self.fail(name, Unconfirmed(Ask.ARRIVED, name, verdict))
        elif verdict.check is Check.NO:
            self.dropped(name, "벨트 이탈 확인")
        elif verdict.pose is not None and outside(verdict.pose):
            x, y, z = verdict.pose.center
            height = f", 높이 {z - self.z0:.0f}" if include_height else ""
            self.dropped(name, f"벨트 밖 ({x:.0f}, {y:.0f}{height})")

    def human_remove_one(self, todo: list[Box], reason: str) -> str:
        """--human-remove: 사람이 박스 하나를 치운 것으로 처리(벨트 밖 먼 곳으로 순간 이동, 떨어뜨림으로 세지 않음).
        치울 박스: 집기 실패가 가장 많은 박스, 같으면 가장 상류(x가 작은) 박스."""
        victim = max(todo, key=lambda b: (self.box_pick_fails.get(b.id, 0), -float(b.center[0])))
        fails = self.box_pick_fails.get(victim.id, 0)
        self.person_takes(victim.id, next((text for key, text in REMOVE_WHY.items() if key in reason), reason) + ". 이 상자를 치워 주세요.")
        self.cell.wait(0.3)  # 기대어 있던 박스가 가라앉게
        self.human_removed_boxes.append(victim.id)
        self.stats["human_removed"] = len(self.human_removed_boxes)
        self.stats["human_removed_boxes"] = list(self.human_removed_boxes)
        self.outcome(victim.id, "사람이 치움", f"{reason} (집기 실패 {fails}회)")
        log("사람 개입", f"사람이 {victim.id}을 치움 ({reason}, 집기 실패 {fails}회, x {victim.center[0]:.0f})",
            box=victim.id, reason=reason, fails=fails, x=round(float(victim.center[0]), 1))
        return victim.id

    def _double_lift_remove_candidates(self, todo: list[Box], lifted_ids: list[str]) -> list[Box]:
        """이중 들림 뒤 사람이 치울 후보: 같이 들린 상자 중 가장 높은(위) 상자를 우선하고, 없으면 미정렬 상자로 돌아간다."""
        gt_now = [b for b in self.belt_boxes() if b.id not in self.done]
        gt_by_id = {b.id: b for b in gt_now}
        lifted = [gt_by_id[oid] for oid in lifted_ids if oid in gt_by_id]
        if lifted:
            return [max(lifted, key=lambda b: (float(b.top), -float(b.center[0])))]
        todo_ids = {b.id for b in todo}
        return [b for b in gt_now if b.id in todo_ids] or gt_now

    def recheck_neighbors(self, verdict: Verdict) -> None:
        """놓은 자리에 상자가 없고 함께 사라진 이웃이 있으면, 이웃이 어디 있는지 새로 본다. 모르면 그 이웃도 사람에게 맡긴다."""
        if verdict.check is not Check.NO:
            return
        for name in verdict.neighbors:
            if name in self.finished:
                continue
            seen = self.confirm(Ask.ARRIVED, name)
            if seen.check is not Check.YES:
                self.fail(name, Unconfirmed(Ask.ARRIVED, name, seen))

    def _placed_on_belt(self, name: str, verdict: Verdict) -> bool:
        if verdict.check is Check.UNKNOWN:
            raise Unconfirmed(Ask.PLACED, name, verdict)
        box = verdict.pose
        if verdict.check is Check.NO or (box is not None and not landed_on_belt(box, self.cfg["belt"], self.z0)):
            self.dropped(self.cell.track_bodies.get(name, name), "Arm 1 운반 또는 놓기 중 벨트 이탈")
            self.recheck_neighbors(verdict)
            return False
        self.stats["line_picks"] += 1
        return True

    def _stage1_pick(self, boxes: list[Box], pickable: list, max_tilt: float = MAX_TILT,
                     direct_fallback: bool = False, presorted: bool = False, choice=None) -> str:
        """pickable 목록에서 놓을 자리가 있는 첫 박스를 집어 벨트 가운데에 놓는다."""
        arm = self.cell.arms["arm1"]
        if choice is None:
            choice = self.choose_slot(boxes, pickable, presorted)
        if choice is None:
            return "no_room"
        b, options, slot = choice
        end_grasp = options[0].end_width is not None
        self._log_planned("집기", b.id)
        grasp_fn = self.arm1_grasps_direct if direct_fallback else self.arm1_grasps
        def refreshed_grasps(new_b, new_boxes):
            return [g for g in grasp_fn(new_b, new_boxes, max_tilt=max_tilt) if (g.end_width is not None) == end_grasp]

        if self.perception == "gt":
            def refresh(n=b.id):
                new_b, new_boxes = self.cell.box(n), self.cell.pile()
                return self.placement_grasps(new_b, refreshed_grasps(new_b, new_boxes), new_boxes, slot)
        else:
            def refresh(n=b.id):
                arm.park()
                new_boxes = self.perceive_belt()
                new_b = next((x for x in new_boxes if x.id == n), None)
                self._plan_boxes = new_boxes
                self._plan_box = {x.id: x for x in new_boxes}
                if new_b is None:
                    log("집기", f"{n} 재집기 인지에서 보이지 않아 중단한다", box=n)
                    return []
                self._log_planned("재집기", n)
                return self.placement_grasps(new_b, refreshed_grasps(new_b, new_boxes), new_boxes, slot)
        with self.using_perceived(boxes, b):
            box_in_grip = self.grasp_box(arm, b.id, options, record=True, refresh=refresh)
            if self._lift_aborted:
                return "double_lift_stop"
            if box_in_grip is None:
                if self.perception != "gt":
                    info = self._perc_info.get(b.id, {})
                    log("집기", f"{b.id} Stage 1 집기 실패 (인지 오차: 위치 {info.get('pos_mm')}mm, 방향 {info.get('yaw_deg')}도, "
                                f"종류 {info.get('est_type')} vs 정답 {info.get('gt_type')}, 층 {info.get('est_layer')} vs {info.get('gt_layer')})",
                        box=b.id, perception_error=info)
                    fail_center = self._plan_box[b.id].center if b.id in self._plan_box else b.center
                else:
                    fail_center = self.cell.box(b.id).center
                if not self.sensor_plan:
                    self.pick_fails[b.id] = (self.fails(b) + 1, fail_center)
                self.box_pick_fails[b.id] = self.box_pick_fails.get(b.id, 0) + 1
                arm.park()
                return "picked"
            b_use = self._plan_box.get(b.id, b)
            try:
                self.lift_to_carry(arm, self.z0 + 40, b_use.id, box_in_grip)
                if self._lift_aborted:
                    return "double_lift_stop"
                extra_z = max(0.0, float(np.abs(box_in_grip[2, :3]) @ (np.asarray(b_use.size) / 2)) - b_use.dims[2] / 2) if b_use.tilt > MAX_TILT else 0.0
                release_gap = self.end_open_gap(self.held_dims(b_use.id)[0]) if end_grasp else OPEN_GAP
                self.place(arm, b_use.id, box_in_grip, (slot, 0.0), 0.0, self.z0 + extra_z,
                           prefer_high=True, release_gap=release_gap)
            except Unreachable as error:
                info = self._perc_info.get(b_use.id) if self.perception != "gt" else None
                note = f" (인지 종류 {info['est_type']} vs 정답 {info['gt_type']}, 위치 오차 {info['pos_mm']}mm)" if info else ""
                log("실패", f"Arm 1이 {b_use.id}을 x {slot:.0f}에 놓지 못함 ({error}){note}. 놓고 다시 본다", box=b_use.id)
                self.release_attach(b_use.id)
                self.record_taken(self.free_arms(person_why(error), ("arm1",)), f"놓을 자세가 없음 ({error})")
                self.box_pick_fails[b.id] = self.box_pick_fails.get(b.id, 0) + 1
                return "picked"
        # 재관측 회귀 시험 전용. 이 값은 계획기와 추적기에 전달하지 않는다.
        offset = self.cfg.get("test_offset_y")
        if self.sensor_plan and offset in (-40, 40) and not getattr(self, "_offset_applied", False):
            actual = self.cell.box(b.id)
            if b.id in self.cell.track_bodies and actual.bottom >= self.z0 - 5:
                self.cell.teleport_pose(self.cell.track_bodies[b.id], actual.center + [0, offset, 0], actual.rot)
                self.cell.wait(0.5)
                self._offset_applied = True
                log("시험", "첫 놓기 후 횡변위 주입", offset=offset)
        verdict = self.confirm(Ask.PLACED, b.id, arm=arm)
        if not self._placed_on_belt(b.id, verdict):
            return "picked"
        if self.perception != "gt" and not self.sensor_plan:
            self._stage1_picks[b.id] = self._stage1_picks.get(b.id, 0) + 1
        now = verdict.pose
        if now is None:
            return "picked"
        square = now.dims[0] - now.dims[1] < 1
        turned = abs(math.degrees(math.remainder(now.yaw, math.pi / 2 if square else math.pi)))
        if np.linalg.norm(now.center[:2] - [slot, 0]) > 15 or turned > math.degrees(YAW_OK) or now.tilt > MAX_TILT:
            self.stats["misplaced"] += 1
            if self.perception != "gt":
                info = self._perc_info.get(b.id, {})
                log("Stage 1", f"{b.id} 잘못 놓임 (인지 오차: 위치 {info.get('pos_mm')}mm, 방향 {info.get('yaw_deg')}도, "
                               f"종류 {info.get('est_type')} vs 정답 {info.get('gt_type')})", box=b.id, perception_error=info)
        log("Stage 1", f"Arm 1이 {b.id}을 x {slot:.0f}에 길이 방향으로 놓음: 목표에서 {np.linalg.norm(now.center[:2] - [slot, 0]):.1f}mm, "
                       f"길이 방향 {math.degrees(math.remainder(now.yaw, math.pi)):.1f}도", box=b.id, sim_box=self.cell.track_bodies.get(b.id, b.id), slot=slot, center=now.center,
            yaw_deg=round(math.degrees(math.remainder(now.yaw, math.pi)), 2))
        return "picked"

    def separate_on_belt(self, split: BeltSplit) -> float | None:
        """닫은 두 손끝을 세운 뒤 벨트를 돌리고, 팔을 뺀 다음 새 장면을 관측한다."""
        arm = self.cell.arms["arm1"]
        direction = math.copysign(1.0, split.distance)
        yaw, tcp = self.fork_pose(np.array([-direction, 0.0]), 0.0, split.turned)
        solve = lambda p: arm.kin.solve_down(p, yaw, tcp)  # noqa: E731
        at = np.array([*split.contact, self.z0 + FORK_HEIGHT])
        above = at + [0, 0, 70]
        q_above = solve(above)
        if self.stand_motions and not self.stand_push_path_free(arm, solve, at, at, self.fork_jaw(0.0)):
            return None
        if q_above is None:
            return None
        try:
            arm.gripper(self.fork_jaw(0.0), 0.3)
            arm.move(q_above)
            arm.line(solve, above, at, 60)
        except Unreachable as error:
            log("Stage 1", f"벨트 분리 자세가 닿지 않음 ({error})", box=split.box_id)
            arm.park()
            return None
        actual = arm.kin.grip(arm.joints()[:-1], tcp)[:3, 3]
        try:
            if np.linalg.norm(actual - at) > 4:
                log("Stage 1", "막대가 목표에 닿지 않아 벨트 분리를 취소함", box=split.box_id)
                return 0.0
            self.cell.touched((split.box_id,))
            distance = self.run_belt(lambda: False, f"{split.box_id} 옆에 닫은 손끝을 세우고 벨트 분리",
                                     distance_mm=split.distance, confirm_exits=False)
        finally:
            try:
                arm.line(solve, at, above, 60)
            finally:
                arm.park()
        self.confirm_leaving()  # 손끝이 벨트에 내려가 있는 동안에는 위에서 볼 수 없다
        return distance

    def stage1_step(self, boxes: list[Box], todo: list[Box]) -> str:
        """Arm 1의 동작 하나. 반환: picked, pushed, no_room(놓을 자리가 없음), stuck"""
        arm = self.cell.arms["arm1"]
        self.step += 1
        if self.cell.has_camera("assist"):
            save(f"stage1/{self.step:02d}_assist.png", self.cell.shoot("assist")["rgb"])
        if self.sensor_plan:
            for decision, payload in self.basic_choices(boxes, todo):
                log("관측 판단", str(decision), frame=self._perc_step, tracks=self.observations(boxes), decision=decision)
                action = decision["action"]
                if action == "advance":
                    duration = decision["distance"] / self.cfg["belt"]["speed"]
                    self.run_belt(lambda: False, "앞 정렬 상자를 하류로 보내고 다시 촬영", limit_s=duration)
                    return "advanced"
                if action == "pick":
                    choice, tilt = payload
                    self.note_command(decision, boxes)
                    return self._stage1_pick(boxes, [], max_tilt=tilt, choice=choice)
                if action == "split":
                    distance = self.separate_on_belt(payload)
                    if distance is None:
                        continue
                    if abs(distance) >= abs(payload.distance) - self.cfg["belt"]["speed"] / 60:
                        self.note_command(decision, boxes)
                    return "advanced" if distance else "stuck"
                if action == "push":
                    elevated = "height" in decision
                    if elevated:
                        self.note_command(decision, boxes)
                    try:
                        self._log_planned("밀기", payload.box_id)
                        self.push(payload)
                    except Unreachable as error:
                        log("Stage 1", f"밀기 자세가 닿지 않음 ({error}). 다음 후보", box=payload.box_id)
                        arm.park()
                        if elevated:
                            return "stuck"
                        continue
                    if not elevated:
                        self.note_command(decision, boxes, push=payload)
                    return "pushed"
                if action == "stuck" and decision.get("plan_timed_out"):
                    return "plan_timeout"
                if action == "stuck":
                    self.explain_stuck(boxes, todo)
                return action
        budget = self.plan_budget()

        def timed_out(action):
            if budget is None or not budget.expired():
                return False
            log("Stage 1", "Arm 1 계획 시간 제한에 도달", plan_timed_out=True, action=action)
            return True

        if timed_out("stuck"):
            return "plan_timeout"
        if self.human_remove:
            pick_ok = lambda b: self.box_pick_fails.get(b.id, 0) < 2 and (self.perception == "gt" or self._stage1_picks.get(b.id, 0) < 3)  # noqa: E731
        else:
            pick_ok = lambda b: self.fails(b) < 2 and (self.perception == "gt" or self._stage1_picks.get(b.id, 0) < 3)  # noqa: E731
        pickable = [(b, g) for b in todo if pick_ok(b) and (g := self.arm1_grasps(b, boxes))]
        log("Stage 1", f"벨트 위 {len(boxes)}개 중 줄 서지 않은 박스 {[b.id for b in todo]}, 집을 수 있는 것 {[b.id for b, _ in pickable]}",
            boxes={b.id: b.center for b in boxes}, todo=[b.id for b in todo])
        if pickable:
            choice = self.choose_slot(boxes, pickable, budget=budget)
            if choice is not None:
                timed_out("pick")
                return self._stage1_pick(boxes, [], choice=choice)
            if timed_out("stuck"):
                return "plan_timeout"
            if not self.cfg.get("stage1", {}).get("belt_split") or self.no_push:
                return "no_room"
        if self.no_push:
            direct = []
            for b in todo:
                if not pick_ok(b):
                    continue
                g = self.arm1_grasps_direct(b, boxes)
                if g:
                    direct.append((b, g, self._grasp_neighbor_overlap(g[0], b, boxes)))
            if direct:
                direct.sort(key=lambda x: (self.is_layer0(x[0]), x[2], abs(x[1][0].shift)))
                timed_out("pick")
                log("Stage 1", f"--no-push: 밀기 없이 이웃과 덜 겹치는 집기 시도 {[f'{b.id}(겹침 {ov:.0f}mm^2)' for b, _, ov in direct]}",
                    direct=[b.id for b, _, _ in direct])
                return self._stage1_pick(boxes, [(b, g) for b, g, _ in direct], direct_fallback=True, presorted=True)
            tilted = [(b, g) for b in todo if MAX_TILT < b.tilt <= PILE_MAX_TILT and pick_ok(b)
                      and (g := self.arm1_grasps_direct(b, boxes, max_tilt=PILE_MAX_TILT))]
            if tilted:
                tilted.sort(key=lambda x: (self.is_layer0(x[0]), self._grasp_neighbor_overlap(x[1][0], x[0], boxes), abs(x[1][0].shift)))
                timed_out("pick")
                log("Stage 1", f"--no-push: 기운 위층 박스 {[b.id for b, _ in tilted]}을 집어 본다", tilted=[b.id for b, _ in tilted])
                return self._stage1_pick(boxes, tilted, max_tilt=PILE_MAX_TILT, direct_fallback=True, presorted=True)
            if timed_out("stuck"):
                return "plan_timeout"
            self.explain_stuck(boxes, todo)
            return "stuck"
        pushes = self.push_options(boxes, todo, budget=budget)
        if timed_out("push" if pushes else "stuck") and not pushes:
            return "plan_timeout"
        for p in pushes[:4]:
            try:
                self._log_planned("밀기", p.box_id)
                if self.push_scorer is not None and getattr(self, "last_push_scores", None):
                    top = [(q.box_id, round(float(q.distance)), round(s, 2)) for q, s in self.last_push_scores[:3]]
                    log("Stage 1", f"학습 모델 밀기 점수 상위 {top}", push_scores=top)
                with budget.pause() if budget is not None else contextlib.nullcontext():
                    self.push(p)
                if p.gain < 1:
                    self._prep_pushes += 1
                    log("Stage 1", f"{p.box_id} 준비 밀기 ({self._prep_pushes}번째): 바로 집기는 늘지 않는 밀기 ("
                        f"{'학습 모델 점수' if self.push_scorer is not None else '다음 밀기로 집을 박스가 생김'})",
                        box=p.box_id, prep_push=self._prep_pushes)
                return "pushed"
            except Unreachable as error:
                log("Stage 1", f"{p.box_id} 밀기 자세가 닿지 않음 ({error}). 다음 후보", box=p.box_id)
                with budget.pause() if budget is not None else contextlib.nullcontext():
                    arm.park()
        if timed_out("stuck"):
            return "plan_timeout"
        splits = self.belt_split_options(boxes, todo, budget=budget)
        if timed_out("split" if splits else "stuck") and not splits:
            return "plan_timeout"
        for split in splits:
            with budget.pause() if budget is not None else contextlib.nullcontext():
                distance = self.separate_on_belt(split)
            if distance is not None:
                return "advanced" if distance else "stuck"
        if timed_out("stuck"):
            return "plan_timeout"
        # 반듯이 놓인 집기·밀기·분리 후보가 모두 없으면, 위층에 비스듬히 얹힌(15~25도) 박스를 집어 더미를 푼다 (seed 15)
        tilted = [(b, g) for b in todo if MAX_TILT < b.tilt <= PILE_MAX_TILT and pick_ok(b)
                  and (g := self.arm1_grasps(b, boxes, max_tilt=PILE_MAX_TILT))]
        if tilted:
            timed_out("pick")
            log("Stage 1", f"반듯한 집기·밀기 후보가 없어 기운 위층 박스 {[b.id for b, _ in tilted]}을 집어 본다",
                tilted=[b.id for b, _ in tilted])
            return self._stage1_pick(boxes, tilted, max_tilt=PILE_MAX_TILT)
        if timed_out("stuck"):
            return "plan_timeout"
        if pickable:
            return "no_room"
        self.explain_stuck(boxes, todo)
        return "stuck"

    def explain_stuck(self, boxes: list[Box], todo: list[Box]) -> None:
        """Arm 1이 집지도 밀지도 못할 때 박스마다 까닭을 남긴다."""
        reasons = {}
        for b in todo:
            levels = getattr(self, "side_evidence", {}).get(b.id, {}).get("mask_levels_mm")
            if levels:
                reasons[b.id] = f"마스크 하나에 높이가 다른 윗면 {levels}mm가 있어 집기와 밀기를 보류"
                continue
            why = []
            if b.tilt > MAX_TILT:
                why.append(f"{math.degrees(b.tilt):.0f}도 기움")
            if covered(b, boxes):
                why.append("위에 박스가 얹힘")
            if not self.is_layer0(b):
                why.append(f"바닥에서 {b.bottom - self.z0:.0f}mm 떠 있음")
            all_g = grasps(b, boxes, self.tray, self.depth, GRIP_DEPTH)
            reach = self.reachable("arm1", b, boxes)
            if b.tilt <= MAX_TILT and not covered(b, boxes):
                blade = f"푸셔 자리까지 빈 것 {len(self.arm1_grasps(b, boxes))}개" if self.blade else "푸셔 없음"
                why.append(f"집기 후보 {len(all_g)}개 중 팔이 닿는 것 {len(reach)}개, {blade}")
            if self.fails(b) >= 2:
                why.append("이 자리에서 집기 두 번 실패")
            if self.perception != "gt" and self._stage1_picks.get(b.id, 0) >= 3:
                why.append("같은 박스를 3번 넘게 다시 놓아도 줄이 맞지 않음")
            reasons[b.id] = ", ".join(why) or "까닭 모름"
        by_id = {b.id: b for b in boxes}
        log("Stage 1", "Arm 1이 집지도 밀지도 못하는 까닭: " + "; ".join(f"{k} ({v}, x {by_id[k].center[0]:.0f})" for k, v in reasons.items()),
            reasons=reasons, poses={b.id: {"center": b.center.round(1).tolist(), "rot": b.rot.round(4).tolist()} for b in boxes})

    def _free_spot_2d(self, boxes: list[Box], b: Box, check_depth: bool = False) -> tuple[float, float] | None:
        """1차원 줄 세우기 자리(y=0)가 없을 때, 집을 수 있는 박스를 평평하게 치워 앞쪽 박스를 풀 벨트 위 2차원 빈자리."""
        others = [o for o in boxes if o.id != b.id]
        half_l, half_w = b.dims[0] / 2, b.dims[1] / 2
        y_lim = self.cfg["belt"]["width"] / 2 - half_w - 5.0
        if y_lim < 0:
            return None
        use_depth = check_depth and self.perception != "gt" and self._perc_depth is not None and self._perc_cam is not None
        excl = self._perc_masks.get(b.id) if use_depth else None
        for sx in np.arange(self.slot_min(half_l), max(self.slot_xs) + 0.1, 10.0):
            for sy in sorted(np.arange(-y_lim, y_lim + 0.1, 5.0), key=lambda v: -abs(v)):
                cand = Box(b.id, b.product, np.array([float(sx), float(sy), self.z0 + b.dims[2] / 2]), np.eye(3), b.dims, "")
                if any(_sep_axis_overlap(cand.footprint(), o.footprint(), margin=10.0) for o in others):
                    continue
                if not any(g.end_width is None and g.shift == 0 for g in self.arm1_grasps(cand, [cand, *others])):
                    continue
                if use_depth:
                    occ, _, _ = perc.slot_occupied(self._perc_cam, self._perc_depth, self.z0, (sx, sy), (b.dims[0], b.dims[1]), exclude_mask=excl)
                    if occ:
                        continue
                return float(sx), float(sy)
        return None

    def set_aside(self, boxes: list[Box], todo: list[Box]) -> bool:
        """놓을 자리도 스캔 지점으로 보낼 박스도 없을 때, 집을 수 있는 todo 박스를 벨트 위 2차원 빈자리로 옮겨 막힌 앞 박스를 푼다."""
        arm = self.cell.arms["arm1"]
        pick_ok = lambda b: self.fails(b) < 2 and (self.perception == "gt" or self._stage1_picks.get(b.id, 0) < 3)  # noqa: E731
        front_x = max(b.center[0] for b in todo)
        for max_tilt in (MAX_TILT, PILE_MAX_TILT):
            cands = [(b, g) for b in todo if pick_ok(b) and b.tilt <= max_tilt and (g := [g for g in self.arm1_grasps(b, boxes, max_tilt=max_tilt) if g.end_width is None])]
            cands.sort(key=lambda x: (-round(x[0].top), -x[0].center[0]))
            for b, options in cands:
                spot = self._free_spot_2d(boxes, b, check_depth=self.perception != "gt")
                if spot is None:
                    continue
                if b.tilt <= MAX_TILT and self.is_layer0(b) and spot[0] >= b.center[0] - 20.0 and b.center[0] < front_x - 10.0:
                    continue
                log("Stage 1", f"줄 세울 자리가 없어 {b.id}을 벨트 위 빈자리 ({spot[0]:.0f}, {spot[1]:.0f})로 옮겨 앞 박스를 푼다",
                    box=b.id, spot=list(spot))
                self._log_planned("치우기", b.id)
                with self.using_perceived(boxes, b):
                    box_in_grip = self.grasp_box(arm, b.id, options, record=True)
                    if box_in_grip is None:
                        self._lift_aborted = False
                        arm.park()
                        return False
                    b_use = self._plan_box.get(b.id, b)
                    try:
                        self.lift_to_carry(arm, self.z0 + 40, b_use.id, box_in_grip)
                        if self._lift_aborted:
                            self._lift_aborted = False
                            return False
                        extra_z = max(0.0, float(np.abs(box_in_grip[2, :3]) @ (np.asarray(b_use.size) / 2)) - b_use.dims[2] / 2) if b_use.tilt > MAX_TILT else 0.0
                        self.place(arm, b_use.id, box_in_grip, spot, 0.0, self.z0 + extra_z, prefer_high=True)
                    except Unreachable as error:
                        log("실패", f"Arm 1이 {b_use.id}을 ({spot[0]:.0f}, {spot[1]:.0f})에 치우지 못함 ({error})", box=b_use.id)
                        self.release_attach(b_use.id)
                        self.record_taken(self.free_arms(person_why(error), ("arm1",)), f"놓을 자세가 없음 ({error})")
                        return False
                if not self._placed_on_belt(b.id, self.confirm(Ask.PLACED, b.id, arm=arm)):
                    return False
                if self.perception != "gt":
                    self._stage1_picks[b.id] = self._stage1_picks.get(b.id, 0) + 1
                return True
        return False

    def make_room(self, boxes: list[Box], todo: list[Box]) -> bool:
        """뒤쪽에 박스 하나 놓을 자리가 나도록 벨트를 움직인다. 줄 서지 않은 박스가 Arm 1이 닿는 곳을, 줄 선 박스가 스캔 지점을 넘지 않을 때만."""
        rear = min(x_span(b)[0] for b in boxes)
        todo_ids = {b.id for b in todo}
        ahead = [b.center[0] for b in boxes if b.id not in self.done and b.id not in todo_ids]
        ahead_limit = self.scan_xy[0] - max(ahead) if ahead else 1e9
        # 지금 집을 수 있는 todo 박스가 들어갈 만큼만 움직인다 (집지 못할 긴 박스 때문에 불필요하게 멀리 밀지 않는다)
        pickable_todo = [b for b in todo if self.arm1_grasps(b, boxes)] or todo
        need = None
        blocked_by_reach = False
        for half in sorted({b.dims[0] / 2 for b in pickable_todo}, reverse=True):
            for gap in (LINE_GAP, LINE_GAP_TIGHT):
                cand = self.slot_min(half) + half + gap - rear + 2
                if 0 < cand <= ahead_limit:
                    if self._todo_safe_after_belt(todo, cand):
                        need = cand
                        break
                    blocked_by_reach = True
            if need is not None:
                break
        if need is None:
            # 판정이 끝나 벨트에 남은 박스를 내보내는 짧은 이동으로 빈자리가 나는지 확인한다
            done_boxes = [b for b in boxes if b.id in self.done]
            if done_boxes:
                cand = max(self.exit_travel(b) for b in done_boxes) + 2
                if 0 < cand <= ahead_limit and self._todo_safe_after_belt(todo, cand):
                    sim = [moved(b, np.array([cand, 0.0])) for b in boxes if not (b.id in self.done and self.exited(b, cand))]
                    if any(self.free_slot(sim, b.id) is not None for b in pickable_todo):
                        need = cand
        if need is None:
            if blocked_by_reach:
                log("벨트", f"놓을 자리를 만들려던 벨트 이동이 줄 서지 않은 박스 {[b.id for b in todo]}를 Arm 1 범위 밖으로 밀어 움직이지 않는다",
                    todo=[b.id for b in todo])
            return False
        ref = min(boxes, key=lambda b: b.center[0]).id
        x0 = self.cell.box(ref).center[0]
        self.run_belt(lambda: self.cell.box(ref).center[0] - x0 >= need, f"Arm 1이 놓을 자리를 만들려고 벨트를 {need:.0f}mm 움직임", ref)
        return True

    # -- 스캔 지점 --
    def to_scan_point(self, name: str) -> None:
        sx = self.scan_xy[0]
        self.run_belt(lambda: self.cell.box(name).center[0] >= sx - 0.5, f"{name}을 스캔 지점으로 옮김", name)

    def prescan_at_scan(self, name: str) -> dict:
        """Arm 2가 움직이기 전에 고정 카메라(+거울 가상 카메라)로 스캔 지점의 윗면과 가까운 옆면(+y)을 먼저 읽는다.
        거울 가상 카메라 영상은 실물 45도 거울처럼 좌우를 뒤집어 저장해 prescan.py의 같은 좌우 뒤집기 경로를 탄다."""
        if not self.prescan_enabled or self.prescan_cam_name not in self.cfg["cameras"]:
            return {}
        self.stats["prescan_calls"] += 1
        k = self.stats["prescan_calls"]
        b = self.cell.box(name)
        top_shot, top_usable = self._shoot_usable(self.prescan_cam_name, subframes=24)
        if not top_usable:
            log("사전 스캔", f"{name}: {self.prescan_cam_name} 영상이 비어 있어 사전 스캔 건너뜀", box=name, reason="unusable_photo")
            return {}
        top_rgb = top_shot["rgb"]
        top_cam = self.cell.camera_model(self.prescan_cam_name)
        save(f"prescan/{k:02d}_{name}_top.jpg", cv2.resize(top_rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        top_roi = PrescanROI(flip_x=False, cam=top_cam)
        mirror_roi = None
        if self.prescan_mirror_cam_name and self.prescan_mirror_cam_name in self.cfg["cameras"]:
            mirror_shot, mirror_usable = self._shoot_usable(self.prescan_mirror_cam_name, subframes=24)
            if mirror_usable:
                raw_mirror = mirror_shot["rgb"]
                mirror_cam = self.cell.camera_model(self.prescan_mirror_cam_name)
                # 시뮬레이션 가상 카메라는 정상 상을 찍으므로, 실물 거울처럼 좌우를 뒤집어 저장하고 같은 판독 경로에 넣는다.
                mirror_rgb = np.ascontiguousarray(raw_mirror[:, ::-1]) if self.prescan_mirror_flip_x else raw_mirror
                save(f"prescan/{k:02d}_{name}_mirror.jpg", cv2.resize(mirror_rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
                mirror_roi = PrescanROI(flip_x=self.prescan_mirror_flip_x, cam=mirror_cam, image=mirror_rgb)
        results = run_prescan(top_rgb, b, top_roi, mirror_roi, min_px_per_bar=self.prescan_min_px)
        hits = {f: r.code for f, r in results.items() if r.code is not None}
        if hits:
            self.stats["prescan_hits"] += 1
        summary_parts = [
            f"{f}/{r.source}:{'읽음 ' + r.code if r.code else ('없음' if r.reliable else '화질미달')}({r.px_per_bar:.1f}px)"
            for f, r in results.items()
        ]
        log("사전 스캔", f"{name}: {', '.join(summary_parts)}", box=name,
            results={f: {"code": r.code, "reliable": r.reliable, "px_per_bar": round(r.px_per_bar, 2), "source": r.source}
                     for f, r in results.items()})
        return results

    def _top_box_crop_feature(self, name: str) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """위 top 컬러 카메라에서 상자 영역만 잘라 특징을 뽑는다 (정답 자세 사용)."""
        if "top" not in self.cfg["cameras"] or self.features is None:
            return None, None, None
        top_mode = normalize_camera_mode(self.cfg["cameras"]["top"].get("color_mode", "color"))
        shot, usable = self._shoot_usable("top")
        rgb = shot["rgb"]
        if not usable or is_monochrome(rgb, camera_mode=top_mode):
            return None, rgb, None
        # 정답 자세 사용: 위 top 카메라 화면에서 상자 8개 꼭짓점을 투영해 자른다.
        b = self.cell.box(name)
        cam = self.cell.camera_model("top")
        half = np.asarray(b.size, float) / 2.0
        corners3 = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
        world = corners3 @ b.rot.T + b.center
        px = project(cam["eye"], cam["look"], cam["up"], world, cam["hfov"], cam["res"])
        h, w = rgb.shape[:2]
        hull = cv2.convexHull(np.round(px).astype(np.int32))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 1)
        inside = mask > 0
        if not inside.any():
            return None, rgb, None
        return self.features(rgb, inside), rgb, inside

    def find_barcode(self, name: str, *, handling_plan=None) -> tuple[str | None, np.ndarray | None, list[dict]]:
        """손목 카메라로 윗면을 보고, 못 읽으면 다른 면을 보고, 바코드 면이 위로 올 때까지 굴린다. 반환: (바코드, 윗면 외관 특징, 본 면 목록)

        stage2.prescan이 켜져 있으면 Arm 2가 움직이기 전에 고정 카메라(+거울)로 윗면·가까운 옆면을 먼저 읽고,
        화질 기준을 통과한 면만 seen에 넣어 불필요한 탐색과 확인용 180도 돌리기를 줄인다.
        외관 특징(gallery)과 파손 검사(ref_flats)에 필요한 손목 윗면 사진은 계속 찍는다.
        """
        class _FindBarcodeOps:
            observes_face_ids = getattr(self.cell, "observes_face_ids", True)

            def reset_seen_flats(inner, n: str) -> None:
                self.seen_flats = (n, [])
                self._pose_seen_faces = set()
                self._unusable_faces = (n, set())
                self._inspect_attempted = set()

            def is_unusable_face(inner, n: str, face: str) -> bool:
                return self._is_unusable_face(n, face)

            def box(inner, n: str) -> Box:
                return self.cell.box(n)

            def placed_pose(inner) -> Box | None:
                return self._last_scan_placement

            def prescan(inner, n: str) -> dict:
                return self.prescan_at_scan(n)

            def scan(inner, n: str):
                return self.scan(n)

            def record_first_pass(inner, n: str, read_code: str | None) -> None:
                if n not in self.first_pass_reads:
                    ans = self.answer(n)
                    if ans is not None and "product" in ans:
                        want_code = ean13(ans["product"])[0]
                        self.first_pass_reads[n] = (read_code == want_code)

            def inspect_far(inner, n: str, c: str) -> None:
                self.inspect_far(n, c)

            def is_tracked(inner, n: str) -> bool:
                return n in self.tracked

            def tracked_code(inner, n: str) -> str:
                return self.tracked[n]

            def wrist_read(inner, n: str, which: str):
                return self.wrist_read(n, which)

            def show_at_inspect(inner, n: str):
                ins_code, ins_face, ins_shown, ins_dropped = self.show_at_inspect(n)
                if ins_dropped:
                    self._stage2_dropped = True
                return ins_code, ins_face, ins_shown, ins_dropped

            def inc_stat(inner, key: str) -> None:
                self.stats[key] += 1

            def log_stage2(inner, n: str, text: str, **kw) -> None:
                log("Stage 2", text, box=n, **kw)

            def turn_around(inner, n: str) -> bool:
                return self.turn_around(n)

            def turn_quarter(inner, n: str) -> bool:
                return self.turn_quarter(n)

            def roll_limit(inner, h: float, w: float) -> float:
                return self.roll_limit(h, w)

            def roll_up(inner, n: str, far: str) -> bool:
                return self.roll_up(n, far)

        code, feature, shown, code_on_top = run_find_barcode(
            _FindBarcodeOps(),
            name,
            prescan_enabled=self.prescan_enabled,
            handling_plan=handling_plan,
            roll_margin=ROLL_MARGIN,
        )
        self.code_on_top = code_on_top
        return code, feature, shown

    def _record_inspect_barcode(self, name: str, ins_code: str, ins_face: str | None) -> bool:
        """검사 카메라에서 처음 바코드를 읽었을 때 기록하고, 굴려 올릴 수 없는 면인지 반환한다."""
        b_now = self.cell.box(name)
        unrollable = bool(ins_face and ins_face not in rollable_faces(b_now))
        if unrollable:
            self.stats["end_reads"] += 1
            log("Stage 2", f"{name}: 검사 카메라에서 {FACE_KO[ins_face]}({ins_face}) 바코드 {ins_code}를 읽음. "
                           f"끝면은 굴려 올릴 수 없어 읽은 값으로 판정한다", box=name, face=ins_face)
        else:
            log("Stage 2", f"{name}: 검사 카메라에서 {FACE_KO.get(ins_face, ins_face)}({ins_face}) 바코드 {ins_code}를 읽음. "
                           f"읽은 값으로 판정한다", box=name, face=ins_face)
        return unrollable

    def _evaluate_and_record(self, name: str, code: str | None, appearance: tuple[int | None, float | None],
                             shown: list[dict], note: str) -> tuple[dict, list]:
        """최종 파손 검사, 판정, 통계·판정 로그 기록을 수행한다 (기존 경로와 one-grip 경로 공용)."""
        ans = flow.box_answer(self.cell, name)
        size = self.cell.box(name).size
        damage, faces_checked, damage_face, damaged = 0.0, [], None, False
        seen_for_table = list(self.seen_flats[1]) if self.seen_flats is not None and self.seen_flats[0] == name else []
        unusable_rec = getattr(self, "_unusable_faces", None)
        unusable_faces = sorted(
            (unusable_rec[1] if unusable_rec is not None and unusable_rec[0] == name else set())
            | {str(item["face"]) for item in shown if item.get("reason") == "unusable_photo" and item.get("face") in FACES}
        )
        unusable_photo = bool(unusable_faces) or any(item.get("reason") == "unusable_photo" for item in shown)
        inspect_blocked = any(item.get("reason") == "inspect_blocked" for item in shown)
        if inspect_blocked:
            appearance = (None, None)
            note += " 검사 카메라 가려짐으로 보류"
        appearance_unavailable = appearance[1] is None
        appearance_source = "wrist" if not appearance_unavailable else None
        if not inspect_blocked and appearance_unavailable and self.wrist_color_mode == "mono":
            ins_mode = normalize_camera_mode((self.cfg.get("cameras") or {}).get("inspect", {}).get("color_mode", "color")) or "color"
            color_candidates = [
                ("inspect", fl, None, ins_mode)
                for _, v, fl, _ in seen_for_table
                if v == "inspect"
            ]
            top_mode = normalize_camera_mode((self.cfg.get("cameras") or {}).get("top", {}).get("color_mode", "color")) or "color"
            resolved = resolve_color_appearance(
                color_candidates,
                self.gallery,
                size,
                feature_fn=self.features,
                top_guesser=self.top_guesser,
                top_feature=self._box_top_feature,
                top_camera_mode=top_mode,
                wrist_color_mode=self.wrist_color_mode,
            )
            appearance = resolved.appearance
            appearance_unavailable = resolved.unavailable
            appearance_source = resolved.source
            _, registered_faces = self.registered_inspect.get(self.db.get(code), (None, None))
            if appearance_source == "inspect" and registered_faces is not None and not registered_faces:
                # 턴테이블 사진만으로 등록한 상품이다. 두 카메라의 빛이 달라 같은 상자도 0.57을 넘지 못하므로 파손으로 몰지 않고 보류한다
                appearance, appearance_unavailable, appearance_source = (None, None), True, None
                note += " 외관 판정 불가(검사 카메라 등록 사진 없음)"
            elif appearance_unavailable:
                note += " 외관 판정 불가(흑백 손목·컬러 영상 없음)"
            elif appearance_source:
                note += f" 외관 컬러 대체({appearance_source})"
        if not inspect_blocked and code in self.db and seen_for_table:
            damage, faces_checked, damage_face, damaged = self.check_flats_damage(name, self.db[code], seen_for_table, save_imgs=True)
            if faces_checked:
                self.stats["damage_checked"] += 1
                self.stats["damage_faces"] += len(faces_checked)
            note += f" 파손 검사: {', '.join(faces_checked) if faces_checked else '같은 크기의 등록 사진이 없다'}"
        self.seen_flats = None
        self._unusable_faces = None
        if ans is not None and "product" in ans:
            want_code = ean13(ans["product"])[0]
            if code == want_code:
                self.final_barcode_reads[name] = True
            else:
                self.final_barcode_reads.setdefault(name, False)
        appearance_threshold = INSPECT_MATCH_THRESHOLD if appearance_source == "inspect" else MATCH_THRESHOLD
        if inspect_blocked:
            verdict = {"result": "hold", "product": self.db.get(code), "reason": "inspect_blocked"}
        else:
            verdict = judge(
                code,
                self.db,
                appearance,
                appearance_threshold,
                damaged,
                appearance_unavailable=appearance_unavailable,
            )
            if unusable_photo and verdict["result"] in ("normal", "barcode_damage", "hold"):
                verdict = {"result": "hold", "product": self.db.get(code), "reason": "unusable_photo"}
                if unusable_faces:
                    note += f" 촬영 영상 비어 보지 못한 면({', '.join(unusable_faces)})으로 보류"
                else:
                    note += " 촬영 영상 비어 있음으로 보류"
        if ans is not None and "product" in ans and "barcode" in ans:
            hurt = f"파손 {ans['damage']}({ans['damage_face']})" if ans.get("damage") else "파손 없음"
            who = f"{name}(상품 {ans['product']}, 바코드 {ans['barcode']}, {hurt})"
        else:
            who = name
        app_txt = f"{appearance[0]} ({appearance[1]:.3f})" if appearance[1] is not None else "판정 불가"
        extra_log = {"appearance_unavailable": True} if appearance_unavailable else {}
        log("판정", f"{who}: "
                   f"{[s['face'] + ' ' + s['result'] for s in shown]}, 외관 {app_txt} "
                   f"(카메라 {appearance_source or '없음'}, 기준 {appearance_threshold:.2f}), "
                   f"바뀐 자리 {damage:.1%} → {verdict['result']}" + (f" ({note.strip()})" if note else ""),
            box=name, verdict=verdict, shown=shown, appearance=appearance,
            appearance_source=appearance_source, appearance_threshold=appearance_threshold,
            damage=damage, damage_face=damage_face,
            faces_checked=faces_checked, again=self.reinducted.get(name, 0),
            first_pass_read=self.first_pass_reads.get(name, False),
            final_read=self.final_barcode_reads.get(name, False), **extra_log)
        if self.handling_cards_enabled:
            card_product = (
                format_product_label(verdict["product"])
                if code is not None and code in self.db and verdict.get("product") is not None
                else None
            )
            read_face = barcode_read_face(shown, code)
            self.handling_cards = update_handling_cards(
                self.handling_cards,
                product=card_product,
                barcode_face=read_face,
                rolls=self._box_rolls,
                verdict_result=verdict["result"],
                save_path=self.handling_cards_path,
            )
            if (
                verdict["result"] == "normal"
                and card_product is not None
                and self.top_guesser is not None
                and self._box_top_feature is not None
            ):
                top_mode = normalize_camera_mode(self.cfg["cameras"]["top"].get("color_mode", "color"))
                self.top_guesser.add_normal(
                    self._box_top_feature,
                    card_product,
                    size,
                    camera="top",
                    camera_mode=top_mode,
                    verdict="normal",
                )
        if self.harvester is not None:
            ins_mode = normalize_camera_mode((self.cfg.get("cameras") or {}).get("inspect", {}).get("color_mode", "color")) or "color"
            harvest_views = [
                (
                    "inspect" if view == "inspect" else "wrist",
                    face,
                    flat,
                    None,
                    ins_mode if view == "inspect" else self.wrist_color_mode,
                )
                for face, view, flat, _ in seen_for_table
            ]
            harvest_normal_views(
                self.harvester,
                views=harvest_views,
                product=verdict.get("product"),
                barcode=code,
                verdict=verdict["result"],
                damaged=(damaged or verdict["result"] == "item_damage"),
            )
        return verdict, seen_for_table

    # -- 정상 자리: 벨트 끝으로 흘려 보낼 수 없는 셀에서 Arm 2가 정상 상자를 내려놓는 책상 위 구역 (설정의 normal_spot) --
    def boxes_in_spot(self, but: str = "") -> dict[str, Box]:
        """정상 자리에 있는 상자. 셀이 보고 있으면 본 자세를, 아니면 놓고 나서 본 자세를 쓴다."""
        seen = {n: b for n, b in self.cell.observed.items() if self.spot.inside(b)}
        return {n: b for n, b in (self.spot_boxes | seen).items() if n != but}

    def empty_spot(self) -> None:
        """정상 자리의 상자를 사람이 한 번에 모두 비운다. 공정 뒤의 일이라 사람 개입 집계에 넣지 않는다."""
        names = sorted(self.boxes_in_spot())
        self.cell.ask_person(names[0], SPOT_FULL_WHY, also=tuple(names[1:]))
        self._clear_box_history()
        self.spot_boxes.clear()
        self.cell.wait(0.3)
        self.stats["spot_emptied"] += 1
        self.stats["spot_emptied_boxes"] += names
        log("정상 자리", f"사람이 정상 자리의 상자 {len(names)}개를 비움: {', '.join(names)}", boxes=names, reason="spot_full")

    def _spot_grasps(self, name: str) -> list:
        """스캔 지점의 상자를 정상 자리에 놓을 수 있게 집는 방법. 긴 상자는 가운데에서 비껴 집어야 손이 검사 카메라 집에 닿지 않는다."""
        b, placed, out = self.cell.box(name), list(self.boxes_in_spot(but=name).values()), []
        for g in self.reachable("arm2", b, self.cell.pile()):
            in_grip, turn = np.eye(4), rot_z(-g.finger_yaw)
            in_grip[:3, :3], in_grip[:3, 3] = turn @ b.rot, turn @ (b.center - g.point)
            if self.spot.find(Held(g.end_width or b.dims[1], float(g.point[2] - b.bottom), in_grip, b), placed) is not None:
                out.append(g)
                if len(out) == 2:  # 하나가 막히면 쓸 다음 후보까지만 찾는다
                    break
        return out

    def carry_to_spot(self, name: str) -> None:
        """스캔 지점에 놓인 정상 상자를 정상 자리로 옮긴다. 자리가 없으면 팔이 빈손일 때 사람을 불러 구역을 비운다."""
        options = self._spot_grasps(name)
        if not options and self.boxes_in_spot(but=name):
            self.empty_spot()
            self._require_inspection_identity(name)
            options = self._spot_grasps(name)
        if not options:
            raise RuntimeError(f"정상 자리에 {name}을 놓을 곳이 없다")
        box_in_grip = self.grasp_box(self.cell.arms["arm2"], name, options, record=False)
        if box_in_grip is None:
            raise RuntimeError(f"Arm 2가 정상 자리로 옮길 {name}을 집지 못했다")
        if not self._place_held_to_spot(name, box_in_grip):
            self._place_held_at_scan(name, box_in_grip, self.scan_yaw, (0.0, math.pi), "정상 자리에 놓지 못한 뒤")
            raise RuntimeError(f"정상 자리에 {name}을 놓을 곳이 없다")

    def _place_held_to_spot(self, name: str, box_in_grip: np.ndarray) -> bool:
        """든 정상 상자를 정상 자리에 내려놓고, 놓인 것을 확인한 뒤에만 정상 완료로 적는다. 놓을 자리가 없으면 든 채로 False."""
        arm = self.cell.arms["arm2"]
        width, height = self.held_dims(name)
        spot = self.spot.find(Held(width, height, box_in_grip, self.cell.box(name)), list(self.boxes_in_spot(but=name).values()))
        if spot is None:
            return False
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        if self.check_hold(arm, name, box_in_grip, "정상 자리로 옮기기 직전") > 40:
            self.dropped(name, "정상 자리로 옮기기")
            return True
        self._inspect_dirty = True  # 검사 카메라 바로 앞이다. 다음에 쓰기 전에 가리지 않았는지 본다
        try:
            self.place(arm, name, box_in_grip, spot.xy, spot.yaw, self.spot.floor, turns=(0.0,),
                       release_gap=width + RELEASE_MORE, zone="spot", clear_z=self.spot.over)
        except Unreachable as error:  # 놓기 전에 경로가 막히면 상자를 아직 들고 있다
            if not self.is_holding("arm2"):
                raise
            log("정상 자리", f"{name}을 놓으러 가는 경로가 풀리지 않음 ({error})", box=name)
            return False
        now = self.confirmed_pose(Ask.PLACED, name, arm=arm) or self.cell.box(name)
        off = float(np.linalg.norm(now.center[:2] - np.array(spot.xy)))
        if off > 20 or now.tilt > MAX_TILT:
            raise RuntimeError(f"정상 자리에 놓기: {name}이 목표에서 {off:.0f}mm, {math.degrees(now.tilt):.0f}도 기운 채 놓임")
        self._require_inspection_identity(name)
        self.spot_boxes[name] = now
        self.finished.add(name)
        self.stats["spot_placed"] += 1
        again = "다시 올린 뒤 " if self.reinducted.get(name) else ""
        self.outcome(name, "normal", f"{again}정상 자리에 놓음")
        log("정상 자리", f"Arm 2가 {name}을 정상 자리 ({spot.xy[0]:.0f}, {spot.xy[1]:.0f})에 놓음: 목표에서 {off:.1f}mm, "
                       f"계산한 가장 좁은 틈 {spot.gap:.1f}mm, 지금 {len(self.boxes_in_spot())}개",
            box=name, xy=list(spot.xy), yaw=math.degrees(spot.yaw), gap=spot.gap, off=off, count=len(self.boxes_in_spot()))
        return True

    def _finish_normal_on_belt(self, name: str) -> None:
        self._require_inspection_identity(name)
        if self.spot is not None:
            self.carry_to_spot(name)
            return
        ans = self.answer(name)
        self.discharge(name)
        self._require_inspection_identity(name)
        up = face_toward(self.cell.box(name), (0, 0, 1))
        again = " 다시 올린 뒤" if self.reinducted.get(name) else ""
        # 판정 순서는 유지하고, 실제 배출을 확인한 뒤에만 정상 완료로 바꾼다.
        self._pending_exits[name] = len(self.outcomes)
        bar = f", 바코드 면 {ans['barcode']}" if ans is not None and "barcode" in ans else ""
        self.outcome(name, "배출 대기", f"{again} 벨트 끝으로 내보냄 (위를 보는 면 {up}{bar})".strip())

    def _exit_spot_for_held(self, name: str, box_in_grip: np.ndarray, yaw0: float,
                            turns: tuple[float, ...]) -> tuple[float, float] | None:
        """들고 있는 정상 상자를 바로 내려놓을 벨트 하류 배출 자리. 닿지 않거나 막혀 있으면 None."""
        belt_end = self.cfg["belt"]["center_x"] + self.cfg["belt"]["length"] / 2
        b = self.cell.box(name)
        ex = exit_place_x(self.scan_xy[0], belt_end, EXIT_X, b.dims[0])
        if ex is None:
            return None
        ey = float(self.scan_xy[1])
        for o in self.belt_boxes():
            if o.id == name:
                continue
            if abs(o.center[0] - ex) < (b.dims[0] + o.dims[0]) / 2 + 10.0 and abs(o.center[1] - ey) < (b.dims[1] + o.dims[1]) / 2 + 10.0:
                return None
        arm = self.cell.arms["arm2"]
        tcp = self.tcp_of(name)
        axis = b.lying[0]
        held = math.atan2(box_in_grip[1, axis], box_in_grip[0, axis])
        goal = np.array([ex, ey, self.z0 + b.dims[2] / 2 + 1.0])
        for turn in turns:
            fy = math.remainder(yaw0 - held + turn, 2 * math.pi)
            point = goal - rot_z(fy) @ box_in_grip[:3, 3]
            if arm.kin.solve_down(point, fy, tcp) is not None and self.release_tcp(arm, point, fy, self.held_dims(name)[0]) is not None:
                return (ex, ey)
        return None

    def _place_held_to_exit(self, name: str, box_in_grip: np.ndarray, yaw0: float, turns: tuple[float, ...]) -> None:
        if self.spot is not None:
            if not self._place_held_to_spot(name, box_in_grip):
                self._place_held_at_scan(name, box_in_grip, yaw0, turns)
                self.carry_to_spot(name)
            return
        arm = self.cell.arms["arm2"]
        xy = self._exit_spot_for_held(name, box_in_grip, yaw0, turns)
        if xy is None:
            self._place_held_at_scan(name, box_in_grip, yaw0, turns)
            self._finish_normal_on_belt(name)
            return
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        if self.check_hold(arm, name, box_in_grip, "한 번 집기 하류 배출 이동 직전") > 40:
            self.dropped(name, "한 번 집기 하류 배출 이동")
            return
        try:
            self.place(arm, name, box_in_grip, xy, yaw0, self.z0, turns=turns)
        except Unreachable as error:  # 놓기 전에 경로가 막히면 상자를 아직 들고 있으므로 스캔 지점에 놓는다
            log("Stage 2", f"{name}: 하류 배출 자리로 가는 경로가 풀리지 않음 ({error}). 스캔 지점에 놓는다", box=name)
            self._place_held_at_scan(name, box_in_grip, yaw0, turns)
            self._finish_normal_on_belt(name)
            return
        now = self.confirmed_pose(Ask.PLACED, name, arm=arm)
        off = float(np.linalg.norm(now.center[:2] - np.array(xy))) if now is not None else 0.0
        if now is not None and (off > 20 or now.tilt > MAX_TILT):
            if now.tilt > MAX_TILT or off > 80:
                raise RuntimeError(f"한 번 집기 하류 배출 놓기: {name}이 목표에서 {off:.0f}mm, {math.degrees(now.tilt):.0f}도 기운 채 놓임")
            log("Stage 2", f"{name}: 하류 배출 자리에 어긋나게 놓임({off:.0f}mm). 스캔 지점에 다시 놓는다", box=name)
            self.stats["replaced"] += 1
            self.recenter(name, "한 번 집기 배출 후", yaw=yaw0, retry=False)
        else:
            self.stats["one_grip_to_exit"] += 1
            log("Stage 2", f"{name}: 한 번 집기로 하류 배출 자리 x {xy[0]:.0f}에 바로 놓음 (오차 {off:.1f}mm)", box=name, exit_xy=list(xy))
        self._finish_normal_on_belt(name)

    def _place_held_to_turntable(self, name: str, box_in_grip: np.ndarray, verdict: dict,
                                 feature: np.ndarray, seen_for_table: list) -> None:
        arm = self.cell.arms["arm2"]
        if not self.backgrounds:
            self.empty_turntable()
        with self.aside("arm1"):
            self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
            if self.check_hold(arm, name, box_in_grip, "한 번 집기 턴테이블 이동 직전") > 40:
                self.dropped(name, "한 번 집기 턴테이블 이동")
                return
            self.place(arm, name, box_in_grip, self.cfg["turntable"]["center_xy"], 0.0, self.table_z, zone="table")
        b = self.confirmed_pose(Ask.PLACED, name, arm=arm)
        off = float(np.linalg.norm(b.center[:2] - self.cfg["turntable"]["center_xy"])) if b is not None else 0.0
        if b is not None and (off > 20 or b.tilt > MAX_TILT):
            raise RuntimeError(f"{name}을 턴테이블에 놓지 못했다 (가운데에서 {off:.0f}mm, {math.degrees(b.tilt):.0f}도 기움)")
        self.stats["one_grip_to_table"] += 1
        log("Stage 3", f"Arm 2가 한 번 집기로 {name}을 턴테이블로 바로 옮김: 가운데에서 {off:.1f}mm", box=name)
        self.start_table_job(name, verdict, feature, seen_for_table)

    def _place_held_to_tray(self, name: str, box_in_grip: np.ndarray, kind: str, verdict: dict) -> None:
        tray = next(t for t in self.cfg["isolation"]["trays"] if t["name"] == flow.TRAYS[kind])
        if tray["name"] in self.tray_box and not getattr(self.cell, "observes_face_ids", True):
            # 상자를 쥔 팔이 작업 공간에 남아 있는 채로 사람을 부르면 안전하지 않고 집기 비교도 어긋난다.
            dims = self.cell.box(name).dims
            turns = tuple(k * math.pi / 2 for k in range(4)) if dims[0] - dims[1] < 1 else (0.0, math.pi)
            self._place_held_at_scan(name, box_in_grip, 0.0, turns, "트레이 비우기 전")
            self.cell.arms["arm2"].park()
            self.isolate(name, kind)
            self.outcome(name, verdict["result"], f"다시 올린 뒤에도 예외. {tray['name']} 트레이로 격리")
            return
        self._empty_tray(tray["name"])
        arm = self.cell.arms["arm2"]
        with self.aside("arm1"):
            self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
            if self.check_hold(arm, name, box_in_grip, "한 번 집기 격리 트레이 이동 직전") > 40:
                self.dropped(name, "한 번 집기 격리 트레이 이동")
                return
            self._inspect_dirty = True
            self.place(arm, name, box_in_grip, tray["xy"], 0.0, self.tray_z, zone="storage")
        self.confirmed_pose(Ask.PLACED, name, arm=arm)
        if name not in self.finished:  # 놓다가 떨어뜨린 박스는 이미 치워졌다
            self.finished.add(name)
            self.tray_box[tray["name"]] = name
        self.stats["one_grip_to_tray"] += 1
        log("격리", f"Arm 2가 한 번 집기로 {name}을 {tray['name']} 트레이로 바로 옮김", box=name, tray=tray["name"])
        self.outcome(name, verdict["result"], f"다시 올린 뒤에도 예외. {tray['name']} 트레이로 바로 격리")

    def judge_at_scan(self, name: str) -> None:
        self._clear_box_history()
        if not hasattr(self, "_active_inspections"):
            self._active_inspections = {}
        for attempt in range(2):
            self._active_inspections[name] = False
            try:
                self._judge_at_scan(name)
                return
            except InspectionInvalidated as error:
                self.cell.arms["arm2"].park()
                self.seen_flats = None
                self._inspect_attempted.clear()
                getattr(self, "_pose_seen_faces", set()).clear()
                log("판정 취소", str(error), box=name)
            finally:
                self._active_inspections.pop(name)
            # 스캔 지점에 남은 상자를 다시 줄 세우면 뒤의 더미를 불필요하게 움직인다.
            if attempt or not any(b.id == name and b.tilt <= MAX_TILT
                                  and np.linalg.norm(b.center[:2] - self.scan_xy) <= 20
                                  for b in self.belt_boxes()):
                return

    def _judge_at_scan(self, name: str) -> None:
        """스캔 지점의 박스: 바코드를 찾아 위로 맞추고, 결과가 바뀔 수 있는 경우만 검사 카메라에 못 본 면을 보인 뒤 판정한다."""
        self.stats["scanned"] += 1
        self._box_rolls = []
        self._box_top_feature = None
        self._stage2_dropped = False
        self._inspect_attempted = set()
        self._unusable_faces = (name, set())
        self._last_wrist_unusable = False
        self._inspect_capture_s = None
        size = self.cell.box(name).size
        handling_plan = None
        if self.handling_cards_enabled and self.top_guesser is not None:
            top_feat, _, _ = self._top_box_crop_feature(name)
            self._box_top_feature = top_feat
            top_mode = normalize_camera_mode(self.cfg["cameras"]["top"].get("color_mode", "color"))
            guess = self.top_guesser.guess(top_feat, size, camera="top", camera_mode=top_mode)
            # 정답 자세 사용: 상자의 현재 자세는 시뮬레이션 정답 회전 행렬로 계산한다.
            pose = BoxPose.from_rot(self.cell.box(name).rot)
            card = self.handling_cards.get(guess.product) if guess.accepted else None
            handling_plan = plan_handling(card, pose, appearance_accepted=guess.accepted)
            if handling_plan.use_hint:
                self.stats["handling_hints"] += 1
            log("취급 카드", f"{name}: top 짐작={guess.product or '없음'}({guess.reason or '채택'}), "
                            f"힌트={'사용 ' + str(handling_plan.target_face) if handling_plan.use_hint else '미사용(' + str(handling_plan.reason) + ')'} "
                            f"(정답 자세 사용)",
                box=name, guessed=guess.product, guess_reason=guess.reason,
                guess_score=guess.score, guess_threshold=guess.threshold, guess_nearest=guess.nearest,
                sim_s=round(self.cell.ticks / 60, 1), hint_face=handling_plan.target_face, use_hint=handling_plan.use_hint,
                pose_source="정답 자세 사용")
        with self.film(f"wrist_{name}", "wrist", 6, (480, 360)):
            code, feature, shown = self.find_barcode(name, handling_plan=handling_plan)
        if self._stage2_dropped:
            self.seen_flats = None
            return
        self._require_inspection_identity(name)
        if self.handling_cards_enabled and handling_plan is not None and handling_plan.use_hint:
            if barcode_read_face(shown, code) == handling_plan.target_face:
                self.stats["handling_hint_hits"] += 1
        appearance: tuple[int | None, float | None] = (
            self.gallery.nearest(feature, size) if feature is not None else (None, None)
        )  # 위 카메라로 잰 크기가 맞는 상품끼리. 흑백 손목이면 None(판정 불가)
        note = ""
        if code is None and name in self.tracked:
            code, note = self.tracked[name], f"바코드는 턴테이블 판정에서 확정한 {self.tracked[name]}"
        seen_now = list(self.seen_flats[1]) if self.seen_flats is not None and self.seen_flats[0] == name else []
        need_inspect = True
        if code is not None:
            if code not in self.db:
                need_inspect = self.wrist_color_mode == "mono" and "inspect" in self.cfg["cameras"]
            else:
                pid = self.db[code]
                _, _, _, pre_damaged = self.check_flats_damage(name, pid, seen_now, save_imgs=False)
                has_ins_refs = any(k[0] == pid and k[1] == "inspect" for k in self.ref_flats)
                has_ins_flat = any(v == "inspect" for _, v, _, _ in seen_now)
                if appearance[1] is None and self.wrist_color_mode == "mono":
                    # 흑백 손목으로 아직 컬러 외관이 없으면 파손이 확정되지 않은 한 검사 카메라 컬러 촬영을 시도한다.
                    # 끝면 힌트로 이미 검사 카메라 촬영을 마쳤고 검사 등록 사진도 없으면 다시 집지 않는다.
                    has_ins_refs = has_ins_refs or pid in self.registered_inspect
                    need_inspect = (not pre_damaged) and ("inspect" in self.cfg["cameras"]) and (has_ins_refs or not has_ins_flat)
                else:
                    pre_verdict = judge(code, self.db, appearance, MATCH_THRESHOLD, pre_damaged)
                    need_inspect = pre_verdict["result"] == "normal" and has_ins_refs
        if need_inspect and self.one_grip:
            b_pre = self.cell.box(name)
            gap = self.table_stand_gap(b_pre.dims[2])

            class _OneGripOps:
                def show_at_inspect(inner, n, **kw):
                    return self.show_at_inspect(n, **kw)

                def clear_seen_flats(inner):
                    self.seen_flats = None

                def record_inspect_barcode(inner, n, ic, iface):
                    return self._record_inspect_barcode(n, ic, iface)

                def check_held_dropped(inner, n, bg, phase):
                    return self.check_hold(self.cell.arms["arm2"], n, bg, phase) > 40

                def dropped(inner, n, phase):
                    self.dropped(n, phase)

                def evaluate_and_record(inner, n, c, app, sh, nt):
                    verdict, seen_for_table = self._evaluate_and_record(n, c, app, sh, nt)
                    return verdict, feature, seen_for_table

                def park_arm2(inner):
                    self.cell.arms["arm2"].park()

                def finish_unheld(inner, n, verdict, feat, flats):
                    if verdict["result"] == "normal":
                        self._finish_normal_on_belt(n)
                    else:
                        self.stage3(n, verdict, feat, flats)

                def is_table_busy(inner):
                    return self.table_job is not None

                def place_held_to_turntable(inner, n, bg, verdict, feat, flats):
                    self._place_held_to_turntable(n, bg, verdict, feat, flats)

                def place_held_to_tray(inner, n, bg, kind, verdict):
                    self._place_held_to_tray(n, bg, kind, verdict)

                def place_held_to_exit(inner, n, bg, y0, tr):
                    self._place_held_to_exit(n, bg, y0, tr)

                def place_held_to_scan(inner, n, bg, y0, tr):
                    self._place_held_at_scan(n, bg, y0, tr)

                def finish_normal_on_belt(inner, n):
                    self._finish_normal_on_belt(n)

                def stage3(inner, n, verdict, feat, flats):
                    self.stage3(n, verdict, feat, flats)

            run_one_grip_flow(
                _OneGripOps(),
                name,
                code=code,
                appearance=appearance,
                shown=shown,
                note=note,
                code_on_top=self.code_on_top,
                dims=b_pre.dims,
                turntable_gap=gap,
                reinducted=bool(self.reinducted.get(name)),
                can_place_exit_fn=lambda n, bg, y0, tr: self._exit_spot_for_held(n, bg, y0, tr) is not None,
                exit_to_spot=self.spot is not None,
            )
            return
        if need_inspect:
            ins_code, ins_face, ins_shown, dropped = self.show_at_inspect(name, known_code=code, appearance=appearance)
            if dropped:
                self.seen_flats = None
                return
            shown = shown + ins_shown
            if code is None and ins_code is not None:
                code = ins_code
                self._record_inspect_barcode(name, ins_code, ins_face)
        self.cell.arms["arm2"].park()
        self._require_inspection_identity(name)
        verdict, seen_for_table = self._evaluate_and_record(name, code, appearance, shown, note)
        if verdict["result"] == "normal":
            self._finish_normal_on_belt(name)
        else:
            self.stage3(name, verdict, feature, seen_for_table)

    def only(self, name: str) -> None:
        """--only: Stage 1 없이 그 박스를 스캔 지점에 놓고 Arm 2 동작만 본다. 다른 더미 박스는 치운다."""
        for b in self.cell.pile():
            self._remember_boxes([b])
            if b.id != name:
                self.finish(b.id)
        b = self.cell.box(name)
        up = face_toward(b, (0, 0, 1))
        self.cell.teleport(name, (*self.scan_xy, self.z0 + b.size[2] / 2 + 1), 0.0)
        self.cell.wait(0.5)
        log("시작", f"--only {name}: 스캔 지점에 놓음 (처음 위를 보던 면 {up}, 바코드 면 {self.cell.meta[name]['barcode']})", box=name)
        try:
            self.judge_at_scan(name)
        except (Unreachable, RuntimeError) as error:
            self.stats["failed"] += 1
            log("실패", f"{name} 처리 중 멈춤: {error}", box=name)

    # -- 기준선 (가): 개입 없음 --
    @staticmethod
    def _decode_all_barcodes(rgb: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """기존 디코딩 함수(flow.DETECTOR, scales 1/0.5/2, EAN-13 체크 숫자)로 화면의 모든 바코드와 픽셀 좌표를 읽는다."""
        found: list[tuple[str, np.ndarray]] = []
        for scale in (1, 0.5, 2):
            x = rgb if scale == 1 else cv2.resize(
                rgb, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
            )
            _, texts, kinds, pts = flow.DETECTOR.detectAndDecodeWithType(cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
            if not texts or pts is None:
                continue
            for idx, (text, kind) in enumerate(zip(texts, kinds or ())):
                if kind != "EAN_13" or not flow.valid_ean13(text):
                    continue
                quad = np.asarray(pts[idx], float) / scale
                center = quad.mean(axis=0)
                if any(t == text and np.linalg.norm(q.mean(axis=0) - center) < 30.0 for t, q in found):
                    continue
                found.append((text, quad))
        return found

    def _match_barcode_box(self, quad: np.ndarray, active: list[Box], cam: dict, seg) -> str | None:
        """화면 속 바코드 영역(quad, 픽셀 좌표)을 해당하는 벨트 위 박스 이름으로 짝짓는다 (같은 상품 박스가 여럿일 수 있음)."""
        h, w = seg[0].shape[:2]
        ids, labels = seg
        # 1) 인스턴스 분할 마스크에서 quad 안의 픽셀을 다수결로 짝짓는다 (2층 가림 포함 정확)
        x0 = max(0, int(math.floor(quad[:, 0].min())))
        x1 = min(w - 1, int(math.ceil(quad[:, 0].max())))
        y0 = max(0, int(math.floor(quad[:, 1].min())))
        y1 = min(h - 1, int(math.ceil(quad[:, 1].max())))
        counts: dict[str, int] = {}
        if x1 >= x0 and y1 >= y0:
            roi_mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
            poly = np.round(quad - np.array([x0, y0])).astype(np.int32)
            cv2.fillConvexPoly(roi_mask, poly, 1)
            sub = ids[y0: y1 + 1, x0: x1 + 1][roi_mask > 0]
            if sub.size:
                uniq, cnts = np.unique(sub, return_counts=True)
                for uid, cnt in zip(uniq, cnts):
                    label = str(labels.get(int(uid), ""))
                    parts = label.split("/")
                    if "Boxes" in parts and parts.index("Boxes") + 1 < len(parts):
                        name = parts[parts.index("Boxes") + 1]
                        if name.startswith("pile"):
                            counts[name] = counts.get(name, 0) + int(cnt)
        if counts:
            return max(counts.items(), key=lambda item: item[1])[0]
        # 2) 분할이 비었으면 3D 박스 꼭짓점을 화면에 투영해 포함·최근접 박스를 고른다
        center_uv = quad.mean(axis=0)
        inside_hits = []
        nearest = None
        for b in active:
            half = np.asarray(b.size, float) / 2
            c3 = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
            world = c3 @ b.rot.T + b.center
            px = project(cam["eye"], cam["look"], cam["up"], world, cam["hfov"], cam["res"])
            hull = cv2.convexHull(px.astype(np.float32))
            depth = float((b.center - cam["eye"]) @ cam["look"])
            if cv2.pointPolygonTest(hull, (float(center_uv[0]), float(center_uv[1])), False) >= 0:
                inside_hits.append((depth, b.id))
            dist = float(np.linalg.norm(px.mean(axis=0) - center_uv))
            if nearest is None or dist < nearest[0]:
                nearest = (dist, b.id)
        if inside_hits:
            return min(inside_hits, key=lambda x: x[0])[1]
        if nearest is not None and nearest[0] <= 80.0:
            return nearest[1]
        return None

    def run_baseline(self) -> None:
        """--baseline (조건 (가) 개입 없음): Arm 1은 쉬고, Arm 2 손목 카메라(불가 시 같은 사양 고정 카메라)를 스캔 지점 위에서
        아래를 보게 고정한 채 벨트를 계속 돌려 약 20mm 이동마다 촬영·디코딩한다."""
        init_boxes = self.belt_boxes()
        for b in init_boxes:
            if b.barcode == "none":
                angle_deg, up_30 = None, False
            else:
                n_bar = face_normal(b, b.barcode)
                angle_deg = round(math.degrees(math.acos(np.clip(float(n_bar[2]), -1.0, 1.0))), 1)
                up_30 = angle_deg <= 30.0
            is_cov = covered(b, init_boxes)
            self.baseline_details[b.id] = {
                "product": b.product,
                "barcode": b.barcode,
                "expected_code": ean13(b.product)[0],
                "barcode_angle_deg": angle_deg,
                "up_within_30": up_30,
                "covered": is_cov,
                "up_uncovered": bool(up_30 and not is_cov),
                "decoded": False,
                "decoded_frame": None,
                "decoded_code": None,
            }
        sx, sy = float(self.scan_xy[0]), float(self.scan_xy[1])
        half_w = float(self.cfg["belt"]["width"]) / 2
        max_top = max((b.top for b in init_boxes), default=self.z0 + 40.0)
        floor_z = max(self.z0 + 55.0, max_top + 12.0)  # 지나가는 더미(2층 포함)와 팔이 부딪히지 않게
        z_levels = [self.z0 + 25.0, self.z0 + 40.0] + ([max_top] if max_top > self.z0 + 45.0 else [])
        corners = np.array([[sx, y, z] for y in np.linspace(-half_w, half_w, 9) for z in z_levels])
        keep = self.wrist_keep_out()
        pose = view_pose(
            self.cell.arms["arm2"].kin, self.wrist, (sx, sy, self.z0 + 30.0), (0, 0, 1), corners,
            self.body, keep, floor_z, dists=(150.0, 170.0, 190.0, 210.0, 230.0, 250.0),
            max_angle=25.0, min_px=2.0, aims=VIEW_AIMS, hidden=self.hidden(), own=self.own, step=(5, 15),
        )
        if pose is not None:
            cam_name, cam_mode = "wrist", "arm2_wrist"
            arm2 = self.cell.arms["arm2"]
            arm2.gripper(CLOSED, 0.3)
            arm2.move(pose.q, 0.7)
            arm2.wait(0.4)
            cam_model = self.cell.camera_model("wrist")
            log("기준선", f"Arm 2가 손목 카메라를 스캔 지점 위 고정 자세로 이동: 카메라 위치 {np.round(cam_model['eye'], 1).tolist()} "
                         f"(벨트 위 {cam_model['eye'][2] - self.z0:.0f}mm, 수직에서 {pose.angle:.1f}도, 막대당 {pose.px_per_bar:.1f}px)",
                cam_mode=cam_mode, eye=cam_model["eye"], angle=round(pose.angle, 1), px_per_bar=round(pose.px_per_bar, 2))
        else:
            cam_name, cam_mode = "baseline_fixed", "fixed_fallback"
            eye = (sx, sy, self.z0 + 170.0)
            target = (sx, sy, self.z0)
            up = (1.0, 0.0, 0.0)  # 가로 화각 66도를 벨트 폭(y) 방향에 맞춰 150mm 전체가 들어오게 한다
            self.cell.add_fixed_camera("baseline_fixed", eye, target, self.wrist["hfov"], self.wrist["resolution"], up=up)
            cam_model = {"eye": np.array(eye, float), "look": np.array([0.0, 0.0, -1.0]), "up": np.array(up, float),
                         "hfov": self.wrist["hfov"], "res": self.wrist["resolution"]}
            log("기준선", f"Arm 2가 스캔 지점 위 170mm 자세에 닿지 않아 같은 사양(5MP, 화각 {self.wrist['hfov']}도)의 고정 카메라를 "
                         f"{np.round(eye, 1).tolist()}에 배치", cam_mode=cam_mode, eye=list(eye))

        speed = float(self.cfg["belt"]["speed"])
        step_ticks = max(1, round(20.0 / (speed / 60.0)))  # 약 20mm 이동마다 촬영
        belt_end = float(self.cfg["belt"]["center_x"]) + float(self.cfg["belt"]["length"]) / 2
        self.cell.belt_run(1)
        frame_i = 0
        for tick_i in range(1, round(15.0 * 60) + 1):
            self.cell.tick()
            for b in list(self.belt_boxes()):
                lo, _ = x_span(b)
                if lo > belt_end or b.center[0] > belt_end + 10.0 or (b.bottom < self.z0 - 10.0 and b.center[0] > EXIT_X):
                    self.finish(b.id)
            active = self.belt_boxes()
            if not active:
                break
            if tick_i % step_ticks != 0:
                continue
            if not any(x_span(b)[1] >= sx - 140.0 and x_span(b)[0] <= sx + 140.0 for b in active):
                continue
            shot, usable = self._shoot_usable(cam_name, segment=True, subframes=16)
            if not usable:
                frame_i += 1
                continue
            rgb = shot["rgb"]
            cam_now = cam_model if cam_mode == "fixed_fallback" else self.cell.camera_model("wrist")
            decoded = self._decode_all_barcodes(rgb)
            new_hits = []
            for code, quad in decoded:
                matched = self._match_barcode_box(quad, active, cam_now, shot["seg"])
                if matched and matched in self.baseline_details:
                    info = self.baseline_details[matched]
                    if code == info["expected_code"] and not info["decoded"]:
                        info["decoded"] = True
                        info["decoded_frame"] = frame_i
                        info["decoded_code"] = code
                        new_hits.append((matched, code, quad.mean(axis=0).round(0).tolist()))
                        log("기준선", f"프레임 {frame_i:02d}: {matched} 바코드 {code} 읽음 (화면 위치 {quad.mean(axis=0).round(0).tolist()})",
                            frame=frame_i, box=matched, code=code)
            if frame_i < 6 or new_hits:
                save(f"baseline/frame_{frame_i:02d}.jpg", cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
            frame_i += 1
        self.cell.belt_stop()
        self.cell.wait(0.3)

        n_read = sum(1 for d in self.baseline_details.values() if d["decoded"])
        n_up = sum(1 for d in self.baseline_details.values() if d["up_uncovered"])
        self.stats |= {
            "baseline_reads": n_read,
            "baseline_up_uncovered": n_up,
            "baseline_frames": frame_i,
            "baseline_camera_mode": cam_mode,
            "baseline_camera_eye": [round(float(v), 1) for v in cam_model["eye"]],
            "first_pass_reads": n_read,
        }
        for name in self.input_boxes:
            d = self.baseline_details.get(name, {})
            self.outcome(name, "decoded" if d.get("decoded") else "missed",
                         f"기준선({'읽음' if d.get('decoded') else '못 읽음'}, 위+비가림={d.get('up_uncovered')}, 각도={d.get('barcode_angle_deg')})")
        log("기준선", f"개입 없음 판독 끝: {n_read}/{len(self.input_boxes)}개 읽음 "
                     f"(위+비가림 {n_up}/{len(self.input_boxes)}개, 촬영 {frame_i}장, 카메라 {cam_mode})",
            reads=n_read, total=len(self.input_boxes), up_uncovered=n_up, frames=frame_i, cam_mode=cam_mode)

    def _handle_camera_down(self, error: CameraDown) -> None:
        """카메라가 연속 실패해 중단할 때 벨트를 멈추고 비어 있는 팔만 대기 자세로 돌린 뒤 결과를 남긴다."""
        self.cell.belt_stop()
        if hasattr(self.cell, "jobs"):
            self.cell.jobs.clear()
        if hasattr(self.cell, "movies"):
            self.cell.movies.clear()
        holding_arms: list[str] = []
        parked_arms: list[str] = []
        for arm_name, arm in self.cell.arms.items():
            if self.is_holding(arm_name):
                holding_arms.append(arm_name)
                continue
            try:
                arm.park()
                parked_arms.append(arm_name)
            except Exception as park_error:  # 한 팔이 실패해도 다른 팔을 비키고 결과를 남긴다
                log("중단", f"{arm_name}를 대기 자세로 보내지 못함: {park_error}", arm=arm_name, reason="camera_down")
        held_note = f" ({', '.join(holding_arms)}는 상자를 쥐고 있어 그대로 둠)" if holding_arms else ""
        log("중단", f"{error.camera} 카메라가 연속 {error.failures}번 빈 영상을 돌려주어 공정을 멈추고 사람을 부른다{held_note}",
            camera=error.camera, failures=error.failures, holding_arms=holding_arms, parked_arms=parked_arms, reason="camera_down")
        self.finish_run(stopped={
            "reason": "camera_down",
            "camera": error.camera,
            "failures": error.failures,
            "holding_arms": holding_arms,
            "message": str(error),
        })

    # -- 전체 --
    def run(self) -> None:
        try:
            self._run()
        except CameraDown as error:
            self._handle_camera_down(error)
            raise

    def _run(self) -> None:
        missing = [cam for cam in ("top", "wrist", "inspect", "table") if cam in self.cfg["cameras"] and not self.cell.has_camera(cam)]
        if missing:
            raise RuntimeError(f"판단에 쓰는 카메라가 없습니다: {', '.join(missing)}. 연결을 확인하고 다시 시작하세요")
        initial_pile = self.cell.pile()
        self._remember_boxes(initial_pile)
        if self.cfg["belt"].get("measure_drift"):
            # 초기 안정화 1초 뒤부터 측정한다. 벨트에서 벗어난 박스도 추적한다.
            names = list(self.input_boxes)
            initial = {name: self.cell.box(name).center.copy() for name in names}
            self.cell.wait(2.0)
            delta = {name: self.cell.box(name).center - initial[name] for name in names}
            log("정지 변위", "동작 전 벨트 정지", seconds=2.0,
                dx_mm={name: float(d[0]) for name, d in delta.items()},
                dz_mm={name: float(d[2]) for name, d in delta.items()},
                off_belt=sorted(set(names) - {b.id for b in self.cell.pile()}))
        log("시작", f"벨트 위 더미 {len(initial_pile)}개, 준비 밀기 탐색 {self.push_lookahead}수",
            push_lookahead=self.push_lookahead)
        if self.cfg.get("advance_for_room"):
            # 초기 안착이 끝난 물리 자세는 시험 확인용 기록으로만 남긴다.
            initial = {name: self.cell.box(name) for name in sorted(self.input_boxes)}
            log("초기 자세", "안착 후 물리 자세", boxes={
                name: dict(center=b.center.round(2).tolist(), bottom=round(float(b.bottom), 2),
                           tilt_deg=round(math.degrees(b.tilt), 2))
                for name, b in initial.items()})
        if self.cell.has_camera("belt_side"):
            log("경사", "벨트 기준 중력과 양 끝 높이 차", **self.cell.belt_slope())
            save("belt_side.png", self.cell.shoot("belt_side")["rgb"])
        shot, usable = self._shoot_usable("top")
        if usable:
            save("start_top.png", shot["rgb"])
        if self.cell.has_camera("pile_side"):
            save("start_pile_side.png", self.cell.shoot("pile_side")["rgb"])
        if self.cell.has_camera("overview"):
            save("start_overview.png", self.cell.shoot("overview")["rgb"])
        if self.cell.has_camera("assist"):
            save("start_assist.png", self.cell.shoot("assist")["rgb"])
        if not self.baseline and not self.stage1_only:
            self.setup_db()
            if not getattr(self, "basic", False) and "wrist" in self.cfg.get("cameras", {}):
                self.hidden()
            self.empty_turntable()
            if "inspect" in self.cfg["cameras"]:
                start = self.cell.ticks
                self._inspect_empty = self._shoot_empty_inspect()
                if is_unusable_image(self._inspect_empty):
                    # 나중 사진을 기준으로 삼으면 가려진 화면이 빈 화면으로 굳는다
                    raise RuntimeError("검사 카메라의 빈 화면 기준 사진을 찍지 못했다. 카메라를 확인하고 다시 시작한다")
                self.stats["inspect_check_s"] += (self.cell.ticks - start) / 60
                save("inspect_empty.png", self._inspect_empty)
        elif self.baseline and not getattr(self, "basic", False) and "wrist" in self.cfg.get("cameras", {}):
            self.hidden()
        with self.film("overview", "movie_wide", 45):
            if self.baseline:
                self.run_baseline()
            elif extra.only:
                self.only(extra.only)
            else:
                self.run_line()
        self.finish_run()

    def _record_gt_lined_up(self, gt_boxes: list[Box], box_ids: list[str] | None = None) -> None:
        """정답 자세 기준으로 줄에 바르게 선 입력 박스를 stage1_lined에 기록한다."""
        gt_state = self.lined_up(gt_boxes, use_gt=True)
        for b in gt_boxes:
            if box_ids is not None and b.id not in box_ids:
                continue
            if b.id in self.input_boxes and gt_state.get(b.id, False):
                self.stage1_lined.add(b.id)

    def run_line(self) -> None:
        judged, pushes_in_row, stage1_actions, set_asides, line_done, gave_up = 0, 0, 0, 0, False, False
        room_pushes, room_boxes = 0, None  # 놓을 자리를 내려고 민 횟수와 그때 벨트에 있던 상자
        line_movie = self.film("line_stage1", "movie_line", 20)
        line_movie.__enter__()
        if look_from_view := getattr(self.cell, "look_from_view", None):
            look_from_view()
        while judged < args.boxes:
            self.cell.look()
            self._clear_box_history()
            tried_exit = False  # 이번 차례에 벨트를 돌렸는데도 판정이 끝난 박스가 나가지 않았는가
            self.check_lost()
            if self.table_job is not None and self.table_job.done:
                self.finish_table_safely()
                continue
            if self.reinduct_buffered():
                continue
            gt_boxes = self.belt_boxes()
            gt_waiting = [b for b in gt_boxes if b.id not in self.done]
            if not gt_waiting and not self.sensor_plan:
                if self.table_job is not None:  # 벨트가 비었다: 턴테이블 촬영이 끝나 다시 올라올 박스가 있을 수 있다
                    self.table_job_wait_safely()
                    continue
                if self.buffered:  # 트레이에 둔 박스를 올릴 자리가 나도록 판정이 끝난 박스를 내보낸다
                    if self.done - self.finished:
                        self.run_belt(self.all_exited, "판정이 끝난 박스를 벨트 끝으로 내보냄", min(self.done - self.finished))
                        continue
                    name, _ = self.buffered.pop(0)
                    self.fail(name, RuntimeError("신상품 트레이에 둔 박스를 다시 올릴 자리가 없다"))
                    continue
                break
            if self.perception == "gt":
                boxes = gt_boxes
            else:
                boxes = self.perceive_belt()
                if self.sensor_plan and self.depth_decision:
                    log("관측 판단", "마스크 깊이 부족", frame=self._perc_step, tracks={}, decision=self.depth_decision)
                    if self.depth_decision["action"] == "recapture":
                        self.cell.wait(0.2)
                        continue
                    self.stats["stage1_stopped"] = True
                    log("인지", "재촬영 후에도 깊이 부족. 동작 중단 및 사람 호출")
                    break
            waiting = [b for b in boxes if b.id not in self.done]
            if not waiting:
                if self.sensor_plan:
                    log("관측 판단", "검출된 상자 없음", frame=self._perc_step, tracks=self.observations(boxes), decision={"action": "empty"})
                if not self.basic and self.clear_scan(gt_boxes):
                    gave_up = False
                    continue
                log("인지", f"벨트 위 미처리 박스 {[b.id for b in gt_waiting]} 중 인지된 박스가 없다. 사람 호출",
                    mode=self.perception, missed=[b.id for b in gt_waiting])
                break
            state = self.lined_up(boxes)
            todo = [b for b in waiting if not state[b.id]]
            ready = [b for b in waiting if state[b.id]]
            if self.sensor_plan and not todo:
                log("관측 판단", "관측된 상자 정렬 완료", frame=self._perc_step, tracks=self.observations(boxes), decision={"action": "aligned"})
            if todo and not gave_up:
                s1_t0 = getattr(self.cell, "ticks", 0)
                try:
                    result = self.stage1_step(boxes, todo)
                except Unconfirmed as error:
                    self.fail(error.name, error)
                    gave_up, pushes_in_row, stage1_actions, set_asides = False, 0, 0, 0
                    self._stage1_picks.clear()
                    continue
                self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                if result == "double_lift_stop":
                    lifted_ids = list(getattr(self, "_last_double_lift_others", ()))
                    lowered = getattr(self, "_lift_lowered", True)
                    self._lift_aborted = False
                    self._lift_lowered = True
                    self._last_double_lift_others = []
                    if not self.basic and not self.stage1_only and self.human_remove and lowered:
                        candidates = self._double_lift_remove_candidates(todo, lifted_ids)
                        if candidates:
                            s1_t0 = getattr(self.cell, "ticks", 0)
                            self.human_remove_one(candidates, "이중 들림")
                            self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                            gave_up, pushes_in_row, stage1_actions, set_asides = False, 0, 0, 0
                            continue
                    self.stats["stage1_stopped"] = True
                    self._record_gt_lined_up(self.belt_boxes())
                    break
                stage1_actions += 1
                pushes_in_row = pushes_in_row + 1 if result == "pushed" else 0
                if result != "no_room" or room_boxes != {b.id for b in waiting}:
                    room_pushes, room_boxes = 0, {b.id for b in waiting}
                if self.human_remove:
                    todo_ids_set = {b.id for b in todo}
                    gt_todo_now = [b for b in self.belt_boxes() if b.id not in self.done and b.id in todo_ids_set]
                    if any(self.box_pick_fails.get(b.id, 0) >= 2 for b in gt_todo_now):
                        s1_t0 = getattr(self.cell, "ticks", 0)
                        self.human_remove_one(gt_todo_now, "한 박스 집기 2회 실패")
                        self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                        gave_up, pushes_in_row, stage1_actions, set_asides = False, 0, 0, 0
                        continue
                if self.perception != "gt" and stage1_actions >= 20:
                    if self.human_remove:
                        todo_ids_set = {b.id for b in todo}
                        gt_todo_now = [b for b in self.belt_boxes() if b.id not in self.done and b.id in todo_ids_set]
                        if gt_todo_now:
                            s1_t0 = getattr(self.cell, "ticks", 0)
                            self.human_remove_one(gt_todo_now, f"Stage 1 동작 {stage1_actions}회 초과")
                            self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                            gave_up, pushes_in_row, stage1_actions, set_asides = False, 0, 0, 0
                            continue
                    gave_up = True
                    self.stats["stage1_stopped"] = True
                    log("Stage 1", f"인지 오차로 Stage 1 동작이 {stage1_actions}회 이어져 줄 세우기를 멈춘다", todo=[b.id for b in todo])
                elif result in ("picked", "advanced") or (result == "pushed" and pushes_in_row < 4):
                    continue
                elif result == "no_room" and not self.basic:
                    s1_t0 = getattr(self.cell, "ticks", 0)
                    try:
                        made_room = self.make_room(boxes, todo)
                    except Unconfirmed as error:
                        self.fail(error.name, error)
                        continue
                    self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                    if made_room:
                        room_pushes = 0
                        continue
                    # 벨트를 안전하게 움직일 수 없고 앞쪽에 보낼 줄 선 박스도 없으면, 밀기 대안을 시도한다 (--no-push면 건너뜀)
                    front_ok = bool(ready) and not (todo and max(b.center[0] for b in todo) > max(b.center[0] for b in ready))
                    if not self.no_push and not front_ok and room_pushes < ROOM_PUSH_LIMIT:
                        pushed_alt = False
                        s1_t0 = getattr(self.cell, "ticks", 0)
                        for p in self.push_options(boxes, todo, allow_hit_ready=False)[:4]:
                            try:
                                self._log_planned("밀기", p.box_id)
                                self.push(p)
                                pushes_in_row += 1
                                room_pushes += 1
                                if p.gain < 1:
                                    self._prep_pushes += 1
                                pushed_alt = True
                                break
                            except Unreachable as error:
                                log("Stage 1", f"{p.box_id} 밀기 자세가 닿지 않음 ({error}). 다음 후보", box=p.box_id)
                                self.cell.arms["arm1"].park()
                        self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                        if pushed_alt:
                            continue
                elif result != "no_room":
                    # 기본 구성(Arm 1만)은 줄 선 상자를 처리할 Arm 2가 없어 대상이 아니다
                    retry = not self.basic and self.cfg.get("stage1", {}).get("retry_after_ready", False)
                    live = self.belt_boxes() if retry and not self.stage1_only and not ready else []
                    done_boxes = [b for b in live if b.id in self.done]
                    action = stall_action(len(ready), self.human_remove, retry, done_left=bool(done_boxes))
                    if action == "exit_done":
                        s1_t0 = getattr(self.cell, "ticks", 0)
                        try:
                            exit_result = self.exit_done_after_stall([b for b in live if b.id not in self.done], done_boxes)
                        except Unconfirmed as error:
                            self.fail(error.name, error)
                            continue
                        self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                        if exit_result == "exited":
                            pushes_in_row, stage1_actions = 0, 0
                            continue
                        tried_exit = exit_result == "stayed"
                        action = stall_action(0, self.human_remove, False)
                    if action == "ready_first":
                        gave_up = True  # 앞 상자를 처리하면 아래에서 풀린다. 그 전에는 Stage 1을 되풀이하지 않는다
                        log("Stage 1", f"Arm 1이 막혔다 ({'밀기만 4번 이어짐' if result == 'pushed' else result}). "
                                       f"줄 선 박스 {[b.id for b in ready]}부터 처리하고 다시 시도한다", todo=[b.id for b in todo], ready=[b.id for b in ready])
                        continue  # 밀기로 장면이 바뀌었을 수 있어 다시 관측한 뒤 앞 상자를 고른다
                    if action == "human":
                        todo_ids_set = {b.id for b in todo}
                        gt_todo_now = [b for b in self.belt_boxes() if b.id not in self.done and b.id in todo_ids_set]
                        if gt_todo_now:
                            why = {"pushed": "밀기만 4번 이어짐", "plan_timeout": "Arm 1 계획 시간 초과"}.get(result, "Arm 1 stuck")
                            s1_t0 = getattr(self.cell, "ticks", 0)
                            self.human_remove_one(gt_todo_now, why)
                            self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                            gave_up, pushes_in_row, stage1_actions, set_asides = False, 0, 0, 0
                            continue
                    gave_up = True
                    log("Stage 1", f"Arm 1이 더 할 수 있는 일이 없다 ({'밀기만 4번 이어짐' if result == 'pushed' else result}). "
                                   f"줄 선 박스만 처리하고 사람을 부른다", todo=[b.id for b in todo])
                # 자리가 없으면 줄 선 맨 앞 박스를 먼저 처리해 벨트를 비운다
            if not todo and not line_done:
                line_done = True
                line_movie.__exit__(None, None, None)
                lined_top, lined_top_ok = self._shoot_usable("top")
                if lined_top_ok:
                    save("lined_up_top.png", lined_top["rgb"])
                if self.cell.has_camera("assist"):
                    save("lined_up_assist.png", self.cell.shoot("assist")["rgb"])
                log("Stage 1", f"한 줄로 늘어놓기 끝: {sorted((round(float(b.center[0])), b.id) for b in boxes)}")
                if self.stage1_only:
                    self._record_gt_lined_up(gt_boxes)
                    for b in gt_waiting:
                        if b.id in self.stage1_lined:
                            self.outcome(b.id, "lined_up", "로봇만으로 줄 세움")
                        else:
                            self.outcome(b.id, "미정렬", "Stage 1 종료 시 줄 정렬 기준 미충족")
                    break
            front = max(ready, key=lambda b: b.center[0]) if ready else None
            loose = front is None or (todo and max(b.center[0] for b in todo) > front.center[0])
            if self.stage1_only:
                if not self.basic and not loose and front is not None:
                    # 벨트 길이(450mm)에 5~7개가 다 들어가지 않아 자리가 없을 때: 줄에 선 앞 박스를 하류로 배출된 것으로 처리하고 Stage 1을 이어 간다
                    self.stats["assumed_exits"] += 1
                    self._record_gt_lined_up(gt_boxes, [front.id])
                    if front.id in self.stage1_lined:
                        self.outcome(front.id, "lined_up", "로봇만으로 줄 세움 (자리 확보 배출)")
                    else:
                        self.outcome(front.id, "미정렬", "자리 확보 배출 시 줄 정렬 기준 미충족")
                    log("Stage 1", f"{front.id}이 줄에 서서 하류로 배출된 것으로 처리 (--stage1-only, 자리 확보)", box=front.id)
                    self.finish(front.id)
                    gave_up, pushes_in_row, stage1_actions, set_asides = False, 0, 0, 0
                    continue
                if todo and not self.basic and set_asides < 2:
                    s1_t0 = getattr(self.cell, "ticks", 0)
                    try:
                        did_aside = self.set_aside(boxes, todo)
                    except Unconfirmed as error:
                        self.fail(error.name, error)
                        continue
                    self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                    if did_aside:
                        set_asides += 1
                        gave_up = False
                        continue
                if self.human_remove and todo:
                    todo_ids_set = {b.id for b in todo}
                    gt_todo_now = [b for b in self.belt_boxes() if b.id not in self.done and b.id in todo_ids_set]
                    if gt_todo_now:
                        s1_t0 = getattr(self.cell, "ticks", 0)
                        self.human_remove_one(gt_todo_now, "Stage 1 자리 없음(막힘)")
                        self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                        gave_up, pushes_in_row, stage1_actions, set_asides = False, 0, 0, 0
                        continue
                if todo:
                    self.stats["stage1_stopped"] = True
                    log("Stage 1", "Stage 1 종료: 놓을 자리도 더 진행할 동작도 없다", todo=[b.id for b in todo])
                self._record_gt_lined_up(gt_boxes)
                break
            if not loose and front is not None:
                self._record_gt_lined_up(gt_boxes, [front.id])
            if loose:  # 줄 선 박스가 없거나 줄 서지 않은 박스가 앞을 막았다
                front = self.loose_front(boxes)
                if front is None and not tried_exit and self.clear_scan(boxes):
                    gave_up = False
                    continue
                direct = front is None
                front = front or self.arm2_direct(boxes)
                if front is None and self.hand_off(boxes):
                    gave_up = False
                    continue
                if front is None and todo and set_asides < 2:
                    s1_t0 = getattr(self.cell, "ticks", 0)
                    try:
                        did_aside = self.set_aside(boxes, todo)
                    except Unconfirmed as error:
                        self.fail(error.name, error)
                        continue
                    self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                    if did_aside:
                        set_asides += 1
                        gave_up = False
                        continue
                if front is None:
                    if todo and self.human_remove:
                        todo_ids_set = {b.id for b in todo}
                        gt_todo_now = [b for b in self.belt_boxes() if b.id not in self.done and b.id in todo_ids_set]
                        if gt_todo_now:
                            s1_t0 = getattr(self.cell, "ticks", 0)
                            self.human_remove_one(gt_todo_now, "놓을 자리·보낼 박스 없음")
                            self._stage1_ticks += getattr(self.cell, "ticks", 0) - s1_t0
                            gave_up, pushes_in_row, stage1_actions, set_asides = False, 0, 0, 0
                            continue
                    if todo:
                        log("Stage 1", "놓을 자리도, 스캔 지점으로 보낼 박스도 없다. 사람 호출", todo=[b.id for b in todo])
                    break
                log("Stage 1", f"{front.id}은 Arm 1이 줄을 맞출 수 없다. " +
                    ("Arm 2가 더미에서 바로 집어 스캔 지점에 놓는다" if direct else "스캔 지점으로 보내 Arm 2가 바로 놓는다"), box=front.id)
            judged += 1
            try:
                if not (loose and direct):
                    self.to_scan_point(front.id)
                if loose:
                    self.stats["straightened"] += 1
                    self.recenter(front.id, "Arm 1이 맞추지 못해")
                self.judge_at_scan(front.id)
            except (Unreachable, RuntimeError) as error:
                self.fail(error.name if isinstance(error, Unconfirmed) else front.id, error)
            gave_up, pushes_in_row, stage1_actions, set_asides = False, 0, 0, 0  # 벨트가 움직이고 자리가 났으니 남은 더미를 다시 본다
            self._stage1_picks.clear()
        if not line_done:
            line_movie.__exit__(None, None, None)
        if self.table_job is not None:
            self.table_job_wait_safely()
        if self.done - self.finished:
            self.run_belt(self.all_exited, "판정이 끝난 박스를 벨트 끝으로 내보냄", min(self.done - self.finished))

    def finish_table_safely(self) -> None:
        name = self.table_job.name
        try:
            self.finish_table()
        except (Unreachable, RuntimeError) as error:
            self.fail(name, error)

    def table_job_wait_safely(self) -> None:
        name = self.table_job.name
        try:
            self.wait_table()
        except (Unreachable, RuntimeError) as error:
            self.fail(name, error)

    def fail(self, name: str, error) -> None:
        self.stats["failed"] += 1
        log("실패", f"{name} 처리 중 멈춤: {error}. 두 팔을 대기 자세로 돌리고 박스는 사람이 치운 것으로 처리", box=name)
        pending = self._pending_exits.pop(name, None)
        if pending is None:
            self.outcome(name, "실패", str(error))
        else:
            self.outcomes[pending].update(result="실패", note=str(error))
        why = person_why(error)
        taken = self.free_arms(why)
        self.release_attach(name)
        self.let_go(name)
        self.close_failed(name, taken, why, str(error))
        if isinstance(error, Unconfirmed) and error.ask is Ask.PLACED:
            self.recheck_neighbors(error.verdict)

    def recognize_hidden(self) -> None:
        """바코드를 가린 박스(신상품과 상품 0)를 스캔 지점에 놓고, 처음 DB와 흐름이 끝난 뒤의 DB로 외관만으로 알아보는지 본다."""
        if self.gallery_start is None or any(np.linalg.norm(b.center[:2] - self.scan_xy) < 80 for b in self.belt_boxes()):
            return
        sx, sy = self.scan_xy
        for name in self.cell.hidden_names:
            size = self.cell.box(name).size
            ans = self.answer(name)
            answer_id = self.registered.get(ans["product"], ans["product"]) if ans is not None and "product" in ans else None
            self.cell.teleport(name, (sx, sy, self.z0 + size[2] / 2 + 1), self.scan_yaw + 0.3)
            self.cell.wait(0.5)
            _, f = self.scan(name)
            if f is None:
                who = f"{name}(상품 {ans['product']})" if ans is not None and "product" in ans else name
                log("재인식", f"바코드를 가린 {who}: 손목 카메라가 흑백이라 외관 판정 불가",
                    box=name, answer=answer_id, appearance_unavailable=True)
            else:
                who = f"{name}(상품 {ans['product']}, DB 번호 {answer_id})" if ans is not None and "product" in ans else name
                for tag, gallery in (("처음 DB", self.gallery_start), ("끝난 뒤 DB", self.gallery)):
                    product, score = gallery.nearest(f, size)
                    found = product if score >= MATCH_THRESHOLD else None
                    log("재인식", f"바코드를 가린 {who}, {tag}: 가장 비슷한 상품 {product} "
                                 f"(유사도 {score:.3f}) → {'상품 ' + str(found) if found is not None else '모름'}",
                        box=name, stage=tag, nearest=product, score=score, answer=answer_id,
                        correct=(found == answer_id) if answer_id is not None else None)
            self.cell.teleport(name, self.cell.parking(self.cell.park_slot[name]), math.radians(self.cell.parking_yaw))
            self.cell.wait(0.3)
        self.cell.arms["arm2"].park()

    def finish_run(self, *, stopped: dict | None = None) -> None:
        self.stats["input_boxes"] = len(self.input_boxes)
        self.stats["sim_s"] = round(getattr(self.cell, "ticks", 0) / 60, 1)  # 셀이 일한 시간 (시뮬레이션 시계)
        self.stats["lined_up_boxes"] = len(self.stage1_lined)
        self.stats["stage1_sim_s"] = round(self._stage1_ticks / 60, 1)
        self.stats["stage1_sim_s_per_box"] = round(self.stats["stage1_sim_s"] / max(1, len(self.input_boxes)), 2)
        if not self.baseline:
            self.stats["first_pass_reads"] = sum(bool(self.first_pass_reads.get(n, False)) for n in self.input_boxes)
            self.stats["final_reads"] = sum(bool(self.final_barcode_reads.get(n, False)) for n in self.input_boxes)
        if stopped is None:
            if not self.baseline and not self.stage1_only:
                self.recognize_hidden()
            self.cell.wait(0.3)  # 치운 박스의 자리가 렌더에 반영되게
            if self.cell.has_camera("overview"):
                save("end_overview.png", self.cell.shoot("overview")["rgb"])
        left = [b.id for b in self.belt_boxes()]
        kpi_tail = (
            f", 기준선 읽힘 {self.stats.get('baseline_reads', 0)}/{self.stats['input_boxes']} "
            f"(위+비가림 {self.stats.get('baseline_up_uncovered', 0)}, 카메라 {self.stats.get('baseline_camera_mode', '-')})"
            if self.baseline else
            f", 줄 세움 {self.stats['lined_up_boxes']}/{self.stats['input_boxes']}, "
            f"들어 올림 성공 {self.stats['pick_successes']}/{self.stats['pick_attempts']} "
            f"(Stage 1 {self.stats['stage1_pick_successes']}/{self.stats['stage1_pick_attempts']}), "
            f"이중 처리 {self.stats['double_picks']}번, 사람 치움 {self.stats['human_removed']}개, "
            f"Stage 1 {self.stats['stage1_sim_s']:.1f}초"
        )
        log("끝", f"판정 {self.stats['scanned']}개, 집기 {self.stats['picks']}번 (Arm 1 줄 세우기 {self.stats['line_picks']}번, "
                 f"재시도 {self.stats['pick_retries']}번, 임시 고정 {self.stats['attached']}번), 밀기 {self.stats['pushes']}번, "
                 f"벨트 이동 {self.stats['belt_moves']}번, 굴리기 {self.stats['rolls']}번 (실패 {self.stats['roll_fails']}번), "
                 f"Arm 2가 줄 맞춤 {self.stats['straightened']}번, 잘못 놓음 {self.stats['misplaced']}번, 스캔 지점에 다시 놓음 {self.stats['replaced']}번, 벨트 끝으로 옮김 {self.stats['handed_off']}번, 떨어뜨림 {self.stats['dropped']}번, 처리 실패 {self.stats['failed']}번, 벨트에 남은 박스 {left}{kpi_tail}", **self.stats)
        import json

        summary = {
            "stats": self.stats,
            "outcomes": self.outcomes,
            "holds": self.holds,
            "lined_up_ids": sorted(self.stage1_lined),
            "first_pass_reads": self.first_pass_reads,
            "final_barcode_reads": self.final_barcode_reads,
        }
        if stopped is not None:
            summary["stopped"] = stopped
        if self.baseline:
            summary["baseline"] = self.baseline_details
        (flow.OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=flow._jsonable), encoding="utf-8")
        gifs = make_gifs()
        if gifs:
            log("영상", f"GIF {len(gifs)}개: {', '.join(gifs)}", gifs=gifs)


def main() -> None:
    LineFlow(load_config(args.config)).run()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        exit_code = 1
        raise
    finally:
        _CliCell.close(exit_code=exit_code)
