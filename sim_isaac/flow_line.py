"""일렬 배치(workcell_line.yaml)에서 Stage 1~3을 이어 보는 흐름 (창 없이 실행). flow.py의 부품을 그대로 쓰고 배치에 따라 바뀌는 동작만 다시 쓴다.

실행: python sim_isaac/flow_line.py              (영상을 찍으면 약 30분, --no-movie면 약 20분)
      python sim_isaac/flow_line.py --boxes 1    (스캔 지점에서 하나만 판정하고 끝내기)
      python sim_isaac/flow_line.py --only pile2 (Stage 1 없이 그 박스를 스캔 지점에 놓고 Arm 2 동작만 보기)
결과: sim_isaac/out/flow_line/ 에 사건 기록(log.jsonl), 카메라 영상, 자동 라벨, 학습 데이터(dataset/), 영상(gif/)

순서
  Stage 1  쌓인 더미가 벨트에 실려 와 멈춘 상태에서 시작한다. Arm 1이 밀고 집어 한 층, 한 줄로 늘어놓는다:
           길이 방향을 벨트 방향에 맞추고, 박스마다 벨트 방향 구간이 겹치지 않게 한다 (스캔 지점에 한 번에 하나만 오게).
           Arm 1이 닿는 구간에 자리가 모자라면 벨트를 조금 움직여 뒤쪽에 자리를 만든다
  Core     벨트가 줄의 맨 앞 박스를 스캔 지점까지 옮기고 멈춘다. Arm 2가 손목 카메라로 윗면 바코드와 외관을 본다
  Stage 2  윗면에서 못 읽으면 팔을 박스 너머로 뻗어 먼 쪽(Arm 2 반대쪽) 면을 뒤돌아본다. 바코드 면을 위로 맞춘다:
           Arm 2가 박스를 뒤집기 받침(벨트 앞쪽 가장자리의 고정 판)에 올려 쥐고 자기 쪽으로 굴리면, 먼 쪽 긴 옆면이 위로 온다.
           먼 쪽 면에서 못 읽었어도 굴리면 바닥면이 먼 쪽으로 오므로, 되풀이하면 세 번 안에 긴 면 넷을 다 본다.
           Arm 2 쪽 면은 카메라가 자기 어깨에 걸려 바로 볼 수 없고, 정면에서는 손목이 한 방향으로만 놓을 수 있어 180도 돌려 놓지도 못한다.
           속 물건이 쏠려 받침에서 기울일 수 있는 각(64도) 안에 넘어가지 않으면, 스캔 지점에서 90도씩 두 번 놓아 180도 돌린 뒤
           반대쪽 면부터 굴린다 (쏠린 쪽이 바뀌어 넘어가는 각이 작아진다).
           굴린 박스는 다시 집어 스캔 지점 가운데에 놓고 윗면을 읽는다. 끝면(박스의 짧은 두 면)은 굴려 올릴 수 없다
  판정     정상이면 다음 박스를 옮길 때 벨트 끝으로 나간다 (바코드 면이 위)
  Stage 3  예외면 Arm 2가 턴테이블로 옮겨 손목 카메라로 12방향을 찍고 자동 라벨을 만든다. 신상품은 등록한 뒤 Arm 1이 신상품 트레이로,
           나머지는 Arm 2가 유형별 트레이로 옮긴다. 턴테이블을 쓰는 동안 다른 팔은 어깨를 돌려 비켜 둔다

가정 (flow.py의 가정에 더해)
  - 두 팔은 차례로 움직인다. 실물에서는 Arm 2가 스캔 지점을 처리하는 동안 Arm 1이 다음 더미를 풀 수 있다
  - 손목 카메라 영상을 펼 때와 굴린 결과를 확인할 때 박스 자세는 정답값을 쓴다. 손목 카메라 초점은 10~20cm에 맞는다고 본다
  - 자동 라벨의 깊이는 시뮬레이터의 이상적인 깊이다 (손목 카메라는 RGB 카메라)
  - 벨트 끝으로 나간 박스는 다음 공정으로 넘어간 것으로 보고 책상 구석으로 옮긴다
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys

if "--config" not in sys.argv:  # flow를 불러오기 전에 정해야 결과 폴더가 out/flow_line이 된다
    sys.argv += ["--config", "workcell_line.yaml"]

import flow  # noqa: E402  (Isaac Sim을 띄운다)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from arms import PARK_DEG, Unreachable, pusher_tcp  # noqa: E402
from box_model import FACES  # noqa: E402
from cell_logic import MAX_TILT, Box, Tray, _blocked, covered, face_frame, grasps, judge, project, pushes, rect, view_pose  # noqa: E402
from config import load_config  # noqa: E402
from flow import CLEAR_ABOVE, CLOSED, FIXED_GAP, KNOWN, MATCH_THRESHOLD, OPEN_GAP, decode, flatten_face, log, save  # noqa: E402
from PIL import Image  # noqa: E402
from so101 import COLLISION_BOXES, GRIP_DEPTH, grip_offset, jaw_angle  # noqa: E402

_extra = argparse.ArgumentParser()
_extra.add_argument("--only", help="Stage 1 없이 이 박스를 스캔 지점에 놓고 Arm 2 동작만 본다 (예: pile2)")
_extra.add_argument("--no-movie", action="store_true", help="영상(GIF)을 찍지 않는다")
extra, _ = _extra.parse_known_args()
args = flow.args
LINE_GAP = 20.0  # 늘어놓을 때 앞뒤 박스 사이 (벨트 방향)
LINE_GAP_TIGHT = 10.0  # LINE_GAP으로 놓을 자리가 없을 때의 간격
LINE_GAP_OK = 8.0  # 이만큼 떨어져 있으면 줄 선 것으로 본다 (놓은 자리가 몇 mm 어긋나도 다시 옮기지 않게)
YAW_OK = math.radians(12)  # 길이 방향이 벨트 방향에서 이만큼 안이면 맞춘 것으로 본다
Y_OK = 35.0  # 벨트 가운데에서 이만큼 안
SLOT_MIN_X = -180.0  # Arm 1이 놓는 자리 중 가장 상류 (벨트 시작 -225에서 80mm 박스의 반 길이와 여유를 뺀 자리)
BELT_END_CLEAR = 5.0  # 놓은 박스의 끝과 벨트 시작 사이
BELT_CLEAR = 40.0  # 벨트 위 박스 위로 들고 지나갈 때의 여유. 15mm에서 턴테이블→스캔 지점 운반 중 벨트 위 박스를 건드리고 든 박스가 54도 돌았다
EXIT_X = 185.0  # 판정이 끝난 박스가 여기를 지나면 벨트 끝에서 다음 공정으로 넘어간 것으로 본다
ASIDE_PAN = {"arm1": 45.0, "arm2": -20.0}  # 턴테이블을 다른 팔이 쓸 때 비켜 두는 어깨 각. 옮기는 팔의 관절과 박스가 다른 팔의 링크 축
# (손가락 끝까지)에서 37mm → 83~85mm. 처음에 고른 Arm 1 -45는 손가락 끝을 경로 쪽으로 내밀어 10mm였고, 실제로 옮기던 박스를 떨어뜨렸다
PUSHER_FROM_FACE = (15.0, 31.0)  # Arm 1이 집으러 내려갈 때 푸셔 판이 박스 면에서 떨어진 범위 (arms.PUSHER_X, 판 두께 6, 내려갈 때 틈 6)
TRAY_ARM = {"new_product": "arm1", "item_damage": "arm2", "barcode_damage": "arm2"}
ROLL_DEPTH = 18.0  # 굴릴 때 잡는 깊이 (윗면에서 손끝까지). 얕을수록 손가락이 받침에 닿기 전까지 더 기울일 수 있다
ROLL_SPEED = 60.0  # 굴리는 각속도 (도/초)
ROLL_RETRACT = 25.0  # 놓은 뒤 그리퍼 축을 따라 뒤로 빼는 거리. 가까운 면에 붙은 고정 손가락이 면을 따라 빠져나온다
PLATE_GAP = 35.0  # 받침에 놓은 박스의 가까운 면과 벨트 가장자리 사이. 팔에서 멀수록 더 기울일 수 있지만(20이면 61도, 35면 64도),
# 더 멀면 선 50mm 박스를 놓을 때 위로 들 여유가 40mm 아래로 준다. 속 물건을 무작위로 3000번 뽑으면 바닥에 깔린 속 물건 때문에 첫 굴리기의
# 넘어가는 각은 중앙값 51도이고 1.6%가 64도를 넘는다. 그런 박스도 180도 돌려 반대로 굴리면 모두 64도 안에서 넘어간다 (turn_around)
VIEW_CLEAR = 8.0  # 손목 카메라로 볼 때 그리퍼와 카메라가 박스에서 떨어져 있어야 하는 거리
VIEW_DISTS = (140.0, 160.0, 180.0, 200.0, 220.0)  # 손목 카메라와 보는 면 사이 거리 후보
VIEW_AIMS = ((0.5, 0.5), (0.5, 0.62), (0.5, 0.72), (0.5, 0.8), (0.35, 0.7), (0.65, 0.7))  # 보는 점을 둘 화면 자리 (손가락이 위쪽에 있어 아래로)
LONG_FACES = ("top", "bottom", "side", "side2")  # 굴려서 위로 올릴 수 있는 면 (끝면 front, back은 안 된다)
FACE_KO = {"top": "윗면", "bottom": "바닥면", "front": "끝면", "back": "끝면", "side": "긴 옆면", "side2": "긴 옆면"}
GIF_STYLE = {  # 이름 앞부분 -> (가로 픽셀, 한 장 시간 ms, 최대 장 수, 장을 건너뛰면 그만큼 길게 보여 실제 속도를 지킬지)
    "overview": (480, 80, 160, False), "line": (480, 100, 120, False), "flip": (480, 66, 80, True), "wrist": (400, 100, 80, True),
}
flow.TRAYS = {"new_product": "new_product", "barcode_damage": "barcode_damage", "item_damage": "item_damage", "hold": "barcode_damage"}
NO_WALLS = Tray(1e4, -1e4, -1e4)


def face_toward(b: Box, direction) -> str:
    """작업 셀의 direction을 가장 똑바로 보는 면 이름."""
    d = np.asarray(direction, float)
    return max(FACES, key=lambda f: float((b.rot @ np.cross(*FACES[f])) @ d))


def face_normal(b: Box, face: str) -> np.ndarray:
    return b.rot @ np.cross(*(np.asarray(a, float) for a in FACES[face]))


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


def x_span(b: Box) -> tuple[float, float]:
    fp = b.footprint()
    return float(fp[:, 0].min()), float(fp[:, 0].max())


class LineCell(flow.Cell):
    parking_yaw = 90.0  # 긴 박스(150mm)도 70mm 간격에 들어가게 폭 방향으로 늘어놓는다

    def tick(self) -> None:
        super().tick()
        for movie in list(getattr(self, "movies", ())):
            movie.on_tick()

    def put_away(self, name: str) -> None:
        self.teleport(name, (300 + 70 * self.done_count, 330, self.size[2] / 2 + 1), math.pi / 2)
        self.done_count += 1

    def pile(self) -> list[Box]:
        """벨트 위의 박스 (더미에서 온 것만)."""
        belt = self.cfg["belt"]
        out = []
        for name in self.meta:
            if not name.startswith("pile"):
                continue
            b = self.box(name)
            if abs(b.center[0] - belt["center_x"]) < belt["length"] / 2 + 10 and abs(b.center[1]) < belt["width"] / 2 + 10 \
                    and b.center[2] < self.z0 + 200:
                out.append(b)
        return out

    def camera_model(self, cam: str) -> dict:
        """eye와 target을 적은 카메라 (높이는 벨트 윗면 기준). workcell_scene.line_cameras와 같은 식.
        팔에 단 카메라는 지금 관절값으로 gripper_link 자세를 계산해 옮긴다."""
        c = self.cfg["cameras"][cam]
        if "mount" in c:
            arm = self.arms[c["mount"]]
            g = arm.kin.links(arm.joints()[:5])["gripper_link"]
            eye_l, target_l = np.array(c["eye"], float), np.array(c["target"], float)
            look = g[:3, :3] @ ((target_l - eye_l) / np.linalg.norm(target_l - eye_l))
            return {"eye": g[:3, :3] @ eye_l + g[:3, 3], "look": look, "up": g[:3, :3] @ np.array(c["up"], float),
                    "hfov": c["hfov"], "res": c["resolution"]}
        eye = np.array(c["eye"], float) + [0, 0, self.z0]
        target = np.array(c["target"], float) + [0, 0, self.z0]
        look = (target - eye) / np.linalg.norm(target - eye)
        return {"eye": eye, "look": look, "up": np.asarray(c.get("up", (0, 0, 1)), float), "hfov": c["hfov"], "res": c["resolution"]}


class LineFlow(flow.Flow):
    cell_class = LineCell

    def __init__(self, cfg: dict) -> None:
        super().__init__(cfg)
        self.tray = Tray(1e4, self.z0, self.z0)  # 벽이 없는 벨트. 밀어도 되는 범위는 push_options에서 따로 정한다
        self.scan_yaw = 0.0  # 스캔 지점에서는 길이 방향이 벨트 방향 (막대가 검사 카메라 쪽으로 뻗는다)
        self.slot_name = "스캔 지점"
        self.scan_xy = np.array(cfg["scan_slot_xy"], float)
        self.show_hub = tuple(self.scan_xy)
        ax, ay = cfg["arm2"]["axis_xy"]
        self.show_grid = (np.arange(ax - 100, ax + 101, 15.0), np.arange(ay - 210, ay - 9, 20.0), np.arange(self.z0 + 50, self.z0 + 270, 15.0))
        self.done: set[str] = set()  # 판정이 끝나 벨트 끝으로 나갈 박스
        self.finished: set[str] = set()  # 벨트를 떠났거나 격리된 박스
        self.pick_fails: dict[str, tuple[int, np.ndarray]] = {}  # 박스 -> (이 자리에서 집기 실패한 횟수, 그때 위치)
        self.step = 0
        self.stats |= {"line_picks": 0, "belt_moves": 0, "scanned": 0, "rolls": 0, "roll_fails": 0, "wrist_shots": 0, "misplaced": 0, "straightened": 0}
        self.belt_start = cfg["belt"]["center_x"] - cfg["belt"]["length"] / 2
        self.slot_xs = self.slot_band()
        self.table_cam = "wrist"
        self.wrist = cfg["cameras"]["wrist"]
        self.body, self.own, self.riser = self.arm2_body()
        self.views: dict = {}
        self.backgrounds_by_size: dict = {}
        self._hidden = None
        self.plate_y = -cfg["belt"]["width"] / 2 - PLATE_GAP - 20.0  # 받침 위 박스 가운데 (박스 폭 40)
        self.roll_limits: dict = {}
        self.roll_limit(40.0)
        self.cell.movies = []
        self.clips = 0

    # -- 영상 --
    @contextlib.contextmanager
    def film(self, name: str, cam: str, every: int, res=(640, 360)):
        """이 구간을 영상으로 찍는다 (--no-movie면 찍지 않는다)."""
        if extra.no_movie:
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
    def arm2_body(self) -> tuple[dict, dict, tuple]:
        """손목 카메라 자세를 찾을 때 닿으면 안 되는 것들: (손과 카메라의 점들, 같은 팔의 몸통 상자들, 베이스 받침). 손가락은 닫은 상태로 본다."""
        def points(center, size, n=4):
            g = np.linspace(-0.5, 0.5, n)
            return np.array([[x, y, z] for x in g for y in g for z in g]) * np.asarray(size, float) + np.asarray(center, float)

        hand = [points(c, sz) for _, c, sz, _ in COLLISION_BOXES["gripper_link"]]
        hand += [points((0, 0, -82), (20, 18, 46)), points(self.wrist["eye"], (34, 34, 34)), points((2.5, 55, -7), (36, 67, 44))]  # 닫은 턱, 카메라, 받침
        body = {"gripper_link": np.vstack(hand), "wrist_link": np.vstack([points(c, sz) for _, c, sz, _ in COLLISION_BOXES["wrist_link"]]),
                "lower_arm_link": np.vstack([points(c, sz, 6) for _, c, sz, _ in COLLISION_BOXES["lower_arm_link"]])}
        own = {n: [(np.array(c, float), np.array(sz, float) / 2 + 4) for _, c, sz, _ in COLLISION_BOXES[n]]
               for n in ("base_link", "shoulder_link", "upper_arm_link")}
        base = self.cell.arms["arm2"].kin.base
        x, y = (base[:3, :3] @ np.array([21.0, 0, 0]) + base[:3, 3])[:2]  # workcell_scene의 받침과 같은 자리
        top = self.z0 + self.cfg["arm_riser"]
        return body, own, (np.array([x, y, top / 2]), np.eye(3), np.array([60.0, 49.0, top / 2 + 4]))

    def arm1_boxes(self, pan: float) -> list:
        """어깨를 pan도로 돌리고 접은 Arm 1의 링크 상자들 (가운데, 회전, 10mm 넓힌 반쪽 크기). Arm 2 카메라 자세가 피해야 한다.
        넣지 않았을 때 턴테이블 촬영 자세의 카메라가 Arm 1 아래팔 속에 들어가 화면이 모두 검었다."""
        kin = self.cell.arms["arm1"].kin
        links = {"base_link": kin.base, **kin.links(np.radians([pan, *PARK_DEG[1:]]))}
        return [(links[n][:3, :3] @ np.array(c, float) + links[n][:3, 3], links[n][:3, :3], np.array(sz, float) / 2 + 10)
                for n, parts in COLLISION_BOXES.items() if n in links for _, c, sz, _ in parts]

    def hidden(self) -> np.ndarray:
        """손목 카메라 화면에서 손가락(닫은 상태)이 늘 가리는 자리. 한 번 찍어 분할로 구한다.
        실물에서는 빈 배경 앞에서 한 번 찍어 손으로 표시해 두면 된다 (카메라가 손에 붙어 있어 바뀌지 않는다)."""
        if self._hidden is None:
            self.cell.arms["arm2"].gripper(CLOSED, 0.4)
            self.cell.arms["arm2"].wait(0.3)
            ids, labels = self.cell.shoot("wrist", segment=True, res=(648, 486))["seg"]
            mask = np.isin(ids, [k for k, v in labels.items() if "/arm2/" in v and ("gripper_link" in v or "moving_jaw" in v)])
            if not 0.02 < mask.mean() < 0.5:
                raise RuntimeError(f"손목 카메라에서 손가락 자리를 찾지 못했다 (화면의 {mask.mean():.0%})")
            self._hidden = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            save("wrist/hidden.png", mask.astype(np.uint8) * 255)
            log("손목 카메라", f"손가락이 가리는 자리: 화면의 {mask.mean():.0%}, 위에서 {np.nonzero(mask)[0].max() / mask.shape[0]:.0%}까지. "
                            f"볼 자세를 찾을 때 피한다", hidden=float(mask.mean()))
        return self._hidden

    def wrist_look(self, b: Box, which: str):
        """손목 카메라로 박스의 면 하나를 볼 자세. which: up(윗면) 또는 far(Arm 2 반대쪽 옆면). 반환: (면 이름, ViewPose 또는 None)"""
        face = face_toward(b, (0, 0, 1) if which == "up" else (0, -1, 0))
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
            keep += [self.riser, *self.arm1_boxes(self.cfg["arm1"]["park_pan"])]
            self.views[key] = view_pose(self.cell.arms["arm2"].kin, self.wrist, center, normal, corners, self.body, keep, self.z0 + 5,
                                        dists=VIEW_DISTS, max_angle=35 if which == "up" else 60, bars_across_tilt=which == "far",
                                        aims=VIEW_AIMS, hidden=self.hidden(), own=self.own)
        return face, self.views[key]

    def wrist_read(self, name: str, which: str) -> tuple[str | None, np.ndarray | None, str]:
        """손목 카메라로 면 하나를 찍어 알고 있는 박스 자세로 펴고 바코드를 읽는다. 반환: (바코드, 편 영상, 면 이름)"""
        arm = self.cell.arms["arm2"]
        b = self.cell.box(name)
        face, pose = self.wrist_look(b, which)
        if pose is None:
            log("손목 카메라", f"{name} {FACE_KO[face]}({face})을 볼 자세가 없다", box=name, face=face)
            return None, None, face
        arm.gripper(CLOSED, 0.3)  # 손가락을 오므려 화면을 덜 가린다
        arm.move(pose.q, 0.7)
        arm.wait(0.4)
        rgb = self.cell.shoot("wrist", subframes=24)["rgb"]
        cam = self.cell.camera_model("wrist")
        b = self.cell.box(name)
        c, n, u, size_uv = face_frame(face, b.size)
        flat = flatten_face(rgb, cam, b.rot @ c + b.center, b.rot @ u, b.rot @ np.cross(n, u), size_uv)
        code = decode([flat])
        self.stats["wrist_shots"] += 1
        k = self.stats["wrist_shots"]
        save(f"wrist/{k:02d}_{name}_{which}_{face}.jpg", cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        save(f"wrist/{k:02d}_{name}_{which}_{face}_flat.png", flat)
        log("손목 카메라", f"{name} {FACE_KO[face]}({face})을 {pose.angle:.0f}도 비스듬히 {pose.dist:.0f}mm에서 봄 "
                        f"(막대당 {pose.px_per_bar:.1f}px): {'읽음 ' + code if code else '못 읽음'}", box=name, face=face, code=code)
        return code, flat, face

    # -- 바코드 면 위로: 뒤집기 받침에서 굴리기 --
    def roll_path(self, kin, grip_point: np.ndarray, pivot: np.ndarray, spin: float, tcp, upto: float) -> list | None:
        """잡는 점을 가까운 아래 모서리(pivot, x축과 나란)를 축으로 1도씩 upto도까지 돌리는 관절값 목록. 닿지 않으면 None."""
        rel = grip_point - pivot
        path = []
        for deg in np.arange(1.0, upto + 0.01, 1.0):
            a = math.radians(deg)
            point = pivot + [rel[0], rel[1] * math.cos(a) + rel[2] * math.sin(a), -rel[1] * math.sin(a) + rel[2] * math.cos(a)]
            q = kin.solve(point, math.pi / 2 - a, spin, tcp)
            if q is None:
                return None
            path.append(q)
        return path

    def roll_limit(self, height: float) -> float:
        """받침에 놓은 폭 40mm, 이 높이의 박스를 굴릴 때 팔이 닿는 가장 큰 각 (놓은 뒤 뒤로 뺄 거리까지 남는 각)."""
        if height in self.roll_limits:
            return self.roll_limits[height]
        kin = self.cell.arms["arm2"].kin
        tcp = grip_offset(40.0)
        x = self.scan_xy[0]
        grip = np.array([x, self.plate_y, self.z0 + height - ROLL_DEPTH + GRIP_DEPTH])
        pivot = np.array([x, self.plate_y + 20, self.z0])
        best = 0.0
        for deg in range(30, 80):
            path = self.roll_path(kin, grip, pivot, 0.0, tcp, deg)
            if path is None:
                break
            a = math.radians(deg)
            end = kin.grip(path[-1], tcp)[:3, 3] + np.array([0, math.sin(a), math.cos(a)]) * ROLL_RETRACT
            if kin.solve(end, math.pi / 2 - a, 0.0, tcp) is None:
                break
            best = float(deg)
        log("뒤집기", f"높이 {height:.0f}mm 박스: 뒤집기 받침(박스 가운데 y {self.plate_y:.0f}, Arm 2 어깨에서 {150 - self.plate_y:.0f}mm)에서 "
                    f"{best:.0f}도까지 굴리고 {ROLL_RETRACT:.0f}mm 뒤로 뺄 수 있다. 무게중심이 가운데면 {math.degrees(math.atan2(40, height)):.0f}도에서 넘어간다",
            roll_deg=best, height=height)
        self.roll_limits[height] = best
        return best

    def roll_up(self, name: str, target: str) -> bool:
        """target 면(긴 옆면이나 바닥면을 지금 먼 쪽에 둔 면)이 위로 오게 한 번 굴리고, 스캔 지점 가운데로 돌려놓는다. 성공하면 True."""
        arm = self.cell.arms["arm2"]
        b = self.cell.box(name)
        w = face_normal(b, target)
        if abs(w[2]) > 0.5:
            raise RuntimeError(f"{name}의 {target}면이 위나 아래를 보고 있어 한 번에 굴려 올릴 수 없다")
        yaw = b.yaw + math.atan2(-1.0, 0.0) - math.atan2(w[1], w[0])  # target이 먼 쪽(-y)을 보게 돌린 길이 방향
        # 받침에서는 손가락 방향이 -90도 근처여야 놓고 손을 뺄 수 있다. 끝면으로 선 박스는 어느 두 면으로도 집을 수 있어,
        # 다른 두 면을 집으면 받침에서 손가락이 0도나 180도가 된다. 0도는 쥔 채로는 닿지만 손을 벌려 빼는 자세와 그 위 운반 높이에
        # 닿지 않아 놓지 못했다 (pile4, 받침 y -130). 놓고 손을 빼는 데까지 풀리는 집기만 쓴다
        tcp = grip_offset(b.dims[1])
        point = np.array([self.scan_xy[0], self.plate_y, self.z0 + b.dims[2] + 1 - self.depth + GRIP_DEPTH])
        options = []
        for g in self.reachable("arm2", b, self.cell.pile()):
            fy = g.finger_yaw + yaw - b.yaw
            if all(arm.kin.solve_down(point + [0, 0, up], fy, tcp) is not None for up in (0, 40)) and self.release_tcp(arm, point, fy) is not None:
                options.append(g)
        box_in_grip = self.grasp_box(arm, name, options, record=False)
        if box_in_grip is None:
            raise RuntimeError(f"Arm 2가 {name}을 받침에 놓을 수 있게 집지 못했다 (뒤집기 받침으로 옮기기)")
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        self.place(arm, name, box_in_grip, (self.scan_xy[0], self.plate_y), yaw, self.z0, turns=(0.0,))
        b = self.cell.box(name)
        if face_toward(b, (0, -1, 0)) != target or b.tilt > MAX_TILT:
            raise RuntimeError(f"{name}을 뒤집기 받침에 {target}면이 먼 쪽을 보게 놓지 못했다")
        self.stats["rolls"] += 1
        limit = self.roll_limit(round(b.dims[2]))
        with self.film(f"flip_{self.stats['rolls']:02d}_{name}", "movie_flip", 4):
            self.roll(name, limit)
        b = self.cell.box(name)
        ok = face_toward(b, (0, 0, 1)) == target and b.tilt < MAX_TILT
        if not ok:
            self.stats["roll_fails"] += 1
        log("뒤집기", f"{name}을 받침에서 {limit:.0f}도까지 굴리고 놓음: 위를 보는 면 {face_toward(b, (0, 0, 1))}"
                    f"{'' if ok else ' (목표 ' + target + ', 실패)'}, 기운 각 {math.degrees(b.tilt):.0f}도, 놓인 자리 y {b.center[1]:.0f}",
            box=name, target=target, ok=ok, center=b.center)
        self.recenter(name)
        return ok

    def roll(self, name: str, limit: float) -> None:
        """받침 위 박스의 긴 옆면 두 개를 쥐고(고정 손가락이 가까운 면) 가까운 아래 모서리를 축으로 Arm 2 쪽으로 기울인다.
        끝까지 쥐고 있다가 무게중심이 모서리를 넘은 뒤 열고, 그리퍼 축을 따라 뒤로 빼서 가까운 면에 붙은 손가락이 빠져나오게 한다.
        마지막 4도 동안 미리 열었을 때는 58도에서 넘어가는 박스(pile2)가 제자리로 돌아온 적이 있다."""
        arm = self.cell.arms["arm2"]
        kin = arm.kin
        b = self.cell.box(name)
        width = 40.0  # 세 크기 모두 단면이 40x40이라 몇 번 굴려도 두 손가락 사이는 이 폭이다
        tcp_open, tcp_hold = grip_offset(width + 2 * FIXED_GAP), grip_offset(width)
        fy = -math.pi / 2  # 고정 손가락 -> 움직이는 손가락이 -y: 고정 손가락이 가까운 면(+y)
        f = np.array([0.0, -1.0, 0.0])
        at = np.array([b.center[0], b.center[1], b.top - ROLL_DEPTH + GRIP_DEPTH])
        # 손끝이 윗면보다 7mm 넘게 위에 있으면 된다. 끝면으로 선 50mm 박스에서는 60mm 위가 닿지 않는다
        above = next((at + [0, 0, up] for up in range(60, 24, -5) if kin.solve_down(at + [0, 0, up], fy, tcp_open) is not None), None)
        if above is None:
            raise Unreachable(f"Arm 2가 받침 위 {name}의 위쪽에 닿지 않는다")
        arm.gripper(jaw_angle(OPEN_GAP), 0.4)
        arm.move(kin.solve_down(above, fy, tcp_open))
        arm.line(lambda p: kin.solve_down(p, fy, tcp_open), above, at, 60)
        arm.line(lambda p: kin.solve_down(p, fy, tcp_hold), at - f * FIXED_GAP, at, 20)
        arm.gripper(CLOSED, 0.6)
        arm.wait(0.3)
        b = self.cell.box(name)
        pivot = np.array([b.center[0], b.footprint()[:, 1].max(), b.bottom])  # 가까운 아래 모서리 (x축과 나란)
        q0 = arm.joints()[:5]
        spin = float(q0[4]) - kin.roll0
        path = self.roll_path(kin, kin.grip(q0, tcp_hold)[:3, 3], pivot, spin, tcp_hold, limit)
        if path is None:
            raise Unreachable(f"Arm 2가 {name}을 {limit:.0f}도까지 굴릴 자세가 없다")
        per_deg = 60.0 / ROLL_SPEED
        qs = [q0, *path]
        steps = round((len(qs) - 1) * per_deg)
        for i in range(1, steps + 1):
            u = (len(qs) - 1) * i / steps  # 각도 (1도 간격 목록의 위치)
            k = min(int(u), len(qs) - 2)
            arm.hold(qs[k] + (qs[k + 1] - qs[k]) * (u - k))
        arm.gripper(jaw_angle(OPEN_GAP), 0.15)
        a = math.radians(limit)
        start = kin.grip(qs[-1], tcp_hold)[:3, 3]
        back = np.array([0.0, math.sin(a), math.cos(a)])
        retract = []
        for d in np.arange(2.5, ROLL_RETRACT + 0.01, 2.5):
            q = kin.solve(start + back * d, math.pi / 2 - a, spin, tcp_hold)
            if q is None:
                break
            retract.append(q)
        arm.follow(retract, 120.0, ROLL_RETRACT)
        arm.wait(1.0)
        arm.park()

    def turn_around(self, name: str) -> None:
        """스캔 지점의 박스를 제자리에서 180도 돌린다. 스캔 지점에서는 손가락 방향이 Arm 2 쪽(75~105도)인 자세에 닿지 않아,
        벨트를 따라 누운 박스(손가락 -90도로 집음)를 한 번에 180도 돌리지 못한다. 90도씩 두 번 놓는다."""
        arm = self.cell.arms["arm2"]
        yaw0 = self.cell.box(name).yaw
        for sign in (1, -1):
            try:
                for step in (1, 2):
                    self.recenter(name, "180도 돌려", yaw=yaw0 + sign * step * math.pi / 2)
                break
            except (Unreachable, RuntimeError) as error:
                if sign == -1 or abs(math.remainder(self.cell.box(name).yaw - yaw0, math.pi)) > 0.3:
                    raise  # 반대 방향은 아직 박스를 움직이지 않았을 때만 시도한다
                log("경로", f"{name}을 +90도로 돌리지 못함 ({error}). 반대 방향으로", box=name)
                arm.park()
        b = self.cell.box(name)
        log("Stage 2", f"{name}을 제자리에서 돌림: 길이 방향 {math.degrees(math.remainder(b.yaw - yaw0, 2 * math.pi)):.0f}도", box=name)

    def recenter(self, name: str, phase: str = "굴린 뒤", yaw: float | None = None) -> None:
        """박스를 다시 집어 스캔 지점 가운데에 놓는다. yaw가 없으면 길이 방향을 벨트에 맞추고, 있으면 그 방향으로 놓는다.
        놓을 자세까지 풀리는 집기만 쓴다."""
        arm = self.cell.arms["arm2"]
        b = self.cell.box(name)
        if yaw is None:
            yaw = self.scan_yaw
            turns = [k * math.pi / 2 for k in range(4)] if b.dims[0] - b.dims[1] < 1 else [0.0, math.pi]
        else:
            turns = [0.0]
        tcp = grip_offset(b.dims[1])
        options = [g for g in self.reachable("arm2", b, self.cell.pile())
                   if any(arm.kin.solve_down([*self.scan_xy, self.z0 + self.grip_h + 1], g.finger_yaw + yaw - b.yaw + t, tcp) is not None
                          for t in turns)]
        box_in_grip = self.grasp_box(arm, name, options, record=False)
        if box_in_grip is None:
            raise RuntimeError(f"Arm 2가 {name}을 스캔 지점에 맞춰 놓으려고 집지 못했다 ({phase})")
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        self.place(arm, name, box_in_grip, tuple(self.scan_xy), yaw, self.z0, turns=tuple(turns))
        self.check_placed(name, f"{phase} 스캔 지점에 놓기")

    # -- 배치에 따라 바뀌는 것 --
    def carry_height(self, keep_above: float, exclude: str = "") -> float:
        """들고 지나갈 잡는 점의 높이: 든 박스 아랫면이 벨트 위 박스보다 BELT_CLEAR, 놓을 면보다 CLEAR_ABOVE 위. 격리 트레이는 벽이 없는 받침이다."""
        tops = [b.top + BELT_CLEAR - CLEAR_ABOVE for b in self.cell.pile() if b.id != exclude]
        return max([keep_above, self.z0, *tops]) + CLEAR_ABOVE + self.grip_h

    def show_keep_out(self, name: str) -> list:
        """턴테이블과, 스캔 지점 앞쪽에 줄 선 박스들 (벨트 가운데를 따라 늘어선 원기둥). 줄은 늘 스캔 지점보다 95mm 이상 뒤에 있다."""
        tt = np.array(self.cfg["turntable"]["center_xy"], float)
        line = [(np.array([x, 0.0]), 60.0, self.z0 + 50) for x in np.arange(SLOT_MIN_X, self.scan_xy[0] - 60, 40.0)]
        return [(tt, self.cfg["turntable"]["diameter"] / 2 + 10, self.z0 + 10), *line]

    def scan(self, name: str) -> tuple[str | None, np.ndarray]:
        """Arm 2 손목 카메라로 스캔 지점 박스의 윗면을 찍어, 알고 있는 박스 자세로 펴서 바코드를 읽고 외관 특징을 낸다."""
        code, flat, _ = self.wrist_read(name, "up")
        if flat is None:
            raise RuntimeError(f"손목 카메라로 {name} 윗면을 볼 자세가 없다")
        return code, self.features(flat, np.ones(flat.shape[:2], bool))

    def setup_db(self) -> None:
        """DB 상품의 정상 사진을 스캔 지점에서 한 장씩 찍어 외관 목록에 넣는다."""
        sx, sy = self.scan_xy
        for p in KNOWN:
            name = f"ref{p}"
            self.cell.teleport(name, (sx, sy, self.z0 + self.size[2] / 2 + 1), self.scan_yaw)
            self.cell.wait(0.4)
            _, feature = self.scan(name)
            self.gallery.add(feature, p)
            self.cell.teleport(name, self.cell.parking(self.cell.park_slot[name]), math.radians(self.cell.parking_yaw))
        self.cell.arms["arm2"].park()
        self.cell.wait(0.3)
        log("DB", f"정상 사진 등록: 상품 {list(KNOWN)} (스캔 지점, 손목 카메라 윗면)", products=list(KNOWN))

    @contextlib.contextmanager
    def aside(self, name: str):
        """다른 팔이 턴테이블을 쓰는 동안 이 팔의 어깨를 돌려 팔꿈치를 턴테이블 위에서 뺀다."""
        arm = self.cell.arms[name]
        arm.move(np.radians([ASIDE_PAN[name], *PARK_DEG[1:]]), 0.6)
        try:
            yield
        finally:
            arm.park()

    def finish(self, name: str) -> None:
        self.cell.put_away(name)
        self.finished.add(name)

    def discharge(self, name: str) -> None:
        self.done.add(name)
        log("벨트", f"{name}은 다음 박스를 옮길 때 벨트 끝으로 나간다", box=name)

    def dropped(self, name: str, phase: str) -> None:
        self.stats["dropped"] += 1
        self.release_attach(name)
        for arm in self.cell.arms.values():
            arm.gripper(jaw_angle(OPEN_GAP), 0.3)
            arm.park()
        self.cell.wait(1.0)
        log("떨어뜨림", f"{name}을 {phase}에 놓침. 사람이 치운 것으로 처리", box=name, at=self.cell.box(name).center)
        self.outcome(name, "떨어뜨림", phase)
        self.finish(name)

    # -- Stage 3: 턴테이블은 Arm 2가 쓰고, 신상품 트레이만 Arm 1 쪽이다 --
    def to_turntable(self, name: str) -> None:
        arm = self.cell.arms["arm2"]
        with self.aside("arm1"):
            b = self.cell.box(name)
            box_in_grip = self.grasp_box(arm, name, grasps(b, self.cell.pile(), self.tray, self.depth, self.grip_h), record=False)
            if box_in_grip is None:
                raise RuntimeError(f"Arm 2가 스캔 지점의 {name}을 집지 못했다")
            self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
            self.place(arm, name, box_in_grip, self.cfg["turntable"]["center_xy"], 0.0, self.z0)
        b = self.cell.box(name)
        off = float(np.linalg.norm(b.center[:2] - self.cfg["turntable"]["center_xy"]))
        if off > 20 or b.tilt > MAX_TILT:
            raise RuntimeError(f"{name}을 턴테이블에 놓지 못했다 (가운데에서 {off:.0f}mm, {math.degrees(b.tilt):.0f}도 기움)")
        log("Stage 3", f"Arm 2가 {name}을 턴테이블로 옮김: 가운데에서 {off:.1f}mm", box=name)

    @contextlib.contextmanager
    def at_table_view(self):
        """Arm 1을 비켜 두고 Arm 2 손목 카메라를 턴테이블을 내려다보는 자세에 둔다."""
        arm = self.cell.arms["arm2"]
        pose = self.table_view()
        with self.aside("arm1"):
            arm.gripper(CLOSED, 0.3)
            arm.move(pose.q, 0.6)
            arm.wait(0.5)
            try:
                yield pose
            finally:
                arm.park()

    def table_view(self):
        """턴테이블 위 박스가 한 바퀴 도는 동안 화면에 다 들어오고 손가락에 가리지 않는 자세. 위에서 35도 기운 각에 가깝게 고른다."""
        length, width, height = self.table_dims
        key = ("table", self.table_dims)
        if key not in self.views:
            tt = np.array([*self.cfg["turntable"]["center_xy"], self.z0 + height / 2])
            radius = math.hypot(length, width) / 2 + 3
            keep = [(tt + [0, 0, 5], np.eye(3), np.array([radius + 5, radius + 5, height / 2 + 10])), self.riser, *self.arm1_boxes(ASIDE_PAN["arm1"])]
            ring = np.array([[tt[0] + radius * k * math.cos(a), tt[1] + radius * k * math.sin(a), self.z0 + h] for k in (0.5, 1.0)
                             for a in np.linspace(0, 2 * math.pi, 16, endpoint=False) for h in (0.0, height)])
            pose = view_pose(self.cell.arms["arm2"].kin, self.wrist, tt, (0, 0, 1.0), ring, self.body, keep, self.z0 + 5,
                             dists=(180.0, 200.0, 230.0, 260.0, 300.0), max_angle=45, min_px=1.0, aims=VIEW_AIMS,
                             hidden=self.hidden(), prefer=35.0, own=self.own)
            if pose is None:
                raise RuntimeError(f"손목 카메라로 턴테이블 위 {length:.0f}mm 박스를 볼 자세가 없다")
            log("Stage 3", f"턴테이블 촬영 자세({length:.0f}mm 박스): 수직에서 {pose.angle:.0f}도 기울어 {pose.dist:.0f}mm에서 봄", angle=pose.angle, dist=pose.dist)
            self.views[key] = pose
        return self.views[key]

    def stage3(self, name: str, verdict: dict, slot_feature: np.ndarray) -> None:
        # 촬영 자세가 박스 크기마다 달라 빈 턴테이블 사진도 크기별로 둔다
        self.table_dims = self.cell.box(name).dims
        radius = math.hypot(*self.table_dims[:2]) / 2
        gap = abs(self.cfg["turntable"]["center_xy"][0] - self.riser[0][0]) - 56  # 턴테이블 가운데에서 베이스 받침 옆면까지
        if radius > gap - 5:
            # 긴 박스(150mm)는 두 팔의 받침 사이(138mm)에서 돌지 못하고, 옮기다 받침에 부딪혀 떨어졌다
            log("Stage 3", f"{name}은 돌 때 반지름이 {radius:.0f}mm라 턴테이블에서 돌릴 수 없다 (받침까지 {gap:.0f}mm). 사람 호출", box=name, verdict=verdict)
            self.outcome(name, "사람 호출", f"{verdict['result']} 판정, 턴테이블에 들어가지 않는 크기")
            self.finish(name)
            return
        self.backgrounds = self.backgrounds_by_size.setdefault(self.table_dims, [])
        super().stage3(name, verdict, slot_feature)

    def empty_turntable(self) -> None:
        if self.backgrounds:
            return
        with self.at_table_view():
            super().empty_turntable()

    def capture_views(self, name: str) -> list[dict]:
        with self.at_table_view(), self.film(f"wrist_table_{name}", "wrist", 5, (480, 360)):
            return super().capture_views(name)

    def to_slot_from_table(self, name: str) -> None:
        with self.aside("arm1"):
            super().to_slot_from_table(name)
        self.check_placed(name, "턴테이블에서 스캔 지점으로 돌려놓기")

    def to_slot(self, arm, name: str, box_in_grip: np.ndarray) -> bool:
        if not super().to_slot(arm, name, box_in_grip):
            return False
        b = self.cell.box(name)
        if b.tilt > MAX_TILT:
            self.dropped(name, f"스캔 지점에 놓을 때 ({math.degrees(b.tilt):.0f}도 기울어짐)")
            return False
        return True

    def check_placed(self, name: str, phase: str) -> None:
        """스캔 지점에 제대로 누웠는가. 아니면 사람을 부른다 (흐름에서는 실패로 남기고 치운다)."""
        b = self.cell.box(name)
        off = float(np.linalg.norm(b.center[:2] - self.scan_xy))
        if off > 20 or b.tilt > MAX_TILT:
            raise RuntimeError(f"{phase}: {name}이 스캔 지점에서 {off:.0f}mm, {math.degrees(b.tilt):.0f}도 기운 채 놓임")

    def color_roi(self, cam: dict, shape) -> np.ndarray:
        """턴테이블 위 공간(지름+30mm, 높이 150mm)이 화면에 차지하는 사각형. 일렬 배치에서는 배경을 찍은 뒤 벨트 위 박스가 바뀌어
        화면 전체에서 색 차이를 찾으면 그쪽을 물건으로 잡는다 (IoU 0.000)."""
        from cell_logic import project

        tx, ty = self.cfg["turntable"]["center_xy"]
        r = self.cfg["turntable"]["diameter"] / 2 + 15
        ring = [(tx + r * math.cos(a), ty + r * math.sin(a), self.z0 + h) for a in np.linspace(0, 2 * math.pi, 24) for h in (0, 150)]
        px = project(cam["eye"], cam["look"], cam["up"], np.array(ring), cam["hfov"], cam["res"])
        x0, y0 = np.clip(px.min(axis=0), 0, None).astype(int)
        x1, y1 = px.max(axis=0).astype(int)
        roi = np.zeros(shape[:2], bool)
        roi[y0:y1 + 1, x0:x1 + 1] = True
        return roi

    def isolate(self, name: str, kind: str) -> None:
        tray = next(t for t in self.cfg["isolation"]["trays"] if t["name"] == flow.TRAYS[kind])
        arm_name = TRAY_ARM[tray["name"]]
        arm = self.cell.arms[arm_name]
        with self.aside("arm2" if arm_name == "arm1" else "arm1"):
            b = self.cell.box(name)
            box_in_grip = self.grasp_box(arm, name, grasps(b, [b], NO_WALLS, self.depth, self.grip_h), record=False)
            if box_in_grip is None:
                raise RuntimeError(f"{arm_name}가 턴테이블의 {name}을 집지 못했다")
            self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
            self.place(arm, name, box_in_grip, tray["xy"], 0.0, self.z0)
        self.finished.add(name)
        log("격리", f"{'Arm 1' if arm_name == 'arm1' else 'Arm 2'}가 {name}을 {tray['name']} 트레이로 옮김", box=name, tray=tray["name"])

    # -- 벨트 --
    def run_belt(self, stop, reason: str, ref: str | None = None, limit_s: float = 10.0) -> float:
        """벨트를 stop()이 참이 될 때까지 돌린다. 판정이 끝난 박스가 EXIT_X를 지나면 벨트 끝으로 나간 것으로 처리한다."""
        x0 = self.cell.box(ref).center[0] if ref else 0.0
        self.cell.belt.GetSurfaceVelocityEnabledAttr().Set(True)
        ticks = 0
        for _ in range(round(limit_s * 60)):
            self.cell.tick()
            ticks += 1
            for o in sorted(self.done - self.finished):
                if self.cell.box(o).center[0] > EXIT_X:
                    self.finish(o)
                    log("벨트", f"{o}이 벨트 끝으로 나감 (다음 공정으로 넘어간 것으로 처리)", box=o)
            if stop():
                break
        self.cell.belt.GetSurfaceVelocityEnabledAttr().Set(False)
        self.cell.wait(0.4)
        # 기준 박스가 벨트 끝으로 나가 치워졌으면 벨트가 움직인 시간으로 잰다
        moved = self.cell.box(ref).center[0] - x0 if ref and ref not in self.finished else ticks * self.cfg["belt"]["speed"] / 60
        self.stats["belt_moves"] += 1
        log("벨트", f"{reason}: {moved:.0f}mm 이동", moved=moved)
        return moved

    def belt_boxes(self) -> list[Box]:
        return [b for b in self.cell.pile() if b.id not in self.finished]

    # -- Stage 1: Arm 1이 한 줄로 늘어놓기 --
    def lined_up(self, boxes: list[Box]) -> dict[str, bool]:
        """한 층이고, 길이 방향이 벨트 방향이고, 벨트 가운데 근처이고, 벨트 방향 구간이 다른 박스와 겹치지 않는가."""
        spans = {b.id: x_span(b) for b in boxes}
        ok = {}
        for b in boxes:
            lo, hi = spans[b.id]
            flat = b.tilt < MAX_TILT and b.bottom < self.z0 + 5 and not covered(b, boxes)
            square = b.dims[0] - b.dims[1] < 1  # 끝면으로 선 작은 박스는 위에서 보면 정사각형이라 90도 돌아도 같다
            aligned = abs(math.remainder(b.yaw, math.pi / 2 if square else math.pi)) < YAW_OK
            alone = all(o == b.id or h + LINE_GAP_OK <= lo or hi + LINE_GAP_OK <= l for o, (l, h) in spans.items())
            ok[b.id] = flat and aligned and abs(b.center[1]) <= Y_OK and alone
        return ok

    def loose_front(self, boxes: list[Box]) -> Box | None:
        """Arm 1이 더 손댈 수 없지만, 벨트 방향으로 맨 앞에 혼자 있어 스캔 지점으로 보내면 Arm 2가 바로 놓을 수 있는 박스."""
        waiting = [b for b in boxes if b.id not in self.done]
        if not waiting:
            return None
        front = max(waiting, key=lambda b: b.center[0])
        lo = x_span(front)[0]
        if front.tilt > MAX_TILT or front.bottom > self.z0 + 5 or covered(front, boxes) or front.center[0] > self.scan_xy[0]:
            return None
        return front if all(x_span(b)[1] <= lo for b in waiting if b.id != front.id) else None

    def arm2_direct(self, boxes: list[Box]) -> Box | None:
        """스캔 지점이 비어 있을 때 Arm 2가 더미에서 바로 집어 올 수 있는 박스 (하류 쪽부터)."""
        for b in sorted(boxes, key=lambda b: -b.center[0]):
            free = self.scan_xy[0] - b.dims[0] / 2 - LINE_GAP_OK
            if b.id not in self.done and all(x_span(o)[1] <= free for o in boxes if o.id != b.id) and self.reachable("arm2", b, boxes):
                return b
        return None

    def clear_scan(self, boxes: list[Box]) -> bool:
        """판정이 끝나 스캔 지점에 남은 박스를 벨트 끝으로 내보낸다. 줄 서지 않은 박스가 스캔 지점까지 밀려오지 않을 때만."""
        done = [b for b in boxes if b.id in self.done]
        if not done:
            return False
        need = EXIT_X - min(b.center[0] for b in done) + 1
        if any(x_span(b)[1] + need > self.scan_xy[0] for b in boxes if b.id not in self.done):
            return False
        self.run_belt(lambda: not (self.done - self.finished), "판정이 끝난 박스를 먼저 벨트 끝으로 내보냄")
        return True

    def slot_band(self) -> list[float]:
        """Arm 1이 박스를 벨트 가운데에 길이 방향으로 놓을 수 있는 x (손가락이 벨트 폭 방향)."""
        arm, tcp = self.cell.arms["arm1"].kin, grip_offset(self.size[1])
        xs = []
        for x in np.arange(SLOT_MIN_X, self.scan_xy[0], 5.0):
            for fy in (math.pi / 2, -math.pi / 2):
                if all(arm.solve_down([x, 0, z], fy, tcp) is not None for z in (self.z0 + self.grip_h + 1, self.z0 + self.grip_h + 70)):
                    xs.append(float(x))
                    break
        log("Stage 1", f"Arm 1이 벨트 가운데에 놓을 수 있는 박스 가운데 x: {min(xs):.0f}~{max(xs):.0f}mm", band=[min(xs), max(xs)])
        return xs

    def slot_min(self, half: float) -> float:
        """반 길이가 half인 박스를 놓을 수 있는 가장 상류 자리. 긴 박스는 벨트 시작 밖으로 나가지 않게 더 하류에 놓는다."""
        return max(SLOT_MIN_X, self.belt_start + half + BELT_END_CLEAR)

    def free_slot(self, boxes: list[Box], moving: str) -> float | None:
        """moving을 놓을 빈자리. 다른 박스와 벨트 방향 구간이 LINE_GAP 이상 떨어진 곳 중 가장 하류. 없으면 간격을 좁혀 다시 찾는다."""
        spans = [x_span(o) for o in boxes if o.id != moving]
        half = self.cell.box(moving).dims[0] / 2
        for gap in (LINE_GAP, LINE_GAP_TIGHT):
            for x in sorted(self.slot_xs, reverse=True):
                if x >= self.slot_min(half) and all(h + gap <= x - half or x + half + gap <= l for l, h in spans):
                    return x
        return None

    def reachable(self, arm: str, b: Box, boxes: list[Box]) -> list:
        """이 팔이 닿는 집기만. 닿지 않는 후보를 남겨 두면 집기에 실패한 박스로 잘못 세어 포기한다."""
        kin, width = self.cell.arms[arm].kin, b.dims[1]
        tcp_open, tcp_hold = grip_offset(width + 2 * FIXED_GAP), grip_offset(width)
        return [g for g in grasps(b, boxes, self.tray, self.depth, self.grip_h)
                if all(kin.solve_down(g.point + [0, 0, up], g.finger_yaw, tcp) is not None for up, tcp in ((60, tcp_open), (0, tcp_open), (30, tcp_hold)))]

    def arm1_grasps(self, b: Box, boxes: list[Box]) -> list:
        """Arm 1은 고정 손가락 바깥에 푸셔 판(폭 60mm, 손가락 끝 높이까지 내려옴)이 있어 그 자리도 비어 있어야 한다."""
        out = []
        for g in self.reachable("arm1", b, boxes):
            f = np.array([math.cos(g.finger_yaw), math.sin(g.finger_yaw)])  # 고정 손가락 → 움직이는 손가락
            face = g.point[:2] - f * self.size[1] / 2
            mid = face - f * sum(PUSHER_FROM_FACE) / 2
            plate = rect(mid, np.array([-f[1], f[0]]), f, self.blade[0] / 2, (PUSHER_FROM_FACE[1] - PUSHER_FROM_FACE[0]) / 2)
            if not _blocked(plate, b.top - self.depth, boxes, b.id, self.tray):
                out.append(g)
        return out

    def push_options(self, boxes: list[Box], todo: list[Box]) -> list:
        """밀기 후보 (줄 서지 않은 박스만). 민 뒤에도 벨트 폭 안(트레이 벽처럼 가장자리에서 3mm), Arm 1이 놓을 수 있는 구간 안에 있어야 한다."""
        half_w = self.cfg["belt"]["width"] / 2 - 3
        bounds = (self.belt_start + 3, max(self.slot_xs) + 40, -half_w, half_w)
        out = pushes(boxes, self.tray, self.depth, self.grip_h, self.blade[:2], self.z0 + 10, bounds)
        ids = {b.id for b in todo}
        arm, tcp = self.cell.arms["arm1"].kin, pusher_tcp(self.blade)
        ok = []
        for p in out:
            yaw = math.atan2(-p.direction[1], -p.direction[0])
            if p.box_id in ids and all(arm.solve_down([*q, self.z0 + 10 + dz], yaw, tcp) is not None
                                       for q in (p.start, p.end) for dz in (0, 70)):
                ok.append(p)
        return ok

    def fails(self, b: Box) -> int:
        """지금 자리에서 집기에 실패한 횟수. 박스가 5mm 넘게 움직였으면 다시 센다."""
        count, at = self.pick_fails.get(b.id, (0, b.center))
        return count if np.linalg.norm(b.center - at) < 5 else 0

    def check_lost(self) -> None:
        """벨트 밖으로 떨어진 박스를 찾아 떨어뜨림으로 남긴다."""
        half_l, half_w = self.cfg["belt"]["length"] / 2, self.cfg["belt"]["width"] / 2
        for b in self.belt_boxes():
            off = abs(b.center[0] - self.cfg["belt"]["center_x"]) > half_l or abs(b.center[1]) > half_w
            if off or b.bottom < self.z0 - 5:
                self.dropped(b.id, f"벨트 밖 ({b.center[0]:.0f}, {b.center[1]:.0f})")

    def stage1_step(self, boxes: list[Box], todo: list[Box]) -> str:
        """Arm 1의 동작 하나. 반환: picked, pushed, no_room(놓을 자리가 없음), stuck"""
        arm = self.cell.arms["arm1"]
        self.step += 1
        save(f"stage1/{self.step:02d}_assist.png", self.cell.shoot("assist")["rgb"])
        pickable = [(b, g) for b in todo if self.fails(b) < 2 and (g := self.arm1_grasps(b, boxes))]
        log("Stage 1", f"벨트 위 {len(boxes)}개 중 줄 서지 않은 박스 {[b.id for b in todo]}, 집을 수 있는 것 {[b.id for b, _ in pickable]}",
            boxes={b.id: b.center for b in boxes}, todo=[b.id for b in todo])
        pickable.sort(key=lambda x: (-round(x[0].top), abs(x[1][0].shift)))
        if pickable:
            choice = next(((b, g, s) for b, g in pickable if (s := self.free_slot(boxes, b.id)) is not None), None)
            if choice is None:
                return "no_room"
            b, options, slot = choice
            box_in_grip = self.grasp_box(arm, b.id, options, record=True, refresh=lambda n=b.id: self.arm1_grasps(
                self.cell.box(n), self.cell.pile()))
            if box_in_grip is None:
                self.pick_fails[b.id] = (self.fails(b) + 1, self.cell.box(b.id).center)
                arm.park()
                return "picked"
            try:
                self.lift_to_carry(arm, self.z0 + 40, b.id, box_in_grip)
                self.place(arm, b.id, box_in_grip, (slot, 0.0), 0.0, self.z0)
            except Unreachable as error:
                log("실패", f"Arm 1이 {b.id}을 x {slot:.0f}에 놓지 못함 ({error}). 놓고 다시 본다", box=b.id)
                self.release_attach(b.id)
                arm.gripper(jaw_angle(OPEN_GAP), 0.3)
                arm.park()
                return "picked"
            now = self.cell.box(b.id)
            self.stats["line_picks"] += 1
            square = now.dims[0] - now.dims[1] < 1
            turned = abs(math.degrees(math.remainder(now.yaw, math.pi / 2 if square else math.pi)))
            if np.linalg.norm(now.center[:2] - [slot, 0]) > 15 or turned > math.degrees(YAW_OK) or now.tilt > MAX_TILT:
                self.stats["misplaced"] += 1
            log("Stage 1", f"Arm 1이 {b.id}을 x {slot:.0f}에 길이 방향으로 놓음: 목표에서 {np.linalg.norm(now.center[:2] - [slot, 0]):.1f}mm, "
                           f"길이 방향 {math.degrees(math.remainder(now.yaw, math.pi)):.1f}도", box=b.id, slot=slot, center=now.center)
            return "picked"
        for p in self.push_options(boxes, todo)[:4]:
            try:
                self.push(p)
                return "pushed"
            except Unreachable as error:
                log("Stage 1", f"{p.box_id} 밀기 자세가 닿지 않음 ({error}). 다음 후보", box=p.box_id)
                arm.park()
        return "stuck"

    def make_room(self, boxes: list[Box], todo: list[Box]) -> bool:
        """뒤쪽에 박스 하나 놓을 자리가 나도록 벨트를 움직인다. 줄 서지 않은 박스가 Arm 1이 닿는 곳을, 줄 선 박스가 스캔 지점을 넘지 않을 때만."""
        rear = min(x_span(b)[0] for b in boxes)
        half = max(b.dims[0] for b in todo) / 2
        todo_ids = {b.id for b in todo}
        ahead = [b.center[0] for b in boxes if b.id not in self.done and b.id not in todo_ids]
        limit = min([self.scan_xy[0] - max(ahead) if ahead else 1e9, max(self.slot_xs) - max(b.center[0] for b in todo)])
        need = next((n for gap in (LINE_GAP, LINE_GAP_TIGHT) if 0 < (n := self.slot_min(half) + half + gap - rear + 2) <= limit), None)
        if need is None:
            return False
        ref = min(boxes, key=lambda b: b.center[0]).id
        x0 = self.cell.box(ref).center[0]
        self.run_belt(lambda: self.cell.box(ref).center[0] - x0 >= need, f"Arm 1이 놓을 자리를 만들려고 벨트를 {need:.0f}mm 움직임", ref)
        return True

    # -- 스캔 지점 --
    def to_scan_point(self, name: str) -> None:
        sx = self.scan_xy[0]
        self.run_belt(lambda: self.cell.box(name).center[0] >= sx - 0.5, f"{name}을 스캔 지점으로 옮김", name)

    def find_barcode(self, name: str) -> tuple[str | None, np.ndarray, list[dict]]:
        """손목 카메라로 윗면과 먼 쪽 면을 보고, 바코드 면이 위로 올 때까지 굴린다. 반환: (바코드, 윗면 외관 특징, 본 면 목록)

        늘 먼 쪽 면을 올린다. 그 면에서 읽었으면 한 번으로 끝나고, 못 읽었으면 새로 먼 쪽에 온 면(굴리기 전 바닥면)을 이어서 본다.
        바코드가 먼 쪽이면 1번, 바닥면이면 2번, Arm 2 쪽이면 3번 굴린다. 끝면으로 선 박스는 한 번 굴리면 눕고, 같은 방법으로 이어진다.
        """
        seen: dict[str, str | None] = {}
        shown, known, feature, turned = [], None, None, False
        for turn in range(6):
            b = self.cell.box(name)
            up = face_toward(b, (0, 0, 1))
            code, feature = self.scan(name)
            seen[up] = code
            shown.append({"face": up, "rolls": turn, "result": code or "못 읽음"})
            if code or known:
                return code or known, feature, shown  # known인데 윗면에서 못 읽었으면 그래도 읽어 둔 값을 쓴다
            far = face_toward(b, (0, -1, 0))
            if far not in seen:
                known, flat, _ = self.wrist_read(name, "far")
                if flat is not None:
                    seen[far] = known
                    shown.append({"face": far, "rolls": turn, "result": known or "못 읽음"})
            left = [face for face in LONG_FACES if face not in seen]
            if not known and not left:
                break
            log("Stage 2", f"{name}: " + (f"바코드가 먼 쪽 {FACE_KO[far]}({far})에 있다. 그 면이 위로 오게 굴린다" if known else
                                         f"윗면과 먼 쪽 면에 바코드가 없다. 아직 못 본 긴 면 {left}. 먼 쪽 {FACE_KO[far]}({far})을 위로 올린다"),
                box=name, target=far)
            if not self.roll_up(name, far):
                if face_toward(self.cell.box(name), (0, 0, 1)) == up:
                    if turned:
                        log("Stage 2", f"{name}: 반대로도 넘어가지 않았다. 못 본 긴 면 {left}을 남기고 판정한다", box=name, unseen=left)
                        break
                    # 속 물건이 Arm 2 쪽 반대편으로 쏠리면 넘어가는 각이 커진다. 180도 돌려 놓으면 쏠림이 Arm 2 쪽으로 와서 작아진다
                    log("Stage 2", f"{name}: 굴렸지만 넘어가지 않았다. 스캔 지점에서 180도 돌려 반대쪽 면부터 굴린다", box=name)
                    self.turn_around(name)
                    turned = True
        return known, feature, shown

    def judge_at_scan(self, name: str) -> None:
        """스캔 지점의 박스: 바코드를 찾아 위로 맞추고 판정한다."""
        self.stats["scanned"] += 1
        with self.film(f"wrist_{name}", "wrist", 6, (480, 360)):
            code, feature, shown = self.find_barcode(name)
        self.cell.arms["arm2"].park()
        appearance = self.gallery.nearest(feature)
        verdict = judge(code, self.db, appearance, MATCH_THRESHOLD)
        log("판정", f"{name}(상품 {self.cell.meta[name]['product']}, 바코드 {self.cell.meta[name]['barcode']}): "
                   f"{[s['face'] + ' ' + s['result'] for s in shown]}, 외관 {appearance[0]} ({appearance[1]:.3f}) → {verdict['result']}",
            box=name, verdict=verdict, shown=shown, appearance=appearance)
        if verdict["result"] == "normal":
            self.discharge(name)
            up = face_toward(self.cell.box(name), (0, 0, 1))
            self.outcome(name, "normal", f"벨트 끝으로 내보냄 (위를 보는 면 {up}, 바코드 면 {self.cell.meta[name]['barcode']})")
        else:
            self.stage3(name, verdict, feature)

    def only(self, name: str) -> None:
        """--only: Stage 1 없이 그 박스를 스캔 지점에 놓고 Arm 2 동작만 본다. 다른 더미 박스는 치운다."""
        for b in self.cell.pile():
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

    # -- 전체 --
    def run(self) -> None:
        print(f"[시작] 벨트 위 더미 {len(self.cell.pile())}개", flush=True)
        save("start_top.png", self.cell.shoot("top")["rgb"])
        save("start_overview.png", self.cell.shoot("overview")["rgb"])
        save("start_assist.png", self.cell.shoot("assist")["rgb"])
        self.setup_db()
        with self.film("overview", "movie_wide", 45):
            if extra.only:
                self.only(extra.only)
            else:
                self.run_line()
        self.finish_run()

    def run_line(self) -> None:
        judged, pushes_in_row, line_done, gave_up = 0, 0, False, False
        line_movie = self.film("line_stage1", "movie_line", 20)
        line_movie.__enter__()
        while judged < args.boxes:
            self.check_lost()
            boxes = self.belt_boxes()
            waiting = [b for b in boxes if b.id not in self.done]
            if not waiting:
                break
            state = self.lined_up(boxes)
            todo = [b for b in waiting if not state[b.id]]
            ready = [b for b in waiting if state[b.id]]
            if todo and not gave_up:
                result = self.stage1_step(boxes, todo)
                pushes_in_row = pushes_in_row + 1 if result == "pushed" else 0
                if result == "picked" or (result == "pushed" and pushes_in_row < 4):
                    continue
                if result == "no_room" and self.make_room(boxes, todo):
                    continue
                if result != "no_room":
                    gave_up = True
                    log("Stage 1", f"Arm 1이 더 할 수 있는 일이 없다 ({'밀기만 4번 이어짐' if result == 'pushed' else result}). "
                                   f"줄 선 박스만 처리하고 사람을 부른다", todo=[b.id for b in todo])
                # 자리가 없으면 줄 선 맨 앞 박스를 먼저 처리해 벨트를 비운다
            if not todo and not line_done:
                line_done = True
                line_movie.__exit__(None, None, None)
                save("lined_up_top.png", self.cell.shoot("top")["rgb"])
                save("lined_up_assist.png", self.cell.shoot("assist")["rgb"])
                log("Stage 1", f"한 줄로 늘어놓기 끝: {sorted((round(float(b.center[0])), b.id) for b in boxes)}")
            front = max(ready, key=lambda b: b.center[0]) if ready else None
            loose = front is None or (todo and max(b.center[0] for b in todo) > front.center[0])
            if loose:  # 줄 선 박스가 없거나 줄 서지 않은 박스가 앞을 막았다
                front = self.loose_front(boxes)
                if front is None and self.clear_scan(boxes):
                    gave_up = False
                    continue
                direct = front is None
                front = front or self.arm2_direct(boxes)
                if front is None:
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
                self.stats["failed"] += 1
                log("실패", f"{front.id} 처리 중 멈춤: {error}. 두 팔을 대기 자세로 돌리고 박스는 사람이 치운 것으로 처리", box=front.id)
                self.outcome(front.id, "실패", str(error))
                for a in self.cell.arms.values():
                    a.gripper(jaw_angle(OPEN_GAP), 0.3)
                    a.park()
                self.release_attach(front.id)
                self.finish(front.id)
            gave_up, pushes_in_row = False, 0  # 벨트가 움직이고 자리가 났으니 남은 더미를 다시 본다
        if not line_done:
            line_movie.__exit__(None, None, None)
        if self.done - self.finished:
            self.run_belt(lambda: not (self.done - self.finished), "판정이 끝난 박스를 벨트 끝으로 내보냄", min(self.done - self.finished))

    def finish_run(self) -> None:
        self.cell.wait(0.3)  # 치운 박스의 자리가 렌더에 반영되게
        save("end_overview.png", self.cell.shoot("overview")["rgb"])
        left = [b.id for b in self.belt_boxes()]
        log("끝", f"판정 {self.stats['scanned']}개, 집기 {self.stats['picks']}번 (Arm 1 줄 세우기 {self.stats['line_picks']}번, "
                 f"재시도 {self.stats['pick_retries']}번, 임시 고정 {self.stats['attached']}번), 밀기 {self.stats['pushes']}번, "
                 f"벨트 이동 {self.stats['belt_moves']}번, 굴리기 {self.stats['rolls']}번 (실패 {self.stats['roll_fails']}번), "
                 f"Arm 2가 줄 맞춤 {self.stats['straightened']}번, 잘못 놓음 {self.stats['misplaced']}번, 떨어뜨림 {self.stats['dropped']}번, 처리 실패 {self.stats['failed']}번, 벨트에 남은 박스 {left}", **self.stats)
        import json

        summary = {"stats": self.stats, "outcomes": self.outcomes, "holds": self.holds}
        (flow.OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=flow._jsonable), encoding="utf-8")
        gifs = make_gifs()
        if gifs:
            log("영상", f"GIF {len(gifs)}개: {', '.join(gifs)}", gifs=gifs)


def main() -> None:
    LineFlow(load_config(args.config)).run()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        flow.ws.simulation_app.close()
