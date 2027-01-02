"""사람에게 말하고 답을 기다린다. 기다리는 동안에도 두 팔은 자리를 지키고 감시가 이어진다."""

from __future__ import annotations

import math
import os
import select
import sys
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

import perception as perc
from cell_logic import Box
from incline import in_normal_spot
from surface_check import is_unusable_image

ARM_WORDS = {"arm1": "Arm 1(흰색)", "arm2": "Arm 2(검은색)"}
CLEAR_WAIT_S = 3.0  # 벨트가 멎고 팔이 비킨 것을 이만큼 기다려 확인한다


class Keyboard:
    """한 줄씩 읽는다. 글자를 기다리며 멈춰 서지 않아 그동안 팔을 지킬 수 있다."""

    def __init__(self, stream=None) -> None:
        self._buffer = b""
        self._ended = False
        self.is_terminal = False
        try:
            self._fd: int | None = (sys.stdin if stream is None else stream).fileno()
            self.is_terminal = os.isatty(self._fd)
        except (AttributeError, OSError, ValueError):
            self._fd = None

    def _read(self) -> bool:
        """들어온 글자가 있으면 모은다. 읽은 것이 있으면 True."""
        if self._fd is None or self._ended:
            self._ended = True
            return False
        try:
            if not select.select([self._fd], [], [], 0)[0]:
                return False
            data = os.read(self._fd, 4096)
        except (OSError, ValueError):
            data = b""
        self._ended = not data
        self._buffer += data
        return bool(data)

    def forget(self) -> None:
        """묻기 전에 눌러 둔 Enter를 버린다. 남아 있으면 손을 빼기 전에 '치웠다'로 읽힌다."""
        while self._read():
            pass
        self._buffer = b""

    def line(self) -> str | None:
        """들어온 한 줄. 아직이면 None, 입력이 끊겼으면 EOFError."""
        self._read()
        text, newline, rest = self._buffer.partition(b"\n")
        if newline:
            self._buffer = rest
            return text.decode("utf-8", "replace").strip()
        if self._ended:
            raise EOFError("키보드 입력이 끊겼습니다.")
        return None


def mark_boxes(rgb: np.ndarray, cam: dict, boxes: list[Box], targets: Sequence[Box] = ()) -> np.ndarray:
    """위 카메라 사진에 상자 윗면을 노란 선으로, 치울 상자는 굵은 빨간 선과 화살표로 그린다."""
    out = rgb.copy()
    for box in boxes:
        cv2.polylines(out, [_top(cam, box)], True, (255, 220, 0), 2, cv2.LINE_AA)
    for target in targets:
        quad = _top(cam, target)
        cv2.polylines(out, [quad], True, (255, 0, 0), 4, cv2.LINE_AA)
        x, y = quad.mean(axis=0).astype(int)
        away = -1 if y > 90 else 1
        cv2.arrowedLine(out, (int(x), int(y + away * 80)), (int(x), int(y + away * 22)), (255, 0, 0), 4, cv2.LINE_AA, tipLength=0.35)
    return out


def _top(cam: dict, box: Box) -> np.ndarray:
    return np.round(perc.project(cam, np.column_stack([box.footprint(), np.full(4, box.top)]))).astype(np.int32)


def where_is(cfg: dict, pose: Box | None) -> str:
    """상자 자리를 셀 앞에 선 사람의 말로 바꾼다. 벨트는 왼쪽에서 오른쪽으로 흐르고 팔은 벨트 뒤쪽에 있다."""
    if pose is None:
        return "자리를 모르는 상자"
    x, y = pose.center[:2]
    table = cfg.get("turntable")
    if table and math.hypot(x - table["center_xy"][0], y - table["center_xy"][1]) <= table["diameter"] / 2 + 10:
        return "턴테이블 위의 상자"
    if in_normal_spot(cfg, (x, y)):
        return "정상 자리(검사 카메라 앞 테이프 안)의 상자"
    isolation = cfg.get("isolation") or {}
    for tray in isolation.get("trays", ()):
        if all(abs(v - c) <= s / 2 + 10 for v, c, s in zip((x, y), tray["xy"], isolation["size"])):
            return f"{'왼쪽' if tray['xy'][0] < 0 else '오른쪽'} 격리 트레이의 상자"
    if abs(y) > cfg["belt"]["width"] / 2 + 15:
        return f"벨트 {'뒤쪽(팔 쪽)' if y > 0 else '앞쪽(사람 쪽)'}으로 나간 상자"
    middle = float(cfg["belt"].get("center_x", 0.0))
    part = "왼쪽" if x < middle - 60 else "오른쪽" if x > middle + 60 else "가운데"
    return f"벨트 {part}에 있는 상자"


class Person:
    """TrackedCell의 person. 상자를 치워 달라고 하고, 치웠다고 할 때까지 기다린다.
    also: 한 번에 함께 치울 상자. holding: 상자를 쥔 채 받아 주기를 기다리는 팔. opened: 그 팔이 그리퍼를 벌린 뒤인가."""

    def __init__(self, device, cfg: dict, keyboard: Keyboard, folder: Callable[[], Path],
                 say: Callable[[str], None] = print, boxes: Callable[[], list[Box]] = list) -> None:
        self.device, self.cfg, self.keyboard = device, cfg, keyboard
        self._folder, self._say, self._boxes = folder, say, boxes
        self.calls: list[dict] = []

    def __call__(self, name: str, pose: Box | None, why: str, *, also: Sequence[Box | None] = (),
                 holding: str | None = None, opened: bool = False) -> None:
        self._make_safe(holding)
        self.calls.append({"box": name, "why": why} | ({"count": 1 + len(also)} if also else {}))
        poses = [p for p in (pose, *also) if p is not None]
        picture = self._picture(poses)
        self._say("")
        self._say("=" * 60)
        if holding:
            self._say("  팔이 쥔 상자를 받아 주세요. 벨트와 팔은 멈춰 있습니다.")
            self._say(f"  상자를 쥔 팔: {ARM_WORDS[holding]}")
        else:
            self._say(f"  상자를 {f'{1 + len(also)}개' if also else '하나'} 치워 주세요. 벨트와 팔은 멈춰 있습니다.")
            self._say(f"  치울 상자: {where_is(self.cfg, pose)}{f' {1 + len(also)}개 모두' if also else ''}")
        self._say(f"  까닭: {why}")
        self._say(f"  그림: {picture} ({'빨간 테두리' if poses else '노란 테두리는 자리를 아는 상자'})" if picture
                  else "  그림: 위 카메라 사진을 찍지 못했습니다.")
        self._say("  다른 상자는 건드리지 마세요.")
        self._say("=" * 60)
        done = "손으로 상자를 받친 다음 Enter를 누르세요. 바로 그리퍼가 벌어집니다." if holding and not opened else "치우고 손을 완전히 뺀 다음 Enter를 누르세요."
        self.ask(f"{done} 그만하려면 q를 넣고 Enter를 누르세요.")

    def ask(self, text: str, accept: Callable[[str], bool] = lambda answer: True) -> str:
        """답을 한 줄 받는다. 받아들일 수 없는 답이면 다시 묻고, q면 안전하게 멈춘다."""
        self.keyboard.forget()
        self._say(text)
        while True:
            answer = self._line()
            if answer.lower() in ("q", "ㅂ"):  # 한글 자판에서 q 자리를 눌러도 멈춘다
                self.device.trip("person", "사람이 그만하기를 골랐습니다.")
                self.device.hold_while(lambda: False)
            if accept(answer):
                return answer
            self._say(text)

    def _line(self) -> str:
        got: list[str] = []

        def waiting() -> bool:
            try:
                line = self.keyboard.line()
            except EOFError:
                self.device.trip("person", "키보드 입력이 끊겨 사람의 답을 받을 수 없습니다.")
                return True
            if line is not None:
                got.append(line)
            return not got

        self.device.hold_while(waiting)
        return got[0]

    def _make_safe(self, holding: str | None = None) -> None:
        """사람 손이 들어가기 전에 벨트, 턴테이블, 두 팔이 정말 멈췄는지 장치에 물어 확인한다.
        상자를 쥐고 받아 주기를 기다리는 팔(holding)은 비키지 않고 그 자리에서 버틴다."""
        end = self.device.clock.now() + CLEAR_WAIT_S
        while True:
            if self.device.motion is None:
                still = True
            else:
                status = self.device.motion_status()
                still = status.belt_cmd == 0 and status.belt_cur == 0 and status.tt_state == "IDLE"
            clear = self.device.arms_clear(but=holding)
            if still and clear:
                return
            if self.device.clock.now() > end:
                self.device.trip("person", "사람을 부르려는데 " + ("팔이 비켜 있지 않아" if still else "벨트나 턴테이블이 멎지 않아") + " 멈췄습니다.")
            pause = self.device.clock.now() + 0.1
            self.device.hold_while(lambda: self.device.clock.now() < pause)

    def _picture(self, poses: Sequence[Box]) -> Path | None:
        shot = self.device.shoot("top")
        if is_unusable_image(shot["rgb"]):
            return None
        path = self._folder() / "person" / f"{len(self.calls):02d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        marked = mark_boxes(shot["rgb"], perc.camera(self.cfg, "top"), self._boxes(), poses)
        cv2.imwrite(str(path), cv2.cvtColor(marked, cv2.COLOR_RGB2BGR))
        return path
