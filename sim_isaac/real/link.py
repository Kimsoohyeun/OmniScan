"""Jetson(카메라·벨트·턴테이블)과 노트북(로봇팔·흐름)을 네트워크로 잇는 모듈.

표준 라이브러리 TCP 소켓 위에 길이 머리말 + JSON + 무손실 배열 바이트를 올려,
노트북이 `CameraManager`·`MotionController`와 같은 함수·반환·예외로 Jetson 장치를 쓴다.
실행(`sim_isaac`에서): `python -m real.link make-token | serve | check`
"""
from __future__ import annotations

import argparse, hashlib, hmac, ipaddress, json, math, os, secrets, select, signal, socket, struct, sys, threading, time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import yaml

from real.cameras import CameraConfigError, CameraError, CameraManager, CameraTimeoutError
from real.motion import (
    BeltMoveEstimate, CalibrationError, DeviceCommandError, FirmwareInfo, HomingError,
    MotionConfig, MotionController, MotionError, MotionStatus, MotionStoppedError,
    MotionTimeoutError, NotHomedError, ProtocolError, WrongDeviceError,
)

PROTO_VER, DEFAULT_PORT = 1, 18700
DEFAULT_MOTION_LEASE_S, DEFAULT_HEARTBEAT_S = 1.0, 0.25
DEFAULT_CAMERA_TIMEOUT_S, DEFAULT_MOTION_TIMEOUT_S = 5.0, 2.0
MAX_HEADER_BYTES, DEFAULT_MAX_PAYLOAD_BYTES = 64 * 1024, 64 * 1024 * 1024
_HDR = struct.Struct("!I")
_DTYPES = {"uint8": np.dtype("<u1"), "float32": np.dtype("<f4")}
_LONG_OPS = frozenset({"belt_move", "home", "turn_to"})


class LinkError(RuntimeError): ...
class LinkAuthError(LinkError): ...
class LinkProtocolError(LinkError): ...
class MotionBusyError(LinkError, MotionError): ...


_EXC_MAP: dict[str, type[Exception]] = {
    c.__name__: c for c in (
        CameraConfigError, CameraTimeoutError, CameraError, ProtocolError, WrongDeviceError,
        MotionTimeoutError, DeviceCommandError, CalibrationError, HomingError, NotHomedError,
        MotionStoppedError, MotionBusyError, MotionError, LinkAuthError, LinkProtocolError, LinkError, ValueError,
    )
}


def _exc_dict(exc: Exception) -> dict[str, Any]:
    d: dict[str, Any] = {"err": type(exc).__name__ if type(exc).__name__ in _EXC_MAP else "LinkError", "msg": str(exc)}
    if isinstance(exc, DeviceCommandError):
        d["code"] = exc.code
    return d


def _raise_remote(hdr: dict[str, Any], fallback: type[Exception]) -> None:
    cls = _EXC_MAP.get(str(hdr.get("err") or ""), fallback)
    msg = str(hdr.get("msg") or "원격 오류가 발생했습니다.")
    raise DeviceCommandError(str(hdr.get("code") or "UNKNOWN"), msg) if cls is DeviceCommandError else cls(msg)


def _close_quiet(sock: socket.socket | None) -> None:
    if sock is None:
        return
    for fn in (lambda: sock.shutdown(socket.SHUT_RDWR), sock.close):
        try:
            fn()
        except OSError:
            pass


def _sock_closed(sock: socket.socket) -> bool:
    try:
        if not select.select([sock], [], [], 0)[0]:
            return False
        return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except BlockingIOError:
        return False
    except OSError:
        return True


def is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if h in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def create_token_file(path: str | Path, *, force: bool = False) -> Path:
    """HMAC 인증용 비밀 토큰 파일을 0600 권한으로 생성한다(값 비노출)."""
    out = Path(path)
    if out.exists() and not force:
        raise FileExistsError(f"토큰 파일이 이미 있습니다: {out} (덮어쓰려면 --force 사용)")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(out), os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if force else os.O_EXCL), 0o600)
    try:
        os.write(fd, (secrets.token_urlsafe(32) + "\n").encode("ascii"))
    finally:
        os.close(fd)
    os.chmod(out, 0o600)
    return out


def load_token(path: str | Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise LinkAuthError(f"토큰 파일을 찾을 수 없습니다: {p}")
    tok = p.read_text(encoding="utf-8").strip()
    if len(tok) < 16:
        raise LinkAuthError("토큰이 비어 있거나 너무 짧습니다(16자 이상 필요).")
    return tok


def _proof(token: str, nonce: str, role: str) -> str:
    return hmac.new(token.encode("utf-8"), f"{nonce}:{role}".encode("ascii"), hashlib.sha256).hexdigest()


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf, got = bytearray(n), 0
    view = memoryview(buf)
    while got < n:
        c = sock.recv_into(view[got:])
        if c == 0:
            raise EOFError("상대방이 연결을 닫았습니다.")
        got += c
    return bytes(buf)


def send_frame(sock: socket.socket, header: dict[str, Any], blobs: list[tuple[str, np.ndarray]] | None = None) -> None:
    hdr, parts = dict(header), []
    if blobs:
        metas = []
        for key, arr in blobs:
            dn = arr.dtype.name
            if dn not in _DTYPES:
                raise LinkProtocolError(f"전송할 수 없는 배열 자료형: {dn}")
            raw = np.ascontiguousarray(arr, dtype=_DTYPES[dn]).tobytes()
            metas.append({"key": key, "dtype": dn, "shape": [int(d) for d in arr.shape], "nbytes": len(raw)})
            parts.append(raw)
        hdr["blobs"] = metas
    hb = json.dumps(hdr, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(hb) > MAX_HEADER_BYTES:
        raise LinkProtocolError(f"머리말 크기가 한도({MAX_HEADER_BYTES}B)를 넘었습니다.")
    sock.sendall(_HDR.pack(len(hb)) + hb)
    for raw in parts:
        sock.sendall(raw)


def recv_frame(sock: socket.socket, *, max_header_bytes: int = MAX_HEADER_BYTES, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    (hlen,) = _HDR.unpack(_recv_exact(sock, _HDR.size))
    if hlen == 0 or hlen > max_header_bytes:
        raise LinkProtocolError(f"머리말 길이({hlen})가 허용 범위를 벗어났습니다.")
    try:
        hdr = json.loads(_recv_exact(sock, hlen).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LinkProtocolError("머리말 JSON이 깨졌습니다.") from exc
    if not isinstance(hdr, dict):
        raise LinkProtocolError("머리말 JSON 최상위는 객체여야 합니다.")
    arrays: dict[str, np.ndarray] = {}
    mlist = hdr.get("blobs")
    if mlist is not None:
        if not isinstance(mlist, list) or len(mlist) > 8:
            raise LinkProtocolError("배열 메타 목록 형식이 잘못되었습니다.")
        specs, total = [], 0
        for it in mlist:
            if not isinstance(it, dict):
                raise LinkProtocolError("배열 메타 항목이 객체가 아닙니다.")
            k, dn, sh, nb = it.get("key"), it.get("dtype"), it.get("shape"), it.get("nbytes")
            if (
                not isinstance(k, str) or not k or dn not in _DTYPES
                or not isinstance(sh, list) or not (1 <= len(sh) <= 4)
                or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in sh)
                or isinstance(nb, bool) or not isinstance(nb, int) or nb <= 0
            ):
                raise LinkProtocolError(f"배열 메타가 잘못되었습니다: dtype={dn!r}, shape={sh!r}, nbytes={nb!r}")
            dt, shape = _DTYPES[dn], tuple(int(d) for d in sh)
            if math.prod(shape) * dt.itemsize != nb or (total := total + nb) > max_payload_bytes:
                raise LinkProtocolError(f"배열 크기가 잘못되었거나 한도({max_payload_bytes}B)를 넘었습니다.")
            specs.append((k, dt, shape, nb))
        payload, pos = _recv_exact(sock, total), 0
        for k, dt, shape, nb in specs:
            arrays[k] = np.frombuffer(payload, dtype=dt, count=nb // dt.itemsize, offset=pos).reshape(shape).copy()
            pos += nb
    return hdr, arrays


def _open_auth_socket(host: str, port: int, role: str, token: str | None, timeout_s: float, max_hdr: int, max_pay: int) -> tuple[socket.socket, dict[str, Any]]:
    sock = socket.create_connection((host, int(port)), timeout=max(0.2, float(timeout_s)))
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(max(0.5, float(timeout_s)))
        hello, _ = recv_frame(sock, max_header_bytes=max_hdr, max_payload_bytes=max_pay)
        if hello.get("type") != "hello" or hello.get("proto") != PROTO_VER:
            raise LinkProtocolError(f"지원하지 않는 서버 응답: {hello.get('type')!r}")
        if hello.get("auth") and not token:
            raise LinkAuthError("서버가 비밀 토큰 인증을 요구하지만 토큰이 없습니다.")
        send_frame(sock, {"type": "auth", "role": role, "proof": _proof(token, str(hello.get("nonce") or ""), role) if token else ""})
        ans, _ = recv_frame(sock, max_header_bytes=max_hdr, max_payload_bytes=max_pay)
        if ans.get("type") == "auth_err":
            _raise_remote(ans, LinkAuthError)
        if ans.get("type") != "auth_ok":
            raise LinkProtocolError("서버 인증 응답이 올바르지 않습니다.")
        return sock, ans
    except Exception:
        _close_quiet(sock)
        raise


@dataclass
class _MotionSession:
    conn: socket.socket
    last_seen: float
    send_lock: threading.Lock = field(default_factory=threading.Lock)


class JetsonLinkServer:
    """Jetson 쪽 TCP 서버. 카메라와 모션은 별도 연결·스레드로 처리한다."""

    def __init__(self, *, host: str = "127.0.0.1", port: int = DEFAULT_PORT, cameras: CameraManager | None = None,
                 motion: MotionController | None = None, token: str | None = None, motion_lease_s: float = DEFAULT_MOTION_LEASE_S,
                 max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES, max_header_bytes: int = MAX_HEADER_BYTES) -> None:
        if cameras is None and motion is None:
            raise ValueError("카메라 또는 모션 중 하나 이상이 필요합니다.")
        if not is_loopback_host(host) and not token:
            raise LinkAuthError("127.0.0.1 이외 주소는 비밀 토큰 파일이 반드시 필요합니다.")
        if motion_lease_s <= 0:
            raise ValueError("motion_lease_s는 0보다 커야 합니다.")
        self.host, self._bind_port, self._cameras, self._motion, self._token = host, int(port), cameras, motion, token
        self.motion_lease_s, self.max_payload_bytes, self.max_header_bytes = float(motion_lease_s), int(max_payload_bytes), int(max_header_bytes)
        self._sock: socket.socket | None = None
        self._stop, self._threads = threading.Event(), []
        self._clients_lock, self._motion_lock = threading.Lock(), threading.Lock()
        self._clients: set[socket.socket] = set()
        self._motion_owner: _MotionSession | None = None

    @property
    def address(self) -> tuple[str, int]:
        if self._sock is None:
            raise LinkError("서버가 시작되지 않았습니다.")
        info = self._sock.getsockname()
        return str(info[0]), int(info[1])

    def __enter__(self) -> "JetsonLinkServer":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def start(self) -> tuple[str, int]:
        if self._sock is not None:
            return self.address
        srv = socket.socket(socket.AF_INET6 if ":" in self.host else socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self._bind_port))
        srv.listen(16)
        srv.settimeout(0.2)
        self._sock = srv
        self._stop.clear()
        self._threads = [threading.Thread(target=fn, daemon=True) for fn in ([self._accept_loop] + ([self._watchdog_loop] if self._motion else []))]
        for t in self._threads:
            t.start()
        return self.address

    def close(self) -> None:
        self._stop.set()
        srv, self._sock = self._sock, None
        _close_quiet(srv)
        with self._clients_lock:
            conns, self._clients = list(self._clients), set()
        for c in conns:
            _close_quiet(c)
        with self._motion_lock:
            self._motion_owner = None
        self._emergency_stop()
        for t in self._threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=1.5)
        self._threads = []

    def _emergency_stop(self) -> None:
        if self._motion is not None and self._motion.is_connected:
            try:
                self._motion.stop_all()
            except Exception:
                pass

    def _accept_loop(self) -> None:
        while not self._stop.is_set() and self._sock is not None:
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with self._clients_lock:
                self._clients.add(conn)
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _watchdog_loop(self) -> None:
        step = min(0.05, self.motion_lease_s / 5.0)
        while not self._stop.wait(step):
            expired = None
            with self._motion_lock:
                owner = self._motion_owner
                if owner is not None and (time.monotonic() - owner.last_seen) > self.motion_lease_s:
                    self._motion_owner, expired = None, owner
            if expired is not None:
                self._emergency_stop()
                _close_quiet(expired.conn)

    def _acquire_motion(self, conn: socket.socket) -> _MotionSession | None:
        stale = None
        with self._motion_lock:
            owner = self._motion_owner
            if owner is not None:
                if not _sock_closed(owner.conn):
                    return None
                stale, self._motion_owner = owner, None
            session = _MotionSession(conn=conn, last_seen=time.monotonic())
            self._motion_owner = session
        if stale is not None:
            self._emergency_stop()
            _close_quiet(stale.conn)
        return session

    def _handle_client(self, conn: socket.socket) -> None:
        session: _MotionSession | None = None
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(5.0)
            nonce = secrets.token_hex(32)
            send_frame(conn, {"type": "hello", "proto": PROTO_VER, "nonce": nonce, "auth": bool(self._token)})
            hdr, _ = recv_frame(conn, max_header_bytes=self.max_header_bytes, max_payload_bytes=self.max_payload_bytes)
            role, err = str(hdr.get("role") or ""), None
            if hdr.get("type") != "auth" or role not in ("camera", "motion"):
                err = ("LinkProtocolError", "인증 요청 형식이 잘못되었습니다.")
            elif self._token and not hmac.compare_digest(_proof(self._token, nonce, role), str(hdr.get("proof") or "")):
                err = ("LinkAuthError", "인증 토큰이 일치하지 않습니다.")
            elif role == "camera" and self._cameras is None:
                err = ("CameraError", "이 서버에는 카메라가 열려 있지 않습니다.")
            elif role == "motion" and self._motion is None:
                err = ("MotionError", "이 서버에는 모션 제어기가 연결되어 있지 않습니다.")
            elif role == "motion" and (session := self._acquire_motion(conn)) is None:
                err = ("MotionBusyError", "이미 다른 클라이언트가 모션을 제어 중입니다.")
            if err is not None:
                send_frame(conn, {"type": "auth_err", "err": err[0], "msg": err[1]})
                return
            send_frame(conn, {"type": "auth_ok", "proto": PROTO_VER, "lease_s": self.motion_lease_s})
            conn.settimeout(0.3)
            while not self._stop.is_set():
                try:
                    req, _ = recv_frame(conn, max_header_bytes=self.max_header_bytes, max_payload_bytes=self.max_payload_bytes)
                except socket.timeout:
                    continue
                rid, op, args = req.get("id"), req.get("op"), req.get("args") or {}
                if not isinstance(rid, int) or not isinstance(args, dict):
                    raise LinkProtocolError("요청 형식이 잘못되었습니다.")
                if role == "camera":
                    self._dispatch(conn, None, "camera", rid, str(op), args)
                else:
                    assert session is not None
                    session.last_seen = time.monotonic()
                    if op == "hb":
                        with session.send_lock:
                            send_frame(conn, {"id": rid, "ok": True, "result": None})
                    elif op in _LONG_OPS:
                        threading.Thread(target=self._dispatch, args=(conn, session, "motion", rid, str(op), args), daemon=True).start()
                    else:
                        self._dispatch(conn, session, "motion", rid, str(op), args)
        except LinkProtocolError as exc:
            try:
                send_frame(conn, {"id": 0, "ok": False, **_exc_dict(exc)})
            except OSError:
                pass
        except (EOFError, OSError):
            pass
        finally:
            if session is not None:
                with self._motion_lock:
                    owned = self._motion_owner is session
                    if owned:
                        self._motion_owner = None
                if owned:
                    self._emergency_stop()
            with self._clients_lock:
                self._clients.discard(conn)
            _close_quiet(conn)

    def _dispatch(self, conn: socket.socket, session: _MotionSession | None, role: str, rid: int, op: str, args: dict[str, Any]) -> None:
        blobs: list[tuple[str, np.ndarray]] | None = None
        try:
            if role == "camera":
                c, res = self._cameras, (tuple(args["res"]) if args.get("res") is not None else None)
                assert c is not None
                if op == "camera_names":
                    result: Any = c.camera_names
                elif op == "close_all":
                    c.close_all()
                    result = None
                elif op == "camera_model":
                    m = c.camera_model(str(args["name"]), res=res)
                    result = {k: (m[k].tolist() if isinstance(m[k], np.ndarray) else m[k]) for k in ("eye", "look", "up", "hfov", "res", "rectified")}
                elif op == "shoot":
                    shot = c.shoot(str(args["name"]), depth=bool(args.get("depth", False)), res=res, flush=bool(args.get("flush", True)), enforce_max_open=bool(args.get("enforce_max_open", True)))
                    blobs = [("rgb", shot["rgb"])] + ([("depth", shot["depth"])] if "depth" in shot else [])
                    result = {**{k: shot[k] for k in ("timestamp", "hfov", "rectified", "warnings", "sync_diff_ms") if k in shot}, "res": list(shot["res"])}
                else:
                    raise LinkProtocolError(f"알 수 없는 카메라 명령: {op!r}")
            else:
                m = self._motion
                assert m is not None
                ops = {
                    "status": lambda: asdict(m.status()), "firmware": lambda: asdict(m.firmware),
                    "belt_run": lambda: m.belt_run(args["direction"], speed_cmd=args.get("speed_cmd")),
                    "belt_stop": m.belt_stop, "stop_all": m.stop_all, "turning": lambda: bool(m.turning()),
                    "belt_move": lambda: asdict(m.belt_move(args["mm"], speed_cmd=args.get("speed_cmd"))),
                    "home": lambda: asdict(m.home(timeout_s=args.get("timeout_s"))),
                    "turn_start": lambda: m.turn_start(args["deg"], shortest=bool(args.get("shortest", False))),
                    "turn_to": lambda: asdict(m.turn_to(args["deg"], timeout_s=args.get("timeout_s"), shortest=bool(args.get("shortest", False)))),
                }
                if op not in ops:
                    raise LinkProtocolError(f"알 수 없는 모션 명령: {op!r}")
                result = ops[op]()
            reply = {"id": rid, "ok": True, "result": result}
        except Exception as exc:  # noqa: BLE001
            blobs, reply = None, {"id": rid, "ok": False, **_exc_dict(exc)}
        try:
            with (session.send_lock if session is not None else ExitStack()):
                send_frame(conn, reply, blobs=blobs)
        except OSError:
            pass


class _RpcClient:
    """카메라·모션 공통 비동기 응답/하트비트/재연결 클라이언트."""

    def __init__(self, host: str, port: int, role: str, *, token: str | None, token_file: str | Path | None,
                 timeout_s: float, err_cls: type[Exception], timeout_cls: type[Exception],
                 heartbeat_interval_s: float = DEFAULT_HEARTBEAT_S, enable_heartbeat: bool = False,
                 max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES, max_header_bytes: int = MAX_HEADER_BYTES) -> None:
        self.host, self.port, self._role = host, int(port), role
        self._token = token if token is not None else (load_token(token_file) if token_file else None)
        self._timeout_s, self._err_cls, self._to_cls = float(timeout_s), err_cls, timeout_cls
        self._hb_s, self._enable_hb = float(heartbeat_interval_s), bool(enable_heartbeat)
        self._max_pay, self._max_hdr = int(max_payload_bytes), int(max_header_bytes)
        self._lock, self._send_lock = threading.Lock(), threading.Lock()
        self._sock: socket.socket | None = None
        self._gen = self._req_id = 0
        self._pending: dict[int, list[Any]] = {}
        self._rx_t: threading.Thread | None = None
        self._hb_t: threading.Thread | None = None
        self._hb_stop, self._hb_paused, self._lease_s = threading.Event(), threading.Event(), DEFAULT_MOTION_LEASE_S

    def _ensure_connected(self) -> tuple[socket.socket, int]:
        with self._lock:
            if self._sock is not None:
                return self._sock, self._gen
            try:
                sock, ans = _open_auth_socket(self.host, self.port, self._role, self._token, self._timeout_s, self._max_hdr, self._max_pay)
            except (LinkAuthError, MotionBusyError, LinkProtocolError, CameraError, MotionError):
                raise
            except OSError as exc:
                raise self._err_cls(f"Jetson({self._role}) 서버 연결 실패: {exc}") from exc
            sock.settimeout(0.3)
            self._gen += 1
            gen, self._sock, self._lease_s = self._gen, sock, float(ans.get("lease_s") or DEFAULT_MOTION_LEASE_S)
            self._hb_stop.clear()
            self._rx_t = threading.Thread(target=self._rx_loop, args=(sock, gen), daemon=True)
            self._rx_t.start()
            if self._enable_hb:
                self._hb_t = threading.Thread(target=self._hb_loop, args=(sock, gen), daemon=True)
                self._hb_t.start()
            return sock, gen

    def _drop(self, expected_gen: int | None = None, reason: Exception | None = None) -> None:
        with self._lock:
            if expected_gen is not None and expected_gen != self._gen:
                return
            sock, self._sock = self._sock, None
            self._hb_stop.set()
            waiters, self._pending = list(self._pending.values()), {}
        _close_quiet(sock)
        err = reason or self._err_cls(f"원격({self._role}) 연결이 끊겼습니다.")
        for w in waiters:
            if w[1] is None and w[3] is None:
                w[3] = err
                w[0].set()

    def close(self) -> None:
        self._drop()
        for t in (self._hb_t, self._rx_t):
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=1.0)

    def _rx_loop(self, sock: socket.socket, gen: int) -> None:
        while True:
            try:
                hdr, blobs = recv_frame(sock, max_header_bytes=self._max_hdr, max_payload_bytes=self._max_pay)
            except socket.timeout:
                with self._lock:
                    if self._sock is not sock:
                        return
                continue
            except (LinkProtocolError, EOFError, OSError) as exc:
                self._drop(expected_gen=gen, reason=exc if isinstance(exc, LinkProtocolError) else self._err_cls(f"원격({self._role}) 연결 끊김: {exc}"))
                return
            rid = hdr.get("id")
            if not isinstance(rid, int):
                self._drop(expected_gen=gen, reason=LinkProtocolError("응답 번호가 정수가 아닙니다."))
                return
            with self._lock:
                w = self._pending.pop(rid, None)
            if w is not None:
                w[1], w[2] = hdr, blobs
                w[0].set()

    def _hb_loop(self, sock: socket.socket, gen: int) -> None:
        interval = min(self._hb_s, max(0.03, self._lease_s / 3.0))
        while not self._hb_stop.wait(interval):
            with self._lock:
                if self._sock is not sock or self._gen != gen:
                    return
            if not self._hb_paused.is_set():
                try:
                    with self._send_lock:
                        send_frame(sock, {"id": 0, "op": "hb", "args": {}})
                except OSError:
                    return

    def _rpc(self, op: str, args: dict[str, Any] | None = None, *, timeout_s: float | None = None, retry: str = "never") -> tuple[Any, dict[str, np.ndarray]]:
        eff_t, tries = (self._timeout_s if timeout_s is None else float(timeout_s)), {"never": 1, "disconnect": 2, "stop": 3}[retry]
        for i in range(tries):
            sock, gen = self._ensure_connected()
            w: list[Any] = [threading.Event(), None, None, None]
            with self._lock:
                if self._sock is not sock or self._gen != gen:
                    if i + 1 < tries:
                        continue
                    raise self._err_cls(f"원격({self._role}) 연결이 끊겼습니다.")
                self._req_id += 1
                rid = self._req_id
                self._pending[rid] = w
            try:
                with self._send_lock:
                    send_frame(sock, {"id": rid, "op": op, "args": args or {}})
            except OSError as exc:
                self._drop(expected_gen=gen)
                if i + 1 < tries:
                    continue
                raise self._err_cls(f"원격({op}) 전송 실패: {exc}") from exc
            if not w[0].wait(timeout=eff_t):
                self._drop(expected_gen=gen)
                if retry == "stop" and i + 1 < tries:
                    continue
                raise self._to_cls(f"원격({op}) 응답이 {eff_t:.2f}초 안에 오지 않았습니다.")
            if w[3] is not None:
                if isinstance(w[3], LinkProtocolError) or retry == "never" or i + 1 >= tries:
                    raise w[3]
                continue
            if not w[1].get("ok"):
                _raise_remote(w[1], self._err_cls)
            return w[1].get("result"), (w[2] or {})
        raise self._err_cls(f"원격({op}) 실행 실패")


class RemoteCameras(_RpcClient):
    """`CameraManager`와 같은 인터페이스로 Jetson 카메라를 호출한다."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, *, token: str | None = None,
                 token_file: str | Path | None = None, timeout_s: float = DEFAULT_CAMERA_TIMEOUT_S, **kw: Any) -> None:
        super().__init__(host, port, "camera", token=token, token_file=token_file, timeout_s=timeout_s,
                         err_cls=CameraError, timeout_cls=CameraTimeoutError, enable_heartbeat=False, **kw)

    def __enter__(self) -> "RemoteCameras": return self
    def __exit__(self, *_: Any) -> None: self.close()

    @property
    def camera_names(self) -> list[str]:
        return [str(n) for n in self._rpc("camera_names", retry="disconnect")[0]]

    def shoot(self, name: str, depth: bool = False, res: tuple[int, int] | None = None, *, flush: bool = True, enforce_max_open: bool = True) -> dict[str, Any]:
        meta, blobs = self._rpc("shoot", {"name": name, "depth": bool(depth), "res": list(res) if res is not None else None, "flush": bool(flush), "enforce_max_open": bool(enforce_max_open)}, retry="disconnect")
        if "rgb" not in blobs or (depth and "depth" not in blobs):
            raise LinkProtocolError("원격 촬영 응답에 영상 배열이 빠져 있습니다.")
        out: dict[str, Any] = {
            "rgb": blobs["rgb"], "timestamp": float(meta["timestamp"]), "res": (int(meta["res"][0]), int(meta["res"][1])),
            "hfov": meta.get("hfov"), "rectified": bool(meta.get("rectified", False)), "warnings": list(meta.get("warnings") or []),
        }
        if depth:
            out["depth"] = blobs["depth"]
            if "sync_diff_ms" in meta:
                out["sync_diff_ms"] = float(meta["sync_diff_ms"])
        return out

    def camera_model(self, name: str, res: tuple[int, int] | None = None) -> dict[str, Any]:
        d, _ = self._rpc("camera_model", {"name": name, "res": list(res) if res is not None else None}, retry="disconnect")
        return {**{k: (np.asarray(d[k], dtype=float) if d.get(k) is not None else None) for k in ("eye", "look", "up")},
                "hfov": d.get("hfov"), "res": list(d["res"]) if d.get("res") is not None else None, "rectified": bool(d.get("rectified", False))}

    def close_all(self) -> None:
        try:
            self._rpc("close_all", retry="disconnect")
        finally:
            self.close()


class RemoteMotion(_RpcClient):
    """`MotionController`와 같은 인터페이스로 Jetson 벨트·턴테이블을 제어한다."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, *, token: str | None = None,
                 token_file: str | Path | None = None, timeout_s: float = DEFAULT_MOTION_TIMEOUT_S,
                 heartbeat_interval_s: float = DEFAULT_HEARTBEAT_S, enable_heartbeat: bool = True, **kw: Any) -> None:
        super().__init__(host, port, "motion", token=token, token_file=token_file, timeout_s=timeout_s,
                         err_cls=MotionError, timeout_cls=MotionTimeoutError, heartbeat_interval_s=heartbeat_interval_s,
                         enable_heartbeat=enable_heartbeat, **kw)
        self._fw_cache: FirmwareInfo | None = None

    def __enter__(self) -> "RemoteMotion":
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None: self.close()
    def pause_heartbeat(self) -> None: self._hb_paused.set()
    def resume_heartbeat(self) -> None: self._hb_paused.clear()
    def connect(self) -> FirmwareInfo:
        self._ensure_connected()
        return self.firmware

    @property
    def firmware(self) -> FirmwareInfo:
        if self._fw_cache is None:
            self._fw_cache = FirmwareInfo(**self._rpc("firmware", retry="disconnect")[0])
        return self._fw_cache

    def status(self) -> MotionStatus: return MotionStatus(**self._rpc("status", retry="disconnect")[0])
    def belt_run(self, direction: int, speed_cmd: int | None = None) -> int: return int(self._rpc("belt_run", {"direction": direction, "speed_cmd": speed_cmd}, retry="never")[0])
    def belt_stop(self) -> None: self._rpc("belt_stop", retry="stop")
    def stop_all(self) -> None: self._rpc("stop_all", retry="stop")
    def turning(self) -> bool: return bool(self._rpc("turning", retry="disconnect")[0])

    def belt_move(self, mm: float, *, speed_cmd: int | None = None) -> BeltMoveEstimate:
        if not math.isfinite(mm):
            raise ValueError("이동 거리(mm)는 유한한 숫자여야 합니다.")
        lim = (self._fw_cache.belt_max_run_ms / 1000.0) if self._fw_cache else 12.0
        return BeltMoveEstimate(**self._rpc("belt_move", {"mm": mm, "speed_cmd": speed_cmd}, timeout_s=max(self._timeout_s, lim + 3.0), retry="never")[0])

    def home(self, *, timeout_s: float | None = None) -> MotionStatus:
        wait_s = (float(timeout_s) if timeout_s is not None else 30.0) + max(2.0, self._timeout_s)
        return MotionStatus(**self._rpc("home", {"timeout_s": timeout_s}, timeout_s=wait_s, retry="never")[0])

    def turn_start(self, deg: float, *, shortest: bool = False) -> int:
        if not math.isfinite(deg):
            raise ValueError("목표 각도는 유한한 숫자여야 합니다.")
        return int(self._rpc("turn_start", {"deg": deg, "shortest": bool(shortest)}, retry="never")[0])

    def turn_to(self, deg: float, *, timeout_s: float | None = None, shortest: bool = False) -> MotionStatus:
        if not math.isfinite(deg):
            raise ValueError("목표 각도는 유한한 숫자여야 합니다.")
        wait_s = (float(timeout_s) if timeout_s is not None else 20.0) + max(2.0, self._timeout_s)
        return MotionStatus(**self._rpc("turn_to", {"deg": deg, "timeout_s": timeout_s, "shortest": bool(shortest)}, timeout_s=wait_s, retry="never")[0])


def load_link_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"연결 설정 파일을 찾을 수 없습니다: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"연결 설정 파일이 매핑 형식이 아닙니다: {p}")
    return raw


def run_check(host: str, port: int, *, token: str | None = None, count: int = 10, cameras: list[str] | None = None,
              depth_cameras: set[str] | None = None, camera_timeout_s: float = DEFAULT_CAMERA_TIMEOUT_S,
              motion_timeout_s: float = DEFAULT_MOTION_TIMEOUT_S) -> dict[str, Any]:
    """연결, 카메라별 촬영 시간(기본 10장), 모션 상태를 점검한다. 아무것도 움직이지 않는다."""
    dset, cam_rows, cam_err = set(depth_cameras or set()), [], None
    try:
        with RemoteCameras(host, port, token=token, timeout_s=camera_timeout_s) as rc:
            for name in (cameras if cameras is not None else rc.camera_names):
                use_d, ts, res_seen, mb, err = name in dset, [], None, 0.0, None
                for _ in range(count):
                    t0 = time.perf_counter()
                    try:
                        shot = rc.shoot(name, depth=use_d)
                    except Exception as exc:  # noqa: BLE001
                        err = str(exc)
                        break
                    ts.append((time.perf_counter() - t0) * 1000.0)
                    res_seen = shot["res"]
                    mb = (shot["rgb"].nbytes + (shot["depth"].nbytes if "depth" in shot else 0)) / (1024.0 * 1024.0)
                cam_rows.append({"name": name, "res": list(res_seen) if res_seen else None, "depth": use_d, "ok": len(ts), "total": count,
                                 "mb": round(mb, 2), "error": err, "avg_ms": round(sum(ts) / len(ts), 2) if ts else None,
                                 "min_ms": round(min(ts), 2) if ts else None, "max_ms": round(max(ts), 2) if ts else None})
    except Exception as exc:  # noqa: BLE001
        cam_err = str(exc)
    mot: dict[str, Any] = {"ok": False, "error": None, "status": None, "firmware": None}
    try:
        with RemoteMotion(host, port, token=token, timeout_s=motion_timeout_s, enable_heartbeat=False) as rm:
            mot = {"ok": True, "error": None, "firmware": asdict(rm.firmware), "status": asdict(rm.status())}
    except Exception as exc:  # noqa: BLE001
        mot["error"] = str(exc)
    return {"host": host, "port": int(port), "auth": bool(token), "cameras_error": cam_err, "cameras": cam_rows, "motion": mot}


def format_check_report(report: dict[str, Any]) -> str:
    lines = [f"Jetson 연결 점검 ({report['host']}:{report['port']} | 인증={'토큰' if report['auth'] else '없음(로컬)'})", "=" * 86, "[카메라 촬영 시간]"]
    if report["cameras_error"]:
        lines.append(f"  연결 실패: {report['cameras_error']}")
    elif not report["cameras"]:
        lines.append("  (등록된 카메라 없음)")
    else:
        lines.extend([f"{'이름':<10} {'해상도':<12} {'깊이':<5} {'성공':<7} {'평균(ms)':>9} {'최소(ms)':>9} {'최대(ms)':>9} {'크기(MB)':>9}", "-" * 86])
        for c in report["cameras"]:
            rs = f"{c['res'][0]}x{c['res'][1]}" if c["res"] else "-"
            vs = [f"{c[k]:.1f}" if c[k] is not None else "-" for k in ("avg_ms", "min_ms", "max_ms")]
            lines.append(f"{c['name']:<10} {rs:<12} {'예' if c['depth'] else '아니오':<5} {c['ok']}/{c['total']:<5} {vs[0]:>9} {vs[1]:>9} {vs[2]:>9} {c['mb']:>9.2f}")
            if c["error"]:
                lines.append(f"  └ 오류: {c['error']}")
    lines.extend(["-" * 86, "[모션 상태 (움직이지 않음)]"])
    m = report["motion"]
    if not m["ok"]:
        lines.append(f"  연결/조회 실패: {m['error']}")
    else:
        st, fw = MotionStatus(**m["status"]), FirmwareInfo(**m["firmware"])
        lines.extend([
            f"  펌웨어: {fw.device_id} v{fw.fw_ver} (proto={fw.proto_ver}, wd={fw.watchdog_ms}ms, belt_max={fw.belt_max_run_ms}ms)",
            f"  벨트: 목표={st.belt_cmd}% 현재={st.belt_cur}% 워치독={'발생' if st.wd_tripped else '정상'} 최대구동={'발생' if st.belt_limit_tripped else '정상'}",
            f"  턴테이블: 상태={st.tt_state} 결과={st.tt_res} 위치={st.tt_pos}스텝({st.tt_deg:.1f}도) 홈={'예' if st.homed else '아니오'} 센서={'감지' if st.home_sw else '열림'}",
        ])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m real.link", description="OmniScan Jetson-노트북 네트워크 연결 도구")
    sub = p.add_subparsers(dest="command", required=True)
    pt = sub.add_parser("make-token", help="HMAC 인증용 비밀 토큰 파일 생성 (권한 0600)")
    pt.add_argument("--out", required=True, type=Path)
    pt.add_argument("--force", action="store_true")
    ps = sub.add_parser("serve", help="Jetson에서 카메라·모션 서버 시작")
    pc = sub.add_parser("check", help="노트북에서 연결·카메라 10장 시간·모션 상태 점검 (움직이지 않음)")
    for sp in (ps, pc):
        for flag, kw in (("--config", {"type": Path}), ("--host", {}), ("--port", {"type": int}), ("--token-file", {"type": Path})):
            sp.add_argument(flag, **kw)
    for flag, kw in (("--cameras-config", {"type": Path}), ("--motion-config", {"type": Path}), ("--lease", {"type": float})):
        ps.add_argument(flag, **kw)
    for flag, kw in (("--count", {"type": int, "default": 10}), ("--cameras", {"nargs": "+"}), ("--depth-cameras", {"nargs": "+", "default": []})):
        pc.add_argument(flag, **kw)
    return p


def run_cli(argv: list[str] | None = None, *, stdout: TextIO | None = None, cameras: CameraManager | None = None,
            motion: MotionController | None = None, ready_event: threading.Event | None = None, stop_event: threading.Event | None = None) -> int:
    out_io, args = (sys.stdout if stdout is None else stdout), build_parser().parse_args(argv)
    if args.command == "make-token":
        saved = create_token_file(args.out, force=args.force)
        out_io.write(f"[완료] 비밀 토큰 파일 생성(권한 0600): {saved}\n주의: 토큰 값은 화면·로그·깃에 남기지 마세요.\n")
        return 0
    cfg = load_link_config(args.config) if args.config else {}
    host = args.host or cfg.get("host") or "127.0.0.1"
    port = int(args.port if args.port is not None else cfg.get("port", DEFAULT_PORT))
    tok_path = args.token_file or cfg.get("token_file")
    token = load_token(tok_path) if tok_path else None
    max_pay = int(float(cfg.get("max_payload_mb", 64)) * 1024 * 1024)
    if args.command == "check":
        rep = run_check(host, port, token=token, count=args.count, cameras=args.cameras, depth_cameras=set(args.depth_cameras),
                        camera_timeout_s=float(cfg.get("camera_timeout_s", DEFAULT_CAMERA_TIMEOUT_S)),
                        motion_timeout_s=float(cfg.get("motion_timeout_s", DEFAULT_MOTION_TIMEOUT_S)))
        out_io.write(format_check_report(rep) + "\n")
        return 0 if (not rep["cameras_error"] and not any(c["error"] for c in rep["cameras"]) and rep["motion"]["ok"]) else 1

    lease_s = float(args.lease if args.lease is not None else cfg.get("motion_lease_s", DEFAULT_MOTION_LEASE_S))
    with ExitStack() as stack:
        cam_mgr = cameras or (stack.enter_context(CameraManager(args.cameras_config or cfg["cameras_config"])) if (args.cameras_config or cfg.get("cameras_config")) else None)
        mot_ctrl = motion or (stack.enter_context(MotionController(MotionConfig.from_yaml(args.motion_config or cfg["motion_config"]))) if (args.motion_config or cfg.get("motion_config")) else None)
        server = stack.enter_context(JetsonLinkServer(host=host, port=port, cameras=cam_mgr, motion=mot_ctrl, token=token, motion_lease_s=lease_s, max_payload_bytes=max_pay))
        bh, bp = server.address
        out_io.write(f"[시작] Jetson 서버 대기 중: {bh}:{bp} (인증={'토큰' if token else '로컬 전용'}, 감시={lease_s:.2f}초)\n")
        if cam_mgr is not None:
            out_io.write(f"  카메라: 등록=[{', '.join(cam_mgr.camera_names)}] 열림=[{', '.join(cam_mgr.open_cameras)}]\n")
        if mot_ctrl is not None:
            st = mot_ctrl.status()
            out_io.write(f"  벨트·턴테이블: 벨트={st.belt_cmd}%/{st.belt_cur}%, 턴테이블={st.tt_state}({st.tt_pos}스텝, 홈={'예' if st.homed else '아니오'})\n")
        out_io.flush()
        if ready_event is not None:
            ready_event.set()
        if stop_event is not None:
            while not stop_event.wait(0.05):
                pass
        else:
            prev = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, lambda *_: server._stop.set())
            try:
                while not server._stop.wait(0.2):
                    pass
            except KeyboardInterrupt:
                out_io.write("\n[종료] 벨트와 턴테이블을 세우고 서버를 닫습니다.\n")
            finally:
                signal.signal(signal.SIGTERM, prev)
    return 0


def main() -> None:
    try:
        sys.exit(run_cli())
    except (LinkError, CameraError, MotionError, ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"[오류] {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
