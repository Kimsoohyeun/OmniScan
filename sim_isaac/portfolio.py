"""포트폴리오에 쓸 그림·GIF를 sim_isaac/out/에서 골라 images/, gifs/로 옮기고 목록 문서를 유지한다.
Pillow와 numpy만 쓰며 Isaac Sim(flow, flow_line 등)은 불러오지 않는다.

실행:
  python sim_isaac/portfolio.py candidates [out 폴더]
  python sim_isaac/portfolio.py add <파일 또는 jpg 프레임 폴더> --name <이름> --caption "<설명>" [--source "<출처>"] [--still]
  python sim_isaac/portfolio.py selftest
"""

from __future__ import annotations

import argparse
import hashlib
import io
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_OUT = HERE / "out"

IMAGE_MAX_WIDTH = 1280
IMAGE_TARGET_BYTES = 1_500_000        # 그림 목표 크기 (1.5MB 이하)
GIF_TARGET_BYTES = 5_000_000          # GIF 목표 크기 (5MB 이하)
GIF_MIN_WIDTH = 320                   # GIF 축소 시 최소 가로 픽셀
HOOK_LIMIT_BYTES = 10 * 1024 * 1024   # 깃 pre-commit 훅 한도 (10MiB)

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
LINK_RE = re.compile(r"^\[([^\]]+)\]\(([^)]+)\)$")

# flow_line.py의 GIF_STYLE을 그대로 복사 (flow_line을 import하면 Isaac Sim이 뜨므로 직접 둔다)
GIF_STYLE = {  # 이름 앞부분 -> (가로 픽셀, 한 장 시간 ms, 최대 장 수, 장을 건너뛰면 그만큼 길게 보여 실제 속도를 지킬지)
    "overview": (480, 80, 160, False),
    "line": (480, 100, 120, False),
    "flip": (480, 66, 80, True),
    "wrist": (400, 100, 80, True),
    "table": (400, 100, 80, True),
}
DEFAULT_GIF_STYLE = (480, 80, 100, True)

REP_PNG_NAMES = {
    "start_overview.png",
    "lined_up_top.png",
    "end_overview.png",
    "start_top.png",
    "start_assist.png",
    "overview.png",
    "flip_inside.png",
    "inspect.png",
    "scan.png",
    "side.png",
    "top.png",
}
SKIP_DIRS = {"db_cache", "dataset", "so101", "textures"}

NOTICE_LINE = "> 모두 Isaac Sim 시뮬레이션 렌더 영상이며 실제 장비 영상이 아니다."
IMAGES_TITLE = "# Isaac Sim 포트폴리오 그림 목록"
GIFS_TITLE = "# Isaac Sim 포트폴리오 GIF 목록"
TABLE_HEADER = "| 파일 | 설명 | 출처 | 커밋 | 날짜 | 크기 |"
TABLE_SEP = "| --- | --- | --- | --- | --- | --- |"


def format_size(n_bytes: int) -> str:
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):.2f}MB"
    if n_bytes >= 1024:
        return f"{round(n_bytes / 1024)}KB"
    return f"{n_bytes}B"


def validate_name(name: str) -> str:
    if not NAME_RE.match(name):
        raise ValueError(
            f"이름은 영문 소문자·숫자·밑줄(_)·하이픈(-)만 쓸 수 있습니다: {name!r}"
        )
    return name


def sanitize_cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").splitlines()).strip() or "-"


def default_source(src: Path) -> str:
    resolved = src.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return src.name


def git_commit_tag(cwd: Path = REPO_ROOT) -> str:
    """현재 HEAD 짧은 해시. 작업 트리에 변경이 있으면 '+수정'을 붙인다."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return sha
    dirty = False
    for line in status.splitlines():
        if not line.strip():
            continue
        rel = line[3:].strip().split(" -> ")[-1].strip('"')
        # 방금 저장한 포트폴리오 폴더 자체의 변경은 코드 수정으로 보지 않는다
        if rel.startswith("sim_isaac/images/") or rel.startswith("sim_isaac/gifs/"):
            continue
        dirty = True
        break
    return f"{sha}+수정" if dirty else sha


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_checked(dest: Path, data: bytes, hook_limit: int = HOOK_LIMIT_BYTES) -> None:
    """깃 훅 한도를 넘는 파일은 절대 쓰지 않고 오류를 낸다."""
    if len(data) > hook_limit:
        raise RuntimeError(
            f"결과 크기({format_size(len(data))})가 깃 훅 한도({format_size(hook_limit)})를 넘어 저장하지 않았습니다: {dest.name}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def has_transparency(im: Image.Image) -> bool:
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        alpha = im.convert("RGBA").getchannel("A")
        return alpha.getextrema()[0] < 255
    return False


def is_graphic(im: Image.Image) -> bool:
    """그래프·도표처럼 색이 적은 그림이면 True(PNG), 사진·렌더 화면이면 False(JPG)."""
    if has_transparency(im):
        return True
    arr = np.asarray(im.convert("RGB"))
    flat = arr.reshape(-1, 3)
    if len(flat) > 600_000:
        step = max(1, len(flat) // 600_000)
        flat = flat[::step]
    packed = (
        (flat[:, 0].astype(np.uint32) << 16)
        | (flat[:, 1].astype(np.uint32) << 8)
        | flat[:, 2].astype(np.uint32)
    )
    uniq, counts = np.unique(packed, return_counts=True)
    if len(uniq) <= 1024:
        return True
    q5 = (
        ((flat[:, 0] >> 3).astype(np.uint32) << 10)
        | ((flat[:, 1] >> 3).astype(np.uint32) << 5)
        | (flat[:, 2] >> 3).astype(np.uint32)
    )
    quniq = len(np.unique(q5))
    top16 = float(np.sort(counts)[-16:].sum()) / len(packed)
    return quniq <= 150 and top16 >= 0.92


def _encode_png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _encode_jpg(im: Image.Image, quality: int = 90) -> bytes:
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        rgb = bg
    else:
        rgb = im.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def encode_image(im: Image.Image) -> tuple[bytes, str, str]:
    """그림을 가로 1280px 이하, 1.5MB 이하 목표로 인코딩해 (바이트, 확장자, 요약)을 돌려준다."""
    im = ImageOps.exif_transpose(im)
    orig_size = im.size
    graphic = is_graphic(im)
    transparent = has_transparency(im)

    if im.width > IMAGE_MAX_WIDTH:
        new_h = max(1, round(im.height * IMAGE_MAX_WIDTH / im.width))
        im = im.resize((IMAGE_MAX_WIDTH, new_h), Image.LANCZOS)

    if graphic:
        data = _encode_png(im)
        ext = ".png"
        note = f"{orig_size[0]}x{orig_size[1]}→{im.width}x{im.height}, PNG(optimize)"
        if len(data) > IMAGE_TARGET_BYTES and not transparent:
            pal = im.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
            pal_data = _encode_png(pal)
            if len(pal_data) < len(data):
                data = pal_data
                note = f"{orig_size[0]}x{orig_size[1]}→{im.width}x{im.height}, PNG(256색 optimize)"
        if len(data) <= IMAGE_TARGET_BYTES or transparent:
            return data, ext, note

    # 사진(렌더 화면)이거나 PNG로 1.5MB를 넘은 불투명 그림 -> JPG 품질 90부터 시도
    ext = ".jpg"
    for quality in (90, 85, 80, 75, 70):
        data = _encode_jpg(im, quality=quality)
        if len(data) <= IMAGE_TARGET_BYTES:
            note = f"{orig_size[0]}x{orig_size[1]}→{im.width}x{im.height}, JPG(q={quality})"
            return data, ext, note

    cur = im
    while cur.width > 320 and len(data) > IMAGE_TARGET_BYTES:
        nw = max(320, int(cur.width * 0.85))
        nh = max(1, round(cur.height * nw / cur.width))
        cur = im.resize((nw, nh), Image.LANCZOS)
        data = _encode_jpg(cur, quality=75)
    note = f"{orig_size[0]}x{orig_size[1]}→{cur.width}x{cur.height}, JPG(q=75)"
    return data, ext, note


def _quantize_frames_common_palette(frames: list[Image.Image], colors: int = 128) -> list[Image.Image]:
    """flow_line.py의 make_gifs() 방식: 여러 장에서 뽑은 공통 팔레트로 디더링 없이 양자화한다."""
    width = frames[0].width
    height = frames[0].height
    samples = frames[:: max(1, len(frames) // 6)][:6]
    board = Image.new("RGB", (width, height * len(samples)))
    for i, im in enumerate(samples):
        board.paste(im, (0, i * height))
    palette = board.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    return [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]


def _encode_gif_from_rgb(
    frames: list[Image.Image],
    durations: list[int],
    width: int,
    step: int,
    colors: int = 128,
) -> tuple[bytes, int, int, int]:
    """RGB 프레임 목록을 width·step에 맞춰 공통 팔레트 GIF로 인코딩한다."""
    n = len(frames)
    kept: list[Image.Image] = []
    out_durs: list[int] = []
    target_w = min(width, frames[0].width)
    for i in range(0, n, step):
        im = frames[i]
        if im.width != target_w:
            im = im.resize((target_w, max(1, round(im.height * target_w / im.width))), Image.LANCZOS)
        kept.append(im)
        out_durs.append(sum(durations[i : min(i + step, n)]))
    quantized = _quantize_frames_common_palette(kept, colors=colors)
    buf = io.BytesIO()
    dur_arg: int | list[int] = out_durs if len(set(out_durs)) > 1 else out_durs[0]
    quantized[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=dur_arg,
        loop=0,
        optimize=True,
    )
    avg_dur = round(sum(out_durs) / len(out_durs))
    return buf.getvalue(), target_w, len(kept), avg_dur


def _shrink_gif_to_target(
    frames: list[Image.Image],
    durations: list[int],
    initial_width: int,
    initial_step: int = 1,
    target_bytes: int = GIF_TARGET_BYTES,
) -> tuple[bytes, int, int, int, int]:
    """가로 크기(최소 320px)와 장 건너뛰기를 조절해 target_bytes 이하 GIF를 만든다."""
    orig_w = frames[0].width
    min_w = min(orig_w, GIF_MIN_WIDTH)
    raw_widths = [initial_width, 640, 480, 400, 360, 320, min_w]
    widths: list[int] = []
    for w in raw_widths:
        w = min(w, orig_w)
        if w >= min_w and w <= initial_width and w not in widths:
            widths.append(w)
    if not widths:
        widths = [min_w]

    data, cur_w, kept_n, avg_dur = _encode_gif_from_rgb(frames, durations, widths[0], initial_step)
    cur_step = initial_step
    if len(data) <= target_bytes:
        return data, cur_w, kept_n, cur_step, avg_dur

    # 1단계: 현재 간격으로 가로 크기를 조금씩 줄여 본다 (2.5배 이내 초과일 때 우선 시도)
    if len(data) <= target_bytes * 2.5:
        for w in widths[1:]:
            data, cur_w, kept_n, avg_dur = _encode_gif_from_rgb(frames, durations, w, initial_step)
            if len(data) <= target_bytes:
                return data, cur_w, kept_n, initial_step, avg_dur

    # 2단계: 장을 건너뛰면서 가로 크기도 함께 맞춘다 (장을 건너뛰면 한 장 시간을 늘려 속도 유지)
    n = len(frames)
    step = initial_step + 1
    while step < n:
        # 장이 너무 줄어 1장만 남지 않게 제한
        if math.ceil(n / step) < 2:
            break
        cap_w = 480 if step == initial_step + 1 else (400 if step == initial_step + 2 else min_w)
        step_widths = [w for w in widths if w <= cap_w] or [min_w]
        for w in step_widths:
            data, cur_w, kept_n, avg_dur = _encode_gif_from_rgb(frames, durations, w, step)
            cur_step = step
            if len(data) <= target_bytes:
                return data, cur_w, kept_n, cur_step, avg_dur
        # 여전히 목표보다 많이 크면 간격을 비례해서 늘린다
        ratio = len(data) / (target_bytes * 0.85)
        next_step = max(step + 1, math.ceil(step * max(1.2, ratio)))
        if next_step >= n and step < n - 1:
            next_step = max(step + 1, n // 2)
        if next_step == step:
            break
        step = next_step

    # 3단계: 최소 폭·최대 간격에서도 넘으면 색 수를 64색으로 줄여 한 번 더 시도
    if len(data) > target_bytes:
        data, cur_w, kept_n, avg_dur = _encode_gif_from_rgb(frames, durations, min_w, cur_step, colors=64)

    return data, cur_w, kept_n, cur_step, avg_dur


def read_gif_frames(path: Path) -> tuple[list[Image.Image], list[int]]:
    frames: list[Image.Image] = []
    durations: list[int] = []
    with Image.open(path) as im:
        n = getattr(im, "n_frames", 1)
        for i in range(n):
            im.seek(i)
            dur = int(im.info.get("duration", 80) or 80)
            frames.append(im.convert("RGB"))
            durations.append(max(20, dur))
    return frames, durations


def build_gif_from_folder(folder: Path) -> tuple[bytes, Image.Image, str]:
    """jpg 프레임 폴더(out/.../movie/<이름>/)에서 공통 128색 팔레트 GIF를 만든다."""
    files = sorted(folder.glob("*.jpg"))
    if not files:
        files = sorted(folder.glob("*.jpeg"))
    if len(files) < 2:
        raise ValueError(f"GIF를 만들 jpg 프레임이 2장 미만입니다: {folder} ({len(files)}장)")

    width, ms, most, realtime = next(
        (v for k, v in GIF_STYLE.items() if folder.name.startswith(k)),
        DEFAULT_GIF_STYLE,
    )
    step0 = max(1, math.ceil(len(files) / most))

    # 초기 선택 프레임만 먼저 읽어 flow_line.py의 make_gifs()와 같은 방식으로 만든다
    selected_files = files[::step0]
    base_frames: list[Image.Image] = []
    for f in selected_files:
        with Image.open(f) as im:
            rgb = im.convert("RGB")
            base_w = min(width, rgb.width)
            if rgb.width != base_w:
                rgb = rgb.resize((base_w, max(1, round(rgb.height * base_w / rgb.width))), Image.LANCZOS)
            base_frames.append(rgb)

    base_dur = ms * step0 if realtime else ms
    durations = [base_dur] * len(base_frames)

    data, out_w, kept_n, extra_step, avg_dur = _shrink_gif_to_target(
        base_frames, durations, initial_width=base_frames[0].width, initial_step=1
    )
    total_step = step0 * extra_step

    # 대표 정지 화면은 양자화 전 원본 가운데 프레임을 쓴다
    mid_file = files[len(files) // 2]
    with Image.open(mid_file) as im:
        still_img = im.convert("RGB")

    note = f"{len(files)}장→{kept_n}장 (간격 {total_step}, {out_w}px, {avg_dur}ms/장)"
    return data, still_img, note


def parse_readme_rows(readme: Path) -> list[dict[str, str]]:
    if not readme.exists():
        return []
    rows: list[dict[str, str]] = []
    for line in readme.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s.startswith("|") or not s.endswith("|"):
            continue
        parts = [p.strip() for p in s.strip("|").split("|")]
        if len(parts) < 6:
            continue
        if parts[0] in ("파일", "---") or all(set(p) <= {"-", ":"} for p in parts[:6]):
            continue
        m = LINK_RE.match(parts[0])
        filename = m.group(1) if m else parts[0].strip("`")
        rows.append(
            {
                "filename": filename,
                "caption": parts[1],
                "source": parts[2],
                "commit": parts[3],
                "date": parts[4],
                "size": parts[5],
            }
        )
    return rows


def write_readme(readme: Path, title: str, rows: list[dict[str, str]]) -> None:
    lines = [
        title,
        "",
        NOTICE_LINE,
        "",
        TABLE_HEADER,
        TABLE_SEP,
    ]
    for r in rows:
        fn = r["filename"]
        lines.append(
            f"| [{fn}]({fn}) | {r['caption']} | {r['source']} | {r['commit']} | {r['date']} | {r['size']} |"
        )
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")


def upsert_readme(
    readme: Path,
    title: str,
    filename: str,
    caption: str,
    source: str,
    commit: str,
    day: str,
    size_bytes: int,
) -> bool:
    """이름(확장자 제외한 stem) 기준으로 행을 갱신하거나 추가한다. 기존 행을 바꿨으면 True."""
    rows = parse_readme_rows(readme)
    stem = Path(filename).stem
    entry = {
        "filename": filename,
        "caption": sanitize_cell(caption),
        "source": sanitize_cell(source),
        "commit": sanitize_cell(commit),
        "date": day,
        "size": format_size(size_bytes),
    }
    replaced = False
    for i, r in enumerate(rows):
        if Path(r["filename"]).stem == stem:
            rows[i] = entry
            replaced = True
            break
    if not replaced:
        rows.append(entry)
    write_readme(readme, title, rows)
    return replaced


def _save_image_object(
    im: Image.Image,
    name: str,
    caption: str,
    source: str,
    images_dir: Path,
    commit: str,
    day: str,
    hook_limit: int = HOOK_LIMIT_BYTES,
) -> tuple[Path, bool, str]:
    data, ext, note = encode_image(im)
    dest = images_dir / f"{name}{ext}"
    existing = [p for p in images_dir.glob(f"{name}.*") if p.suffix.lower() in IMAGE_EXTS] if images_dir.exists() else []
    overwritten = bool(existing)

    _write_checked(dest, data, hook_limit=hook_limit)
    for old in existing:
        if old != dest:
            old.unlink(missing_ok=True)

    upsert_readme(images_dir / "README.md", IMAGES_TITLE, dest.name, caption, source, commit, day, len(data))
    return dest, overwritten, note


def add_item(
    src: Path,
    name: str,
    caption: str,
    source: str | None = None,
    still: bool = False,
    root: Path = HERE,
    hook_limit: int = HOOK_LIMIT_BYTES,
) -> dict:
    validate_name(name)
    if not src.exists():
        raise FileNotFoundError(f"입력 경로를 찾을 수 없습니다: {src}")

    images_dir = root / "images"
    gifs_dir = root / "gifs"
    src_label = source if source is not None else default_source(src)
    commit = git_commit_tag()
    today = date.today().isoformat()

    if src.is_file() and src.suffix.lower() in IMAGE_EXTS:
        with Image.open(src) as im:
            dest, overwritten, note = _save_image_object(
                im, name, caption, src_label, images_dir, commit, today, hook_limit=hook_limit
            )
        return {
            "kind": "image",
            "path": dest,
            "size": dest.stat().st_size,
            "overwritten": overwritten,
            "note": note,
            "still": None,
        }

    if src.is_file() and src.suffix.lower() == ".gif":
        orig_size = src.stat().st_size
        still_img: Image.Image | None = None
        if orig_size <= GIF_TARGET_BYTES:
            data = src.read_bytes()
            note = f"원본 그대로 복사 ({format_size(orig_size)})"
            if still:
                frames, _ = read_gif_frames(src)
                still_img = frames[len(frames) // 2]
        else:
            frames, durations = read_gif_frames(src)
            orig_w = frames[0].width
            data, out_w, kept_n, step, avg_dur = _shrink_gif_to_target(
                frames, durations, initial_width=orig_w, initial_step=1
            )
            if len(data) > GIF_TARGET_BYTES:
                raise RuntimeError(
                    f"GIF를 5MB 이하로 줄이지 못했습니다 ({format_size(len(data))}): {src}"
                )
            note = (
                f"축소: {orig_w}px→{out_w}px, {len(frames)}장→{kept_n}장"
                f" (간격 {step}, {avg_dur}ms/장), {format_size(orig_size)}→{format_size(len(data))}"
            )
            if still:
                still_img = frames[len(frames) // 2]

        dest = gifs_dir / f"{name}.gif"
        overwritten = dest.exists()
        _write_checked(dest, data, hook_limit=hook_limit)
        upsert_readme(gifs_dir / "README.md", GIFS_TITLE, dest.name, caption, src_label, commit, today, len(data))

        still_info = None
        if still and still_img is not None:
            still_path, still_over, still_note = _save_image_object(
                still_img,
                f"{name}_still",
                f"{caption} (대표 정지 화면)",
                src_label,
                images_dir,
                commit,
                today,
                hook_limit=hook_limit,
            )
            still_info = {"path": still_path, "size": still_path.stat().st_size, "overwritten": still_over, "note": still_note}

        return {
            "kind": "gif",
            "path": dest,
            "size": dest.stat().st_size,
            "overwritten": overwritten,
            "note": note,
            "still": still_info,
        }

    if src.is_dir():
        data, still_img, note = build_gif_from_folder(src)
        if len(data) > GIF_TARGET_BYTES:
            raise RuntimeError(
                f"프레임 폴더로 만든 GIF가 5MB를 넘습니다 ({format_size(len(data))}): {src}"
            )
        dest = gifs_dir / f"{name}.gif"
        overwritten = dest.exists()
        _write_checked(dest, data, hook_limit=hook_limit)
        upsert_readme(gifs_dir / "README.md", GIFS_TITLE, dest.name, caption, src_label, commit, today, len(data))

        still_info = None
        if still:
            still_path, still_over, still_note = _save_image_object(
                still_img,
                f"{name}_still",
                f"{caption} (대표 정지 화면)",
                src_label,
                images_dir,
                commit,
                today,
                hook_limit=hook_limit,
            )
            still_info = {"path": still_path, "size": still_path.stat().st_size, "overwritten": still_over, "note": still_note}

        return {
            "kind": "gif",
            "path": dest,
            "size": dest.stat().st_size,
            "overwritten": overwritten,
            "note": note,
            "still": still_info,
        }

    raise ValueError(f"지원하지 않는 입력 형식입니다 (PNG/JPG/GIF 또는 jpg 프레임 폴더만 가능): {src}")


def _saved_index(root: Path) -> tuple[dict[int, dict[str, str]], list[tuple[str, str]]]:
    """저장된 파일의 (크기 -> {sha256: 상대경로}), (출처 문자열, 상대경로) 목록을 만든다."""
    by_size_hash: dict[int, dict[str, str]] = {}
    by_source: list[tuple[str, str]] = []
    for sub in ("images", "gifs"):
        d = root / sub
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.name != "README.md":
                sz = p.stat().st_size
                by_size_hash.setdefault(sz, {})[file_sha256(p)] = f"{sub}/{p.name}"
        for row in parse_readme_rows(d / "README.md"):
            by_source.append((row["source"], f"{sub}/{row['filename']}"))
    return by_size_hash, by_source


def _match_saved(
    cand: Path,
    base: Path,
    by_size_hash: dict[int, dict[str, str]],
    by_source: list[tuple[str, str]],
) -> str | None:
    if cand.is_file():
        bucket = by_size_hash.get(cand.stat().st_size)
        if bucket:
            h = file_sha256(cand)
            if h in bucket:
                return bucket[h]
    rel_base = cand.relative_to(base).as_posix() if cand != base else cand.name
    rel_repo = default_source(cand)
    for src_text, saved_rel in by_source:
        if not src_text or src_text == "-":
            continue
        if rel_repo == src_text or rel_base == src_text or src_text.endswith("/" + rel_base):
            return saved_rel
    return None


def display_path(p: Path, fallback_base: Path | None = None) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        if fallback_base is not None:
            try:
                return p.resolve().relative_to(fallback_base.resolve()).as_posix()
            except ValueError:
                pass
        return str(p)


def collect_candidates(out_dir: Path, root: Path = HERE) -> dict[str, list[dict]]:
    if not out_dir.exists():
        raise FileNotFoundError(f"폴더를 찾을 수 없습니다: {out_dir}")

    by_hash, by_source = _saved_index(root)
    gifs: list[dict] = []
    movies: list[dict] = []
    reps: list[dict] = []
    damages: list[dict] = []

    def _disp(p: Path) -> str:
        return display_path(p, fallback_base=out_dir)

    def skipped(p: Path) -> bool:
        try:
            parts = p.relative_to(out_dir).parts
        except ValueError:
            parts = p.parts
        return any(part in SKIP_DIRS for part in parts)

    # 1) */gif/*.gif
    for p in sorted(out_dir.rglob("*.gif")):
        if skipped(p) or (p.parent.name != "gif" and out_dir.name != "gif"):
            continue
        gifs.append(
            {
                "path": _disp(p),
                "size": p.stat().st_size,
                "saved": _match_saved(p, out_dir, by_hash, by_source),
            }
        )

    # 2) */movie/*/ 프레임 폴더
    movie_dirs: list[Path] = []
    if out_dir.name == "movie":
        movie_dirs = sorted(p for p in out_dir.iterdir() if p.is_dir())
    else:
        for m in sorted(out_dir.rglob("movie")):
            if m.is_dir() and not skipped(m):
                movie_dirs.extend(sorted(p for p in m.iterdir() if p.is_dir()))
    for d in movie_dirs:
        jpgs = list(d.glob("*.jpg"))
        if not jpgs:
            continue
        total = sum(f.stat().st_size for f in jpgs)
        movies.append(
            {
                "path": _disp(d),
                "frames": len(jpgs),
                "size": total,
                "saved": _match_saved(d, out_dir, by_hash, by_source),
            }
        )

    # 3) 대표 PNG 및 */damage/*.png
    for p in sorted(out_dir.rglob("*.png")):
        if skipped(p):
            continue
        if p.parent.name == "damage":
            damages.append(
                {
                    "path": _disp(p),
                    "size": p.stat().st_size,
                    "saved": _match_saved(p, out_dir, by_hash, by_source),
                }
            )
        elif p.name in REP_PNG_NAMES:
            reps.append(
                {
                    "path": _disp(p),
                    "size": p.stat().st_size,
                    "saved": _match_saved(p, out_dir, by_hash, by_source),
                }
            )

    return {"gifs": gifs, "movies": movies, "reps": reps, "damages": damages}


def print_candidates(out_dir: Path, root: Path = HERE) -> None:
    data = collect_candidates(out_dir, root=root)
    sections = [
        ("GIF 파일 (*/gif/*.gif)", data["gifs"], False),
        ("영상 프레임 폴더 (*/movie/*/)", data["movies"], True),
        ("대표 그림 (start_overview.png, lined_up_top.png, end_overview.png 등)", data["reps"], False),
        ("파손 비교 그림 (*/damage/*.png)", data["damages"], False),
    ]
    total = sum(len(v) for v in data.values())
    print(f"포트폴리오 저장 후보 ({display_path(out_dir)}): 총 {total}건")
    for title, items, is_movie in sections:
        print(f"\n[{title}] {len(items)}건")
        if not items:
            print("  (없음)")
            continue
        for it in items:
            mark = f"  [저장됨: {it['saved']}]" if it["saved"] else ""
            if is_movie:
                print(f"  {it['path']}/  ({it['frames']}장, {format_size(it['size'])}){mark}")
            else:
                print(f"  {it['path']}  ({format_size(it['size'])}){mark}")


def run_selftest() -> None:
    """임시 폴더에서 PNG, 5MB 초과 GIF, jpg 프레임 폴더, 10MB 한도 보호, candidates를 검증한다."""
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory(prefix="portfolio_selftest_") as td:
        tmp = Path(td)
        out_root = tmp / "work"
        src_dir = tmp / "src"
        src_dir.mkdir(parents=True)

        # 1) 색이 적은 그래프 PNG (1800x900) -> 1280px 이하 PNG로 저장
        chart = Image.new("RGB", (1800, 900), (255, 255, 255))
        draw = ImageDraw.Draw(chart)
        draw.line([(120, 780), (1680, 780)], fill=(30, 30, 30), width=4)
        draw.line([(120, 120), (120, 780)], fill=(30, 30, 30), width=4)
        for i, h in enumerate((260, 420, 580, 490, 620)):
            x0 = 220 + i * 260
            draw.rectangle([x0, 780 - h, x0 + 140, 780], fill=(40, 120, 210))
        chart_path = src_dir / "chart.png"
        chart.save(chart_path)

        res_chart = add_item(chart_path, "sample_chart", "성공률 비교 막대 그래프", source="selftest 그래프", root=out_root)
        assert res_chart["path"].suffix == ".png", f"그래프는 PNG여야 함: {res_chart['path']}"
        assert res_chart["size"] <= IMAGE_TARGET_BYTES
        with Image.open(res_chart["path"]) as im:
            assert im.width == IMAGE_MAX_WIDTH, f"가로 1280px 기대, 실제 {im.width}"
        assert not res_chart["overwritten"]

        # 2) 색이 많은 렌더 화면 PNG (1600x900) -> 1280px 이하 JPG로 저장 + 덮어쓰기 확인
        yy, xx = np.mgrid[0:900, 0:1600]
        photo_arr = np.stack(
            [
                ((xx * 255 // 1600) + rng.integers(0, 25, size=(900, 1600))) % 256,
                ((yy * 255 // 900) + rng.integers(0, 25, size=(900, 1600))) % 256,
                (((xx + yy) * 255 // 2500) + rng.integers(0, 25, size=(900, 1600))) % 256,
            ],
            axis=-1,
        ).astype(np.uint8)
        photo_path = src_dir / "render.png"
        Image.fromarray(photo_arr).save(photo_path)

        res_photo = add_item(photo_path, "sample_render", "작업 셀 렌더 화면", source="selftest 렌더", root=out_root)
        assert res_photo["path"].suffix == ".jpg", f"렌더 화면은 JPG여야 함: {res_photo['path']}"
        assert res_photo["size"] <= IMAGE_TARGET_BYTES
        with Image.open(res_photo["path"]) as im:
            assert im.width == IMAGE_MAX_WIDTH

        res_photo2 = add_item(photo_path, "sample_render", "작업 셀 렌더 화면 (수정)", source="selftest 렌더", root=out_root)
        assert res_photo2["overwritten"] is True, "같은 이름 재저장 시 덮어씀 표시 필요"
        img_rows = parse_readme_rows(out_root / "images" / "README.md")
        render_rows = [r for r in img_rows if Path(r["filename"]).stem == "sample_render"]
        assert len(render_rows) == 1 and "수정" in render_rows[0]["caption"]

        # 3) 5MB 넘는 큰 GIF 생성 -> 5MB 이하 축소 + 최소 가로 320px + 재생 시간 유지 + --still 확인
        big_frames = []
        for k in range(36):
            noise = rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)
            # 프레임마다 움직이는 사각형을 넣어 실제 영상처럼 구성
            x = (k * 15) % 540
            noise[100:220, x : x + 90] = [240, 140, 30]
            big_frames.append(Image.fromarray(noise))
        big_gif_path = src_dir / "huge.gif"
        big_frames[0].save(
            big_gif_path,
            save_all=True,
            append_images=big_frames[1:],
            duration=80,
            loop=0,
            optimize=False,
        )
        big_orig_size = big_gif_path.stat().st_size
        assert big_orig_size > GIF_TARGET_BYTES, f"테스트용 큰 GIF가 5MB 미만임: {big_orig_size}"

        res_big = add_item(big_gif_path, "big_clip", "큰 GIF 축소 시험", source="selftest 큰 GIF", still=True, root=out_root)
        assert res_big["size"] <= GIF_TARGET_BYTES, f"5MB 이하 실패: {res_big['size']}"
        assert res_big["still"] is not None and res_big["still"]["path"].exists()
        with Image.open(res_big["path"]) as gim:
            assert gim.width >= GIF_MIN_WIDTH, f"최소 가로 320px 미만: {gim.width}"
            total_ms = 0
            for i in range(gim.n_frames):
                gim.seek(i)
                total_ms += int(gim.info.get("duration", 0))
            orig_total_ms = len(big_frames) * 80
            assert abs(total_ms - orig_total_ms) <= 200, f"재생 시간 불일치: {total_ms}ms vs {orig_total_ms}ms"

        # 4) 작은 GIF (5MB 이하) -> 원본 그대로 복사 확인
        small_frames = [Image.new("RGB", (320, 200), (40 * i % 256, 100, 180)) for i in range(6)]
        small_gif_path = src_dir / "small.gif"
        small_frames[0].save(small_gif_path, save_all=True, append_images=small_frames[1:], duration=100, loop=0)
        res_small = add_item(small_gif_path, "small_clip", "작은 GIF 복사 시험", source="selftest 작은 GIF", root=out_root)
        assert res_small["path"].read_bytes() == small_gif_path.read_bytes(), "작은 GIF가 그대로 복사되지 않음"

        # 5) jpg 프레임 폴더(movie/flip_01_test/) -> 공통 128색 팔레트 GIF + --still 확인
        movie_dir = src_dir / "out" / "run1" / "movie" / "flip_01_test"
        movie_dir.mkdir(parents=True)
        for i in range(18):
            frame = Image.new("RGB", (640, 360), (220, 225, 230))
            d = ImageDraw.Draw(frame)
            d.rectangle([60 + i * 20, 120, 180 + i * 20, 240], fill=(230, 120, 40))
            frame.save(movie_dir / f"{i:05d}.jpg", quality=90)

        res_movie = add_item(movie_dir, "flip_demo", "프레임 폴더 GIF 시험", still=True, root=out_root)
        assert res_movie["path"].exists() and res_movie["size"] <= GIF_TARGET_BYTES
        assert res_movie["still"] is not None and res_movie["still"]["path"].exists()

        # 6) README 헤더·안내 문구·행 수 확인
        img_readme = (out_root / "images" / "README.md").read_text(encoding="utf-8")
        gif_readme = (out_root / "gifs" / "README.md").read_text(encoding="utf-8")
        assert NOTICE_LINE in img_readme and NOTICE_LINE in gif_readme
        assert len(parse_readme_rows(out_root / "images" / "README.md")) == 4  # chart, render, big_still, flip_still
        assert len(parse_readme_rows(out_root / "gifs" / "README.md")) == 3    # big_clip, small_clip, flip_demo

        # 7) 깃 훅 한도(10MB) 초과 거부 확인 (파일이 디스크에 쓰이지 않아야 함)
        blocked_dest = out_root / "images" / "too_big.png"
        try:
            _write_checked(blocked_dest, b"x" * 2048, hook_limit=1024)
            raise AssertionError("한도 초과 쓰기가 막히지 않았습니다")
        except RuntimeError:
            assert not blocked_dest.exists(), "한도 초과 파일이 디스크에 남았습니다"

        # 8) candidates 동작 및 저장됨 표시 확인
        fake_out = src_dir / "out"
        (fake_out / "run1" / "gif").mkdir(parents=True)
        shutil.copy2(small_gif_path, fake_out / "run1" / "gif" / "small.gif")
        shutil.copy2(chart_path, fake_out / "run1" / "start_overview.png")
        (fake_out / "run1" / "damage").mkdir(parents=True)
        shutil.copy2(photo_path, fake_out / "run1" / "damage" / "pile0_01_top_up.png")
        cands = collect_candidates(fake_out, root=out_root)
        assert len(cands["gifs"]) == 1 and cands["gifs"][0]["saved"] == "gifs/small_clip.gif"
        assert len(cands["movies"]) == 1
        assert len(cands["reps"]) == 1
        assert len(cands["damages"]) == 1

        print(
            "selftest 통과: "
            f"그래프 PNG({format_size(res_chart['size'])}), "
            f"렌더 JPG({format_size(res_photo['size'])}, 덮어씀 확인), "
            f"큰 GIF({format_size(big_orig_size)}→{format_size(res_big['size'])}, still 포함), "
            f"작은 GIF 복사({format_size(res_small['size'])}), "
            f"프레임 폴더 GIF({format_size(res_movie['size'])}, still 포함), "
            "목록 갱신·10MB 한도 보호·candidates 모두 정상"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="포트폴리오용 그림·GIF를 sim_isaac/images/, sim_isaac/gifs/에 정리하고 목록을 갱신한다."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="그림·GIF 또는 jpg 프레임 폴더를 저장하고 목록을 갱신한다")
    p_add.add_argument("input", type=Path, help="입력 파일(PNG/JPG/GIF) 또는 jpg 프레임 폴더")
    p_add.add_argument("--name", required=True, help="저장할 짧은 영문 소문자 이름 (예: flip_roll)")
    p_add.add_argument("--caption", required=True, help="목록에 적을 한국어 설명")
    p_add.add_argument("--source", default=None, help="어떤 실행인지 (예: flow_line 기본 더미)")
    p_add.add_argument("--still", action="store_true", help="GIF의 가운데 장면을 images/<이름>_still로도 저장")
    p_add.add_argument("--root", type=Path, default=HERE, help=argparse.SUPPRESS)

    p_cand = sub.add_parser("candidates", help="out 폴더 안의 저장 후보를 크기와 함께 나열한다")
    p_cand.add_argument("out_dir", nargs="?", type=Path, default=DEFAULT_OUT, help="탐색할 out 폴더 (기본: sim_isaac/out)")
    p_cand.add_argument("--root", type=Path, default=HERE, help=argparse.SUPPRESS)

    sub.add_parser("selftest", help="임시 폴더에서 크기 제한과 목록 갱신을 자체 시험한다")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "add":
            res = add_item(
                src=args.input,
                name=args.name,
                caption=args.caption,
                source=args.source,
                still=args.still,
                root=args.root,
            )
            tag = "덮어씀" if res["overwritten"] else "저장함"
            print(f"[{tag}] {display_path(res['path'])} ({format_size(res['size'])}) — {res['note']}")
            if res["still"] is not None:
                s = res["still"]
                stag = "덮어씀" if s["overwritten"] else "저장함"
                print(f"[{stag}] {display_path(s['path'])} ({format_size(s['size'])}) — {s['note']}")
            return 0
        if args.cmd == "candidates":
            print_candidates(args.out_dir, root=args.root)
            return 0
        if args.cmd == "selftest":
            run_selftest()
            return 0
    except BrokenPipeError:
        return 0
    except Exception as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
