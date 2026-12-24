"""업체용 발주표, 출력 조건별 폴더와 검증된 파일만 포함하는 ZIP."""

import re
from zipfile import ZIP_DEFLATED, ZipFile

from .specs import OMITTED, PARTS

ORDER_FILENAME = "업체_발주표.md"
README_FILENAME = "먼저_읽어주세요.txt"
ZIP_FILENAME = "omniscan_3d_order.zip"
STEP_FOLDER = "STEP_형상확인용_출력안함"
MATERIAL_ORDER = ("PETG", "PLA", "TPU 95A")


def condition(part):
    """폴더를 가르는 출력 조건. 층 높이는 기본 0.2 mm와 다를 때만 이름에 적는다."""
    label = (f"{part.material.replace(' ', '')}_{part.color}_채움{part.fill}_벽{part.perimeters}겹")
    return label if part.layer_height == 0.2 else f"{label}_층높이{part.layer_height:g}mm"


def folders(parts=None):
    """조건 → 번호가 붙은 폴더 이름. 재료, 색, 채움 순서로 번호를 매긴다."""
    parts = [part for part in PARTS if part.ordered] if parts is None else parts
    first = {}
    for part in parts:
        first.setdefault(condition(part), part)
    ordered = sorted(first, key=lambda label: (MATERIAL_ORDER.index(first[label].material),
                                              first[label].color != "아무색", first[label].color,
                                              first[label].layer_height, first[label].fill))
    return {label: f"{number:02d}_{label}" for number, label in enumerate(ordered, 1)}


def part_path(directory, part, suffix):
    """발주 폴더 안에서 부품 파일의 위치. ZIP 안의 구성도 같다. 예비안은 review에 둔다."""
    name = f"{part.stem}.{suffix}"
    if not part.ordered:
        return directory / "review" / name
    if suffix == "step":
        return directory / STEP_FOLDER / name
    return directory / folders()[condition(part)] / name


def order_table(parts, finger_status):
    stls = len(parts)
    steps = sum(part.step for part in parts)
    quantity = sum(part.qty for part in parts)
    names = folders(parts)
    rows = [
        "# OmniScan 실물 셀 FDM 발주표", "",
        f"발주 {stls}종, 총 {quantity}개 (STL {stls}개, STEP {steps}개).",
        "치수 단위 mm. 아래 표의 수량은 파일에 대응하는 부품 전체의 출력 수량이다. STL은 폴더 이름의 조건으로 출력한다.",
        "STL은 출력 방향으로 놓여 있다. 회전하지 않고 그대로 출력한다. STEP은 설치 좌표의 형상 확인용이다.",
        "",
        "| 번호 | 폴더 | STL 파일 | 재료 | 색 | 채움 | 층 높이 | 벽 | 수량 | 출력 방향 | 특이사항 |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for part in parts:
        supports = " 필요한 개구부/돌출부의 서포트는 제거 가능한 방향에서 적용." if part.supports else ""
        brim = " 브림 권장." if part.small else ""
        rows.append(f"| {part.number} | `{names[condition(part)]}` | `{part.files[0]}` | {part.material} | "
                    f"{part.color} | {part.fill}% | {part.layer_height:g} mm | {part.perimeters}겹 이상 | "
                    f"{part.qty} | {part.orientation} | {(part.notes + supports + brim).strip()} |")
    rows.extend(("", "## 주문 제외 및 검토", ""))
    rows.extend(f"- {number}번 {reason}" for number, reason in OMITTED.items())
    rows.extend((f"- 03번 {finger_status}", ""))
    return "\n".join(rows)


def vendor_note(parts):
    """표를 읽지 않는 업체도 틀리지 않게 하는 한 쪽 안내."""
    lines = [
        "OmniScan 3D 출력 의뢰 - 견적 전에 먼저 읽어 주세요", "",
        "1. 폴더마다 출력 조건이 다릅니다. 폴더 이름의 재료, 색, 채움, 벽 겹수로 출력해 주세요.",
        "2. 파일 이름의 '2ea', '4ea'가 그 파일의 출력 수량입니다. 파일마다 1개씩이 아닙니다.",
        "3. STL은 출력 방향으로 놓여 있습니다. 돌리지 말고 그대로 출력해 주세요.",
        f"4. '{STEP_FOLDER}' 폴더는 출력하거나 견적에 넣지 마세요.", "",
        "[폴더별 조건과 수량]",
    ]
    for label, folder in folders(parts).items():
        group = [part for part in parts if condition(part) == label]
        part = group[0]
        lines.append(f"- {folder}")
        lines.append(f"    재료 {part.material} / 색 {part.color} / 채움 {part.fill}% / 벽 {part.perimeters}겹 이상 / "
                     f"층 {part.layer_height:g} mm / 파일 {len(group)}개 / 출력 {sum(p.qty for p in group)}개")
    lines += [
        "", f"전체: 파일 {len(parts)}개, 출력 {sum(part.qty for part in parts)}개", "",
        "[꼭 지켜 주세요]",
        "- 턴테이블 상판 2개는 모양이 같고 색이 다릅니다. 무광 검정 1개, 무광 민트 1개입니다.",
        "  민트가 없으면 무광 하늘색, 그다음 무광 연두로 바꿔 주세요. 흰색, 회색, 아이보리는 안 됩니다.",
        "- TPU 95A 패드 4개는 고무처럼 휘는 재료입니다. PLA나 PETG로 바꾸면 쓸 수 없습니다.",
        "- PETG 폴더는 PLA로 바꾸지 말아 주세요. 바꿔야 하면 먼저 연락 주세요.",
        "- 격리 트레이 3개는 서로 다른 3색으로 하나씩 출력해 주세요. 색은 자유입니다.",
        "- 턴테이블카메라 기둥은 높이 247 mm입니다. 높이 250 mm 이상 출력되는 장비가 필요합니다.",
        "- 부품별 주의 사항은 업체_발주표.md에 있습니다.", "",
    ]
    return "\n".join(lines)


def write_order(directory, parts, finger_status):
    names = [filename for part in parts for filename in part.files]
    if len(set(names)) != len(names):
        raise ValueError("발주 파일명 중복")
    if folders(parts) != {label: name for label, name in folders().items() if label in folders(parts)}:
        raise ValueError("폴더 번호가 카탈로그와 다름")
    (directory / ORDER_FILENAME).write_text(order_table(parts, finger_status), encoding="utf-8")
    # 윈도우 메모장에서도 한글과 줄바꿈이 바로 보이게 한다.
    (directory / README_FILENAME).write_text(vendor_note(parts), encoding="utf-8-sig", newline="\r\n")
    files = [part_path(directory, part, suffix) for part in parts
             for suffix in ("stl", "step") if suffix == "stl" or part.step]
    with ZipFile(directory / ZIP_FILENAME, "w", ZIP_DEFLATED) as archive:
        for path in [directory / README_FILENAME, directory / ORDER_FILENAME, *files]:
            archive.write(path, arcname=path.relative_to(directory).as_posix())


FOLDER_PATTERN = re.compile(r"\d+_(?P<material>[^_]+)_(?P<color>[^_]+)_채움(?P<fill>\d+)_벽(?P<walls>\d+)겹"
                            r"(?:_층높이(?P<layer>[\d.]+)mm)?")
FILE_PATTERN = re.compile(r"(?P<number>[^_]+)_.+_(?P<material>[^_]+)_(?P<quantity>\d+)ea_[^_]+\.stl")
NOTE_PATTERN = re.compile(r"- (?P<folder>\d+_\S+)\s+재료 (?P<material>.+?) / 색 (?P<color>\S+) / 채움 (?P<fill>\d+)% / "
                          r"벽 (?P<walls>\d+)겹 이상 / 층 (?P<layer>[\d.]+) mm / 파일 (?P<files>\d+)개 / 출력 (?P<quantity>\d+)개")


def verify_order(path, parts=None):
    """ZIP을 다시 열어 폴더 이름, 파일 이름, 발주표, 안내문의 조건과 수량을 글자 그대로 대조한다."""
    parts = [part for part in PARTS if part.ordered] if parts is None else parts
    results = []

    def check(name, passed, detail=""):
        results.append({"check": f"발주 ZIP {name}", "passed": bool(passed), "detail": detail})

    with ZipFile(path) as archive:
        check("압축 무결성", archive.testzip() is None)
        entries = archive.namelist()
        table = archive.read(ORDER_FILENAME).decode("utf-8")
        note = archive.read(README_FILENAME).decode("utf-8-sig")
    stls = {}
    for entry in entries:
        folder, _, name = entry.rpartition("/")
        if name.endswith(".stl"):
            stls[name] = folder
    rows = {}
    for line in table.splitlines():
        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        if len(cells) == 11 and cells[2].endswith(".stl"):
            rows[cells[2]] = cells
    expected = {part.files[0]: part for part in parts}
    steps = {f"{STEP_FOLDER}/{part.files[1]}" for part in parts if part.step}
    check("STL 목록", set(stls) == set(rows) == set(expected) and len(entries) == len(set(entries)))
    check("그 밖의 파일", set(entries) - {f"{folder}/{name}" for name, folder in stls.items()}
          == steps | {ORDER_FILENAME, README_FILENAME})
    found = {}
    for name, folder in stls.items():
        by_folder, by_name = FOLDER_PATTERN.fullmatch(folder), FILE_PATTERN.fullmatch(name)
        row, part = rows.get(name), expected.get(name)
        if not (by_folder and by_name and row and part):
            check(f"{name} 조건", False, "폴더나 파일 이름, 발주표를 읽을 수 없음")
            continue
        plain = part.material.replace(" ", "")
        same = {
            "재료": {by_folder["material"], by_name["material"], row[3].replace(" ", ""), plain},
            "색": {by_folder["color"], row[4], part.color},
            "채움": {int(by_folder["fill"]), int(row[5].rstrip("%")), part.fill},
            "층 높이": {float(by_folder["layer"] or 0.2), float(row[6].split()[0]), part.layer_height},
            "벽": {int(by_folder["walls"]), int(row[7].removesuffix("겹 이상")), part.perimeters},
            "수량": {int(by_name["quantity"]), int(row[8]), part.qty},
            "폴더": {folder, row[1]},
        }
        wrong = [f"{key} {sorted(map(str, values))}" for key, values in same.items() if len(values) != 1]
        check(f"{name} 조건", not wrong, ", ".join(wrong))
        group = found.setdefault(folder, [0, 0])
        group[0] += 1
        group[1] += int(by_name["quantity"])
    noted = {match["folder"]: match for match in NOTE_PATTERN.finditer(note)}
    check("안내문 폴더 목록", set(noted) == set(found))
    for folder, (files, quantity) in found.items():
        match, by_folder = noted.get(folder), FOLDER_PATTERN.fullmatch(folder)
        check(f"안내문 {folder}", match and (int(match["files"]), int(match["quantity"])) == (files, quantity)
              and match["material"].replace(" ", "") == by_folder["material"]
              and all(match[key] == by_folder[key] for key in ("color", "fill", "walls"))
              and float(match["layer"]) == float(by_folder["layer"] or 0.2))
    total = (len(stls), sum(quantity for _, quantity in found.values()))
    check("전체 수량", f"전체: 파일 {total[0]}개, 출력 {total[1]}개" in note
          and f"발주 {total[0]}종, 총 {total[1]}개" in table
          and total == (len(parts), sum(part.qty for part in parts)))
    return results
