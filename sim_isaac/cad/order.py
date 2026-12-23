"""업체용 발주표와 검증된 파일만 포함하는 ZIP."""

from zipfile import ZIP_DEFLATED, ZipFile

from .specs import OMITTED

ORDER_FILENAME = "업체_발주표.md"
ZIP_FILENAME = "omniscan_3d_order.zip"


def order_table(parts, finger_status):
    stls = len(parts)
    steps = sum(part.step for part in parts)
    quantity = sum(part.qty for part in parts)
    rows = [
        "# OmniScan 실물 셀 FDM 발주표", "",
        f"발주 {stls}종, 총 {quantity}개 (STL {stls}개, STEP {steps}개).",
        "치수 단위 mm. 아래 표의 수량은 파일에 대응하는 부품 전체의 출력 수량이다.",
        "STEP은 형상 확인용이다. 슬라이싱은 STL을 사용한다.",
        "파일 좌표는 설치 기준이다. 바닥면은 +Z 위, 옆면은 X축 +90°, 뒷면은 X축 −90°, 뒤집어윗면은 X축 180° 회전해 놓는다.",
        "",
        "| 번호 | STL 파일 | STEP | 재료 | 채움 | 층 높이 | 벽 | 수량 | 출력 방향 | 특이사항 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for part in parts:
        files = part.files
        step = f"`{files[1]}`" if part.step else "STL 기준"
        supports = " 필요한 개구부/돌출부의 서포트는 제거 가능한 방향에서 적용." if part.supports else ""
        rows.append(f"| {part.number} | `{files[0]}` | {step} | {part.material} | "
                    f"{part.fill}% | 0.2 mm | 3겹 이상 | {part.qty} | {part.orientation} | "
                    f"{part.notes}{supports} |")
    rows.extend(("", "## 주문 제외 및 검토", ""))
    rows.extend(f"- {number}번 {reason}" for number, reason in OMITTED.items())
    rows.extend((f"- 03번 {finger_status}", ""))
    rows.extend(("- 16번 탈착 립 3종은 요청 수량으로 출력한다. 명목 배치에서 벨트를 4.5 mm 침범하므로 장착을 보류한다.", ""))
    return "\n".join(rows)


def write_order(directory, parts, finger_status):
    names = [filename for part in parts for filename in part.files]
    if len(set(names)) != len(names):
        raise ValueError("발주 파일명 중복")
    (directory / ORDER_FILENAME).write_text(order_table(parts, finger_status), encoding="utf-8")
    with ZipFile(directory / ZIP_FILENAME, "w", ZIP_DEFLATED) as archive:
        for name in [*names, ORDER_FILENAME]:
            archive.write(directory / name, arcname=name)
