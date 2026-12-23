# Isaac Sim 포트폴리오 GIF 목록

> 모두 Isaac Sim 시뮬레이션 렌더 영상이며 실제 장비 영상이 아니다.

| 파일 | 설명 | 출처 | 커밋 | 날짜 | 크기 |
| --- | --- | --- | --- | --- | --- |
| [line_overview.gif](line_overview.gif) | 일렬 배치 셀 전체 흐름: Arm 1이 더미를 벨트 위에 한 줄로 늘어놓고 Arm 2가 스캔 지점에서 판정 (시뮬레이션) | flow_line 기본 더미, f5e2899 | f5e2899 | 2026-12-15 | 4.75MB |
| [line_stage1_arm1.gif](line_stage1_arm1.gif) | Stage 1: Arm 1이 겹친 박스를 집고 밀어서 벨트 위에 한 줄로 늘어놓음 (시뮬레이션) | flow_line 기본 더미, f5e2899 | f5e2899 | 2026-12-15 | 3.76MB |
| [flip_roll_wet_box.gif](flip_roll_wet_box.gif) | Arm 2가 12° 경사 받침에서 박스를 굴려 바코드 면을 위로 올림 (얼룩 파손 박스, 시뮬레이션) | trials seed 10 pile2, f5e2899 | f5e2899 | 2026-12-15 | 1.90MB |
| [wrist_scan_wet_box.gif](wrist_scan_wet_box.gif) | 손목 카메라로 면마다 바코드를 읽고 등록 사진과 비교해 얼룩 파손(바뀐 자리 7.3%)을 찾음 (시뮬레이션) | trials seed 10 pile2, f5e2899 | f5e2899 | 2026-12-15 | 2.08MB |
| [turntable_12view.gif](turntable_12view.gif) | 턴테이블 고정 카메라로 12방향 촬영하는 동안 두 팔은 다음 박스를 처리 (시뮬레이션) | trials seed 10 pile2, f5e2899 | f5e2899 | 2026-12-15 | 2.50MB |
| [rgbd_perception_steps.gif](rgbd_perception_steps.gif) | 위 RGB-D 인지: Arm 1이 한 동작 할 때마다 다시 찍어 박스를 분할하고 종류·층(L0/L1)을 붙인 화면 5단계 (시뮬레이션, 학습한 분할 모델) | trials.py --perception model seed 10, 2d58402 | f5b244a+수정 | 2026-12-16 | 192KB |
| [push_lookahead_seed105.gif](push_lookahead_seed105.gif) | 높음 밀집도 seed 105: 기존 규칙은 사람 개입 후 6/7, 여러 수 앞 밀기는 준비 밀기와 이어진 밀기 후 사람 개입 없이 7/7 정렬 (시뮬레이션, 핵심 구간 발췌·배속) | flow_line.py --stage1-only --human-remove, 정답 인지 gt, --push-lookahead 0\|1, Stage 1 영상 시점 | 9a9cff8 | 2026-12-20 | 4.89MB |
| [flip_roll.gif](flip_roll.gif) | Arm 2가 뒤집기 받침에서 박스를 쥐고 자기 쪽으로 굴려 넘기자 바코드 면이 위로 올라옴 (시뮬레이션) | docs/포트폴리오/에서 이동 (PR #20) | 1b3a976 | 2026-12-14 | 2.30MB |
| [overview.gif](overview.gif) | 작업 셀 전체가 더미 5개를 처리하는 모습 (시뮬레이션) | docs/포트폴리오/에서 이동 (PR #20) | 1b3a976 | 2026-12-14 | 2.81MB |
| [stage1_line_up.gif](stage1_line_up.gif) | Arm 1이 쌓인 박스를 하나씩 집어 벨트에 한 줄로 놓는 모습 (시뮬레이션) | docs/포트폴리오/에서 이동 (PR #20) | 1b3a976 | 2026-12-14 | 2.62MB |
| [turntable_scan.gif](turntable_scan.gif) | 손목 카메라로 턴테이블 위 박스를 12방향에서 찍는 모습 (시뮬레이션) | docs/포트폴리오/에서 이동 (PR #20) | 1b3a976 | 2026-12-14 | 2.52MB |
| [wrist_search.gif](wrist_search.gif) | Arm 2 손목 카메라 시점: 윗면을 보고, 팔을 뻗어 먼 쪽 옆면을 돌아보고, 굴린 뒤 다시 봄 (시뮬레이션) | docs/포트폴리오/에서 이동 (PR #20) | 1b3a976 | 2026-12-14 | 2.18MB |
| [isaac_stage1_end_grasp.gif](isaac_stage1_end_grasp.gif) | 시뮬레이션. Arm 1이 50mm 상자의 끝면을 잡아 옆 상자의 자리를 유지한 채 벨트 가운데에 놓는다. | Isaac Sim 6.2 Stage 1 단독 시험 | 7aee354 | 2026-12-22 | 1.70MB |
| [isaac_stage1_fork_push.gif](isaac_stage1_fork_push.gif) | 시뮬레이션. Arm 1이 두 손가락을 24mm 벌려 높이 40mm 상자를 19mm 민다. | Isaac Sim 6.2 Stage 1 단독 시험 | 7aee354 | 2026-12-22 | 1.09MB |
| [isaac_stage1_belt_split.gif](isaac_stage1_belt_split.gif) | 시뮬레이션. 닫은 손끝이 한 상자를 막고 벨트가 옆 상자를 앞으로 보내 두 상자를 분리한다. | Isaac Sim 6.2 Stage 1 단독 시험 | 00c1071 | 2026-12-22 | 992KB |
| [isaac_stage2_held_exit.gif](isaac_stage2_held_exit.gif) | 시뮬레이션. Arm 2가 끝면 바코드를 검사 카메라로 읽고 든 채 판정한 상자를 벨트 하류에 바로 놓는다. | Isaac Sim 6.2 Stage 2 반복 상품 시험 | 00c1071 | 2026-12-22 | 434KB |
| [final_run_overview.gif](final_run_overview.gif) | 시뮬레이션. 최종 구성(거울 없음, 카메라 5대, 흑백 손목)으로 박스 5개를 한 번 처리한 전체 흐름. 영상을 8배 빠르게 돌렸다. 바코드는 5개 모두 읽었고 최종 판정은 2개만 맞았다. | Isaac Sim 6.2, 중간 밀집도 seed 176의 pile2를 신상품으로 바꾼 더미 | fd8a706 (녹화용 브랜치) | 2026-12-22 | 3.2MB |
| [stage1_touching_boxes_solved.gif](stage1_touching_boxes_solved.gif) | 시뮬레이션. 판정이 끝난 상자(분홍)를 벨트 밖으로 내보낸 뒤, 옆면이 맞닿은 긴 상자(파랑)를 30mm 밀어 떼어 내고 집어서 줄에 놓는다. | Isaac Sim 6.2, 중간 밀집도 seed 176의 pile2를 신상품으로 바꾼 더미 | a1aca85 | 2026-12-23 | 4.2MB |
| [stage1_leaning_pile_solved.gif](stage1_leaning_pile_solved.gif) | 시뮬레이션. Arm 1이 비스듬히 기댄 상자가 든 더미를 위와 옆부터 치우고 한 줄로 세운다. | Isaac Sim 6.2, 밤샘 반복 실행의 기댄 더미 | 이 변경 | 2026-12-23 | 4.72MB |
