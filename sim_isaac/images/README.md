# Isaac Sim 포트폴리오 그림 목록

> Isaac Sim 시뮬레이션 이미지와 실물 시험을 준비하는 전개도 미리보기다.

| 파일 | 설명 | 출처 | 커밋 | 날짜 | 크기 |
| --- | --- | --- | --- | --- | --- |
| [cad_layout_clearance.png](cad_layout_clearance.png) | 발주 v2와 최종 배치의 전체 평면, 05·16 모서리 및 12a 높이판 | CAD 명목 배치 | 이 변경 | 2026-12-23 | 166 KB |
| [normal_spot_where.png](normal_spot_where.png) | 바닥판 전체에서 정상 상자를 놓는 자리가 어디인지 위에서 본 배치도 (설계 치수, 실물에서 잰 것 아님) | workcell_real_setup.yaml | 이 변경 | 2026-12-27 | 90 KB |
| [normal_spot_map.png](normal_spot_map.png) | 정상 상자를 내려놓는 책상 위 구역과, 상자 크기마다 고른 자리·가장 좁은 틈 (시뮬레이션 계산) | `normal_spot.py` 계산, workcell_real_setup.yaml | 이 변경 | 2026-12-24 | 110 KB |
| [flip_inside.png](flip_inside.png) | 박스를 앞뒤로 넘길 때 속 물건(공과 네모)이 쏠리는 모습 | box_motion_test.py --flip | 1fd12bf | 2026-12-11 | 464KB |
| [line_flow.png](line_flow.png) | 일렬 배치 흐름: 더미 도착, Arm 1 줄 세우기, 손목 카메라 바코드 탐색, 굴려 뒤집기, 신상품 턴테이블 촬영, 끝 | flow_line.py | 1b3a976 | 2026-12-14 | 764KB |
| [line_layout.png](line_layout.png) | 일렬 배치와 카메라 화면: 전체, 상부 카메라, 보조 카메라, Arm 2 손목 카메라 (턴테이블 카메라를 넣기 전) | workcell_scene.py --config workcell_line.yaml | 1b3a976 | 2026-12-14 | 727KB |
| [overview.png](overview.png) | 작업 셀 전체 모습 (트레이 배치) | workcell_scene.py | 1b3a976 | 2026-12-14 | 373KB |
| [stage2_bottom.png](stage2_bottom.png) | Stage 2: 든 박스의 바닥면을 검사 카메라에 보이고(왼쪽) 면을 펴서 읽음(오른쪽) | flow.py | 1b3a976 | 2026-12-14 | 462KB |
| [process_flow.png](process_flow.png) | 전체 흐름도: Stage 1 줄 세우기, Stage 2 판독과 판정, Stage 3 예외 처리, 재투입 | `run_line` 순서를 그린 개념도 | 이 변경 | 2026-12-23 | 313 KB |
| [process_cell_parts.jpg](process_cell_parts.jpg) | 스캔 셀의 팔·카메라·받침·트레이에 번호와 이름을 붙인 화면 (시뮬레이션) | 전체 공정 실행 night-2026-12-23 / flow-grd-305 | 이 변경 | 2026-12-23 | 100 KB |
| [process_pile_found.jpg](process_pile_found.jpg) | 위 카메라 원본과 박스 다섯 개를 찾아낸 결과 비교 (시뮬레이션) | 전체 공정 실행 night-2026-12-23 / flow-grd-305 | 이 변경 | 2026-12-23 | 98 KB |
| [process_lined_up_rule.png](process_lined_up_rule.png) | "줄 섰다"로 치는 기준 다섯 가지를 위에서 본 그림 | `lined_up` 기준을 그린 개념도 | 이 변경 | 2026-12-23 | 71 KB |
| [process_stage1_order.png](process_stage1_order.png) | Arm 1이 다음 동작을 고르는 순서: 집기, 밀기, 준비 밀기, 벨트로 떼어 내기, 기운 박스 집기 (시뮬레이션) | `stage1_step` 순서와 기존 GIF 장면 | 이 변경 | 2026-12-23 | 442 KB |
| [process_stage1_run.jpg](process_stage1_run.jpg) | 붙어 있는 다섯 박스를 한 줄로 만드는 아홉 장면 (시뮬레이션) | 전체 공정 실행 night-2026-12-23 / flow-grd-305 | 이 변경 | 2026-12-23 | 264 KB |
| [process_stage2_order.png](process_stage2_order.png) | Arm 2가 바코드를 찾는 순서: 윗면, 먼 쪽 옆면, 180° 돌리기, 굴리기, 검사 카메라 | `run_find_barcode` 순서를 그린 개념도 | 이 변경 | 2026-12-23 | 207 KB |
| [process_barcode_side.jpg](process_barcode_side.jpg) | 옆면의 바코드를 찾아 굴리고 여섯 면을 확인해 정상 판정한 과정 (시뮬레이션) | 전체 공정 실행 night-2026-12-23 / flow-grd-305 | 이 변경 | 2026-12-23 | 165 KB |
| [process_barcode_bottom.jpg](process_barcode_bottom.jpg) | 바닥에 깔린 바코드를 두 번 굴려 위로 올린 과정 (시뮬레이션) | 전체 공정 실행 night-2026-12-23 / flow-grd-305 | 이 변경 | 2026-12-23 | 164 KB |
| [process_damage_check.jpg](process_damage_check.jpg) | 눌린 자국을 정상 사진과 겹쳐 찾은 과정. 빨간 곳이 달라진 자리 7.5% (시뮬레이션) | 전체 공정 실행 night-2026-12-23 / flow-grd-305 | 이 변경 | 2026-12-23 | 123 KB |
| [process_turntable_views.jpg](process_turntable_views.jpg) | 처음 보는 상품을 30°씩 돌려 찍은 12장 (시뮬레이션) | 전체 공정 실행 night-2026-12-23 / flow-grd-305 | 이 변경 | 2026-12-23 | 182 KB |
| [process_end.jpg](process_end.jpg) | 실행이 끝난 뒤 다섯 박스가 간 곳 (시뮬레이션) | 전체 공정 실행 night-2026-12-23 / flow-grd-305 | 이 변경 | 2026-12-23 | 102 KB |
| [stage1_new_moves.png](stage1_new_moves.png) | 같은 막힌 장면에서 기존 계획, 끝면 집기, 벨트 분리 전후를 위에서 본 그림. 손은 충돌 모양의 윤곽 (진한 색 손끝, 옅은 색 그 위의 손가락과 턱) | 밀집도 중간 시드 176의 시뮬레이션 자세 기록과 150mm 벨트 기하 계산 (실물 결과 아님) | 이 변경 | 2026-12-22 | 130KB |
| [line_cell_overview.jpg](line_cell_overview.jpg) | 일렬 배치 셀 전체: Arm 1(노랑), Arm 2(주황), 턴테이블, 12° 경사 뒤집기 받침, 검사 카메라 받침, 짧은 손가락 | flow_line.py 기본 더미, 턱 충돌 상자 수정 코드(8cebc2c) | 84f7481+수정 | 2026-12-15 | 49KB |
| [line_lined_up_top.jpg](line_lined_up_top.jpg) | Arm 1이 더미를 벨트 위에 한 줄로 늘어놓은 뒤 위에서 본 모습 | flow_line.py 기본 더미, 8cebc2c | 84f7481+수정 | 2026-12-15 | 40KB |
| [inspect_wet_stain_found.jpg](inspect_wet_stain_found.jpg) | 검사 카메라로 본 끝면에서 얼룩 파손을 찾은 결과. 빨간 곳이 등록 사진과 다른 자리(32.4%) | trials seed 8 pile1, 8cebc2c | 84f7481+수정 | 2026-12-15 | 11KB |
| [trials_success_rate.png](trials_success_rate.png) | 무작위 더미 20개(박스 98개)에서 기대한 곳으로 간 비율: 64% → 80% → 95% → 98% → 100% (시뮬레이션, 마지막은 seed 3개만 다시 실행해 합친 값) | trials.py report, PR #21의 세 코드, 8cebc2c, 얼룩 A안 | 97173eb+수정 | 2026-12-15 | 101KB |
| [wet_stain_under_label.jpg](wet_stain_under_label.jpg) | 40×25mm 바코드 면에서 얼룩의 85%가 라벨 밑에 그려져 보이지 않던 문제 (A안으로 고치기 전 시험 박스) | box_model.py 텍스처, seed 10 pile2와 같은 상품·면 | 84f7481+수정 | 2026-12-15 | 82KB |
| [line_overview_still.png](line_overview_still.png) | 일렬 배치 셀 전체 흐름: Arm 1이 더미를 벨트 위에 한 줄로 늘어놓고 Arm 2가 스캔 지점에서 판정 (시뮬레이션) (대표 정지 화면) | flow_line 기본 더미, f5e2899 | f5e2899 | 2026-12-15 | 78KB |
| [perception_pile_overlay.jpg](perception_pile_overlay.jpg) | 상부 RGB-D 인지 결과: 2층 더미에서 Mask R-CNN 분할 마스크와 깊이 추정 윗면 사각형·종류·층을 겹쳐 표시, 초록 선은 정답 (시뮬레이션) | trials.py --perception model seed 10 step 1 | 41bfed4+수정 | 2026-12-16 | 41KB |
| [perception_unstacked_overlay.jpg](perception_unstacked_overlay.jpg) | 상부 RGB-D 인지 결과: Arm 1이 2층 박스를 내려놓은 뒤 드러난 아래 박스까지 6개 모두 분할·분류한 화면, 초록 선은 정답 (시뮬레이션) | trials.py --perception model seed 10 step 2 | 41bfed4+수정 | 2026-12-16 | 43KB |
| [rgbd_perception_modes.png](rgbd_perception_modes.png) | 상부 RGB-D 인지 세 모드(gt/mask/model) 20배치 비교: 성공률과 계획 위치 오차 | trials.py --perception gt\|mask\|model, 코드 2d58402 | 2d58402 | 2026-12-16 | 102KB |
| [push_planning_variants.png](push_planning_variants.png) | Stage 1 밀기 계획 변형 비교 (기존, 틈 줄이기, 여러 수 앞 밀기, 학습 점수 모델): 사람이 치운 박스, 더미당 밀기, 낙하 | trials.py --tag, seed 100–119, gt | bc861df, 361917b | 2026-12-20 | 75KB |
| [push_lookahead_100seeds.png](push_lookahead_100seeds.png) | Stage 1 여러 수 앞 밀기와 기존 규칙 비교 (밀집도별 사람이 치운 박스 합계와 짝 비교) | trials.py --stage1-only, seed 100–199, gt | bc861df | 2026-12-20 | 67KB |
| [push_lookahead_model_perception.png](push_lookahead_model_perception.png) | Stage 1 정답 인지와 분할 모델 인지에서 밀집도·밀기 규칙별 사람이 치운 박스 수 비교 | trials.py --stage1-only, seed 100–119, gt와 model | bc861df | 2026-12-21 | 68KB |
| [push_lookahead_seed105.jpg](push_lookahead_seed105.jpg) | 높음 seed 105: 기존 규칙은 사람을 부른 장면에서 준비 밀기와 이어진 밀기로 사람 없이 7/7 정렬 | trials.py --flow-arg=--push-lookahead, Stage 1 보조 카메라 | bc861df | 2026-12-20 | 350KB |
| [push_lookahead_seed105_sequence.jpg](push_lookahead_seed105_sequence.jpg) | 높음 밀집도 seed 105: 준비 밀기 전, 파란 박스를 20mm 민 뒤, 사람 개입 없이 7/7 정렬한 뒤의 세 장면 (시뮬레이션) | flow_line.py --stage1-only --human-remove --push-lookahead 1, 정답 인지 gt, Stage 1 보조 카메라 | 9a9cff8 | 2026-12-20 | 172KB |
| [kpi_push_vs_direct.png](kpi_push_vs_direct.png) | KPI: 밀집도별 밀고 집기 vs 바로 집기 (줄 세움, 집기 성공률, 낙하), seed 100–119 | trials.py --condition direct\|push --stage1-only, gt | 9ec3ffb | 2026-12-19 | 85KB |
| [real_box_dielines.png](real_box_dielines.png) | 실물 시험용 A3 종이 상자 전개도, 긁힌 바코드와 눌림 표시 예시 | real_box_dielines.py 기본 세트 10쪽 | c4282f2 | 2026-12-20 | 89KB |
| [guard_check_seed113.png](guard_check_seed113.png) | Isaac Sim 시뮬레이션. 높음 seed 113의 수정 전후 비교. 벨트 141mm 이동 뒤 4/7 정렬한 장면과 보호가 작동해 7/7 정렬한 장면 | `trials.py --stage1-only`, 분할 모델 인지, `--push-lookahead 1`, Stage 1 종료 시점 | `bc861df` → `0b396e7` | 2026-12-21 | 243KB |
| [same_outside_different_inside.png](same_outside_different_inside.png) | 겉이 똑같은 80×40×40mm 박스 여섯 개와 그 속. 시뮬레이션이 무작위로 뽑은 첫 6개의 무게와 무게중심 (시뮬레이션) | `box_model.sample_content`, `workcell.yaml` 기본 seed 7 | 이 변경 | 2026-12-24 | 68KB |
| [content_shift.jpg](content_shift.jpg) | 박스를 앞뒤로 넘길 때 속 물건(위: 공, 아래: 네모)이 쏠리는 모습 (시뮬레이션) | docs/포트폴리오/에서 이동 (PR #20) | 1b3a976 | 2026-12-14 | 41KB |
| [flow_steps.jpg](flow_steps.jpg) | 일렬 배치 흐름을 단계별로 찍은 사진 6장 (시뮬레이션) | docs/포트폴리오/에서 이동 (PR #20) | 1b3a976 | 2026-12-14 | 155KB |
| [layout_cameras.jpg](layout_cameras.jpg) | 작업 셀과 카메라 세 대의 화면: 전체, 상부 카메라, 보조 카메라, Arm 2 손목 카메라 (시뮬레이션) | docs/포트폴리오/에서 이동 (PR #20) | 1b3a976 | 2026-12-14 | 145KB |
| [tipping_angle.png](tipping_angle.png) | 넘어가는 각의 분포와 Arm 2가 기울일 수 있는 각(50°, 61°, 64°) (시뮬레이션) | docs/포트폴리오/에서 이동 (PR #20) | 1b3a976 | 2026-12-14 | 53KB |
| [cell_layout_top.png](cell_layout_top.png) | 위에서 본 셀 배치 개념도: Arm 1·Arm 2, 턴테이블, 격리 트레이 세 개, 12° 뒤집기 받침, 카메라 다섯 대의 자리와 보는 방향 (시뮬레이션 구성, 비율 무시. 12-22에 다시 그림. 12-23에 서로 바뀌어 있던 물건 파손·바코드 훼손 트레이 이름을 고침) | 설명 페이지 SVG를 PNG로 렌더 ([셀 구조](../docs/셀_구조.md)) | 이 PR | 2026-12-22 | 179KB |
| [backbone_dinov2_compare.png](backbone_dinov2_compare.png) | 저장 Stage 3 시뮬레이션의 외관 백본 4종 유사도 분포·마진·CPU 지연 비교 | `vision.compare_backbones`, seed 42, 평가 18 trial·216장 | 이 PR | 2026-12-21 | 176KB |
| [stage3_gdino_sam2_audit.png](stage3_gdino_sam2_audit.png) | Stage 3 시뮬레이션 780장의 차이 마스크 독립 검산 분포와 대표 오버레이 4장 | `vision.label_audit`, 저장 65 trial | 이 PR | 2026-12-21 | 466 kB |
| [real_workcell_stl_overview.png](real_workcell_stl_overview.png) | 최종 출력 부품 37종의 출력 방향 등각 모음 | cad/generate.py | 이 변경 | 2026-12-30 갱신 | 58 KB |
| [flip_stand_light.png](flip_stand_light.png) | 16번 뒤집기 받침을 가볍게 하기 전과 후(약 437 g → 256 g, STL로 어림한 값) | cad/render.py로 그린 발주 STL | 이 변경 | 2026-12-24 | 33 KB |
| [guide_mount.png](guide_mount.png) | 18번 가이드 설치 단면과 등각도, 벨트 위 +8 mm와 테이프 홈 | cad/assembly.py 명목 조립 | 이 변경 | 2026-12-22 | 121 KB |
| [turntable_plate_color.png](turntable_plate_color.png) | 턴테이블 상판 색 합성에 따른 회색 상품 자동 라벨 비교. 48장 중 실패는 검정 48장, 흰색 36장, 민트 0장 | 저장 Stage 3 시뮬레이션 사진과 SAM 2 마스크 | 이 변경 | 2026-12-22 | 1.5 MB 이하 |
| [sam2_primary_label.png](sam2_primary_label.png) | 저장한 시뮬레이션 사진에서 회색 면 누락과 그림자 혼입을 SAM 2 라벨과 비교. 회색 상품 084의 한 세션 등록 사례에서 독립 평가 19/36 → 36/36 | `vision.primary_labels`, 65세션·780장 | 이 변경 | 337 kB |
| [unknown_reject.png](unknown_reject.png) | 턴테이블 시뮬레이션 사진의 최근접 점수 분포와 등록 1~9종별 최악 미등록 수용률 | `vision.eval_unknown`, 분할 42–44, 10종·65세션, 크기 필터 끔 | 이 변경 | 2026-12-22 | 160 KiB |
| [stage2_flow_change.png](stage2_flow_change.png) | Stage 2 동작 순서 비교(기존 방식 vs one-grip + prescan)와 기존 시뮬레이션 판정 359회 기록 기반 추정 절감량. 먼저 읽기(prescan)는 거울을 설치할 수 없어 뺐다 | `stage2_logic.py`, `prescan.py`, 기존 `flow_trial_*` 62 trial 원자료 | 이 변경 | 2026-12-22 | 462 KB |
| [handling_card_gain.png](handling_card_gain.png) | 상품별 취급 카드 적용 시 바코드 면별 본 면 수 비교 (시뮬레이션 기록 재계산, 상한, 외관 오거부 1.75% 반영: 평균 3.24→1.70면, 굴림 0.84→0.63회) | 저장된 `flow_trial_*` 62회·판정 359건 로그 재계산 (`handling.py`) | 이 변경 | 2026-12-22 | 153 KB |
| [mono_damage_before_after.png](mono_damage_before_after.png) | Isaac의 찢긴 면을 컬러·흑백·변화 표시로 비교. 바뀐 자리 0.7%를 옛 기준은 정상 통과, 새 기준은 파손 판정 | 저장한 손목 영상과 등록 사진에 `surface_check.damage_score` 적용 | 이 변경 | 2026-12-22 | 197 KB |
| [stage1_two_layer_steps.jpg](stage1_two_layer_steps.jpg) | 2단 더미를 푸는 순서: 위 상자부터 내리고, 받침 상자는 위가 빈 뒤에 집는다 (시뮬레이션) | Isaac Sim 6.2, 밤샘 반복 실행의 2단 더미 장면 | 이 변경 | 2026-12-23 | 215 KB |
| [stage1_leaning_pile_steps.jpg](stage1_leaning_pile_steps.jpg) | 비스듬히 기댄 더미를 푸는 순서: 맨 위와 옆의 반듯한 상자를 먼저 치우고, 남은 기댄 상자를 집는다 (시뮬레이션) | Isaac Sim 6.2, 밤샘 반복 실행의 기댄 더미 장면 | 이 변경 | 2026-12-23 | 310 KB |
| [inspect_view_blocked.jpg](inspect_view_blocked.jpg) | 떨어진 격리 상자가 검사 카메라를 가린 화면과 사람이 치운 뒤의 화면 (시뮬레이션) | Isaac Sim 6.2, 무작위 더미 302번 | 이 변경 | 2026-12-23 | 92 KB |
| [damage_tray_marked.jpg](damage_tray_marked.jpg) | 상품 파손 트레이의 위치와, 상자 두 개가 들어가 넘친 모습 (시뮬레이션) | Isaac Sim 6.2 전체 화면에 위치 표시 | 이 변경 | 2026-12-23 | 319 KB |
| [mock_cell_vs_isaac.png](mock_cell_vs_isaac.png) | 같은 더미를 Isaac Sim과 모의 셀의 위 카메라로 본 모습. 모의 셀은 물리 없이 규칙과 그림만으로 흐름을 확인한다 (시뮬레이션) | Isaac Sim 6.2와 `mock_cell.py`, 무작위 더미 302번 | 이 변경 | 2026-12-23 | 220 KB |
| [wrist_mask_mock.jpg](wrist_mask_mock.jpg) | 손목 카메라에서 닫은 손가락이 가리는 자리를, 정답 없이 자세가 다른 사진 여러 장으로 찾은 결과. 초록은 정답과 일치, 노랑은 여유로 더 넣은 자리 (모의 셀) | `mock_cell.py` 사진과 `real/wrist_mask.py` | 이 변경 | 2026-12-23 | 109 KB |
| [unreadable_torn_box.png](unreadable_torn_box.png) | 바코드가 없는 상자의 찢긴 윗면과, 정상 사진과 달라진 자리. 넓이 0.75%로 기준 0.5%를 넘어 상품 파손으로 보냄 (시뮬레이션) | Isaac Sim 6.2, 무작위 더미 302번에서 상자 하나를 바꾼 확인 실행 | 이 변경 | 2026-12-23 | 152 KB |
| [plywood_stand_white.png](plywood_stand_white.png) | 12 mm 합판 흰 팔 받침을 벌려 놓은 조립 그림. 조각 치수, 안쪽 각재, 꺾쇠 자리 | `cad/plywood_drawings.py` | 이 변경 | 2026-12-24 | 192 KB |
| [plywood_stand_black.png](plywood_stand_black.png) | 12 mm 합판 검은 팔 받침을 벌려 놓은 조립 그림. 조각 치수, 안쪽 각재, 꺾쇠 자리 | `cad/plywood_drawings.py` | 이 변경 | 2026-12-24 | 176 KB |
| [real_size_cell_top.png](real_size_cell_top.png) | 실물 설계 치수로 맞춘 셀을 위에서 본 장면. 폭 85mm 벨트, 옆 가이드, 평평한 부분이 있는 뒤집기 받침, 트레이 세 개 (시뮬레이션, 턴테이블과 트레이 높이는 실물과 다름) | Isaac Sim 6.2, `workcell_real_setup.yaml`, 손으로 쌓는 방식의 더미 seed 1 | 이 변경 | 2026-12-24 | 772 KB |
| [real_size_cell_steps.jpg](real_size_cell_steps.jpg) | 폭 85mm 벨트에서 상자를 처리하는 네 장면: 위 상자 집기, 받침에서 굴리기, 턴테이블 촬영, 검사 카메라에 아랫면 보이기 (시뮬레이션) | Isaac Sim 6.2, `workcell_real_setup.yaml`, 손으로 쌓는 방식의 더미 seed 1 | 이 변경 | 2026-12-24 | 278 KB |
| [printed_parts_map.png](printed_parts_map.png) | 실물 스캔 셀에서 3D 출력 부품(37종 60개, 발주 번호 표시)과 12 mm 합판 직접 제작(바닥판·두 팔 받침), 보유·구매품의 위치 및 턴테이블 분해도 | `cad/printed_map.py` | 이 변경 | 2026-12-30 갱신 | 680 KB |
| [p1s_support_map.png](p1s_support_map.png) | P1S로 뽑을 때 서포트가 붙는 곳(빨강). Bambu Studio로 자른 경로를 그린 것이며 실제 출력 사진이 아니다 | Bambu Studio 2.9.2 | 이 변경 | 2026-12-30 갱신 | 1.1 MB |
| [camera_frame_wood.png](camera_frame_wood.png) | 위 카메라를 벨트 위 600 mm에 다는 나무 틀의 설계 그림 (치수 도면, 실물 사진 아님) | matplotlib 도면 | 이 변경 | 2026-12-30 | 57 KB |
| [stand_grasp_map.png](stand_grasp_map.png) | 흰 팔 합판 받침을 5 mm 넘게 피하면서 벨트 위 상자를 집을 수 있는 비율. 받침 쪽 가장자리에서만 줄어든다 (시뮬레이션 계산) | 격자 계산 13,608가지, `workcell_real_setup.yaml` | 이 변경 | 2026-12-27 | 134 KB |
| [home_sensor_seat.png](home_sensor_seat.png) | 15번 ONE022 홈 센서 받침(기판·케이블타이·M4×25·나일론 너트) 등각 조립도와 13번 상판 일체 감지편 날이 광센서 홈을 지나는 X=0 단면도 (설계 모델, 실제 사진 아님 · ONE022 치수는 판매처 사진 환산) | build123d CAD 명목 조립 | 이 변경 | 2026-12-30 | 440 KB |
| [unified_bolts.png](unified_bolts.png) | 출력 부품 단일 볼트(M4×25 + M4 나일론 너트 25개, M3 제거) 통일 등각·단면도 (설계 모델, 실제 사진 아님) | build123d CAD 명목 조립 | 이 변경 | 2026-12-30 갱신 | 720 KB |
| [real_run_person_prompt.png](real_run_person_prompt.png) | 사람이 치울 상자를 빨간 테두리와 화살표로 알려 주는 화면 (실제 사진이 아니라 가짜 장치와 모의 셀로 만든 화면) | `real/person.py` | 이 변경 | 2026-12-24 | 26 KB |
