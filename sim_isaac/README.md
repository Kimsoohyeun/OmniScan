# Isaac Sim 스캔 셀: 실행 안내

겹쳐 들어오는 박스를 Arm 1이 줄 세우고, Arm 2가 바코드를 찾아 판정하고, 처음 보는 상품을 등록하는 흐름을 Isaac Sim에서 처음부터 끝까지 돌리는 코드입니다. 두 팔은 5축 SO-101입니다. 2026-12-22 기준입니다.

[![위에서 본 셀 배치. 누르면 설명 페이지가 열립니다](images/cell_layout_top.png)](https://claude.ai/artifact/KXmLYEG24hu8Ev1rx63WtP)

- **셀이 어떻게 움직이는지:** [웹 페이지](https://claude.ai/artifact/KXmLYEG24hu8Ev1rx63WtP) 또는 [스캔 셀 구조](docs/셀_구조.md)
- **더미가 들어와서 나갈 때까지 (처음 보는 사람용):** [전체 과정](docs/전체_과정.md)
- **어디까지 했는지:** [진행 상황](docs/README.md)
- **왜 이렇게 정했는지:** [결정 기록](docs/결정_기록.md)
- **배치 치수, 카메라 계산, 부품별 시험 결과:** [셀 상세 기록](docs/셀_상세_기록.md)

수치는 모두 시뮬레이션 결과이며 실제 장비의 성능이 아닙니다.

## 설정 파일

작업 셀은 YAML로 정합니다. `base`로 다른 설정 위에 바뀐 항목만 덮어씁니다.

| 파일 | 쓰는 때 | 들어 있는 것 |
| --- | --- | --- |
| `workcell_line.yaml` | 기본 | 벨트 450×150mm, 두 팔 나란히, 카메라 5대, 푸셔 판. 더미 20개 결과가 이 설정 |
| `workcell_real_setup.yaml` | 실물 치수 | 벨트 455×85mm와 옆 턱·가이드, 받침, 트레이, 카메라를 출력 부품 치수에 맞춤. 푸셔 없음. 두 손가락 밀기, 짧은 박스 끝면 집기, 벨트로 떼어 내기, 막히면 줄 선 박스 먼저 처리 |
| `workcell_stage2_fast.yaml` | Arm 2 단축 | 검사 카메라에 보인 뒤 내려놓지 않고 든 채로 판정, 상품별 취급 카드, 흑백 손목 카메라 |
| `workcell.yaml` | 초기 배치 | 두 팔이 트레이를 사이에 두고 마주 보는 배치. 위 설정들의 바탕 |

`workcell_real_setup.yaml`은 `cad/specs.py`의 출력 부품 치수와 어긋나면 `tests/test_real_setup.py`가 실패합니다. 턴테이블 상판과 격리 트레이의 높이는 아직 실물과 다릅니다(설정 파일 머리말).

### 실물 벨트(폭 85mm)에 더미 쌓기

`trials.py`의 `--density hand`가 사람이 쌓을 수 있는 더미(3~5개, 1~2단)를 만듭니다. 이 더미 30개를 모의 셀에서, 3개를 Isaac에서 돌려 본 결과로 정한 규칙입니다. 실물에서는 확인하지 않았습니다.

- **개수**: 3~4개로 시작하고 5개를 넘기지 않습니다. 더미 길이는 벨트 방향으로 약 200mm 안에 둡니다.
- **폭**: 상자 모서리가 벨트 가운데에서 49.5mm(고무면 밖으로 7mm)를 넘지 않게 합니다.
- **나란히 놓지 않기**: 1층 상자는 벨트 방향으로 한 줄로 놓습니다. 폭 40mm 상자 두 개가 나란하면 85mm가 차서 손가락(한쪽 20mm, 다른 쪽 30mm)이 들어갈 자리가 없습니다. 나란한 쌍이 없는 더미 12개는 밀기나 벨트 분리 없이 풀렸습니다. 1~3쌍인 17개도 사람 없이 풀렸지만 그중 8개는 밀기, 벨트 분리, 다시 시도가 필요했고, 4쌍인 1개는 상자 5개 중 2개를 사람이 치워야 했습니다.
- **층**: 2층까지, 위층은 1~2개. 위 상자가 아래 상자를 완전히 가리지 않게 합니다. Isaac에서 높이 30mm 상자 위에 40mm 상자를 얹은 것을 세워 놓은 80mm 상자 하나로 잘못 봤습니다.

## 준비

Ubuntu와 Isaac Sim 6.2(conda)에서 돌립니다. SO-101 모델은 레포에 없으므로 따로 받습니다. 처음 실행할 때 URDF를 USD로 바꿔 `out/so101/`에 저장합니다.

```bash
python sim/setup_assets.py                            # SO-101 모델 받기
export SO101_DIR=<SO-ARM100 폴더>/Simulation/SO101    # 다른 곳에 이미 받아 두었을 때만
```

분할 모델(`out/seg/model_v2.pt`)도 레포에 없습니다. 아래 "박스 분할 모델 학습"으로 만듭니다.

## 실행

레포 루트에서 실행하고, 결과는 `sim_isaac/out/` 아래에 쌓입니다. 시간은 RTX 4070 Ti SUPER 기준입니다.

**전체 흐름**

```bash
python sim_isaac/flow_line.py --no-movie                      # 기본 더미 한 번 (약 20분)
python sim_isaac/flow_line.py                                 # 영상(GIF)까지 (약 30분)
python sim_isaac/flow_line.py --only pile2 --no-movie         # 박스 하나로 Arm 2 동작만 (약 5~8분)
python sim_isaac/flow_line.py --config workcell_stage2_fast.yaml --no-movie   # 든 채로 판정
python sim_isaac/flow_line.py --perception model --no-movie   # Arm 1이 분할 모델로 박스를 찾음
```

| 옵션 | 뜻 |
| --- | --- |
| `--perception gt\|mask\|model` | 박스 위치를 정답값 / 정답 분할+잡음 깊이 / 학습한 분할+잡음 깊이로 받음 |
| `--push-lookahead 0` | 준비 밀기(여러 수 앞 밀기)를 끔. 기본은 1 |
| `--human-remove` | 막히면 사람이 박스 하나를 치운 것으로 보고 이어 감 |
| `--stage1-only` | Arm 1의 줄 세우기까지만 |
| `--no-push` | 밀지 않고 바로 집기 (비교 실험용) |
| `--baseline` | 팔 없이 벨트로 흘려보내며 읽기 (비교 실험용) |

**모의 셀** (Isaac 없이 흐름만 확인)

물리 엔진 대신 정해진 규칙으로 상자를 옮기고, 카메라 영상은 numpy와 OpenCV로 그립니다. 흐름 코드는 그대로 씁니다. `SO101_DIR`(팔 모델)과 torch가 필요합니다.

```bash
python sim_isaac/mock_cell.py --config workcell_stage2_fast.yaml --out sim_isaac/out/mock_run --no-movie --human-remove
```

`flow_line.py`의 옵션을 그대로 받고, `log.jsonl`과 `summary.json`에 더해 명령 기록 `commands.json`(팔, 그리퍼, 벨트, 턴테이블, 촬영)을 남깁니다. 같은 입력이면 명령 기록도 같으므로 흐름을 고치기 전과 후를 비교할 수 있습니다.

설정에 `mock_faults`를 넣으면 정한 상자의 정한 번째 동작에서 실패를 일으킵니다. 일어나지 않은 실패는 끝날 때 기록에 남습니다.

```yaml
mock_faults:
- {kind: 함께 들림, name: pile0, occurrence: 1, other: pile1}   # pile0을 처음 집을 때 pile1도 같이 든다
- {kind: 빈 영상, name: wrist, occurrence: 10}                  # 손목 카메라의 열 번째 촬영이 까맣다
```

종류는 `놓침`(집지 못함), `운반 중 놓침`, `함께 들림`, `다른 상자를 집음`, `놓은 자리 어긋남`(y로 22mm), `벨트가 덜 감`(속도 12%), `굴림 실패`, `빈 영상`입니다.

- 확인할 수 있는 것: 흐름이 끝까지 도는지, 판단과 명령의 순서, 실패를 알아채고 처리하는지, 어느 카메라에 무엇이 보이는지.
- 확인할 수 없는 것: 집기·굴리기 성공률, 미끄러짐, 충돌, 걸리는 시간, 바코드 인식률. 모의 셀의 결과를 Isaac이나 실물의 성능으로 쓰지 않습니다.
- 단순하게 둔 것: 팔은 명령한 각도에 그대로 가고 아무것에도 막히지 않습니다. 상자는 손안에서 밀리지 않고, 놓으면 가까운 면으로 바로 눕습니다. 밀린 상자가 이웃 상자를 다시 밀지 않고, 속 물건의 쏠림이 없습니다. 영상에는 그림자, 잡음, 번짐이 없습니다.

**여러 더미 반복**

```bash
python sim_isaac/trials.py run --seeds 0-19 --jobs 3                      # 무작위 더미 20개 (약 2시간 20분)
python sim_isaac/trials.py report --seeds 0-19                            # 결과 표
python sim_isaac/trials.py run --density mid --condition direct --stage1-only --seeds 100-119 --jobs 2   # KPI 실험
```

**실물과 비교할 준비** (자세한 설명은 [SIM_TO_REAL.md](SIM_TO_REAL.md))

```bash
python sim_isaac/sim2real.py basic --workcell sim_isaac/workcell_real_setup.yaml --prepare-only   # 실측 설정과 비교표 만들기
python sim_isaac/replay_rgbd.py --help                                    # 저장한 RGB-D로 Arm 1 판단만 다시 하기 (팔을 움직이지 않음)
```

**박스 분할 모델 학습**

```bash
python sim_isaac/perception_data.py --samples 1500 --seed 1   # 학습 영상 만들기 (장면당 약 3초)
python sim_isaac/seg_train.py --epochs 8 --batch 2            # Mask R-CNN 미세 조정 (약 70분)
python sim_isaac/perception.py --model --val-only             # 위치·방향·층·종류 오차 재기
```

**신상품 자동 라벨과 재학습** (저장한 턴테이블 사진 사용)

```bash
python -m sim_isaac.vision.primary_labels --root sim_isaac/out --output "$WORK/labels"      # Grounding DINO + SAM 2 라벨
python -m sim_isaac.vision.head_train --root sim_isaac/out --labels "$WORK/labels" --cache "$CACHE" --output "$WORK/v1"
python -m sim_isaac.vision.deploy --root "$WORK/deploy" initialize "$WORK/v1"               # 첫 모델 등록
python -m sim_isaac.vision.deploy --root "$WORK/deploy" promote "$WORK/v2"                  # 평가를 통과해야 교체
```

상품을 더할 때는 `head_train --base <지금 모델>`로 이어서 학습합니다. `$WORK`와 `$CACHE`는 원하는 작업 폴더로 바꿉니다.

**실물 부품과 시험 박스:** [CAD·발주 파일 만들기](cad/README.md), [A3 시험 박스 전개도](docs/실물/boxes/README.md)

## 시험

Isaac Sim 없이 돌아갑니다. PR을 올리면 같은 시험이 자동으로 돌아갑니다.

```bash
python -m pip install -r sim_isaac/requirements-ci.txt
python sim_isaac/tests/run_parallel.py         # 단위 시험. 파일마다 나눠 동시에 돌린다
python sim_isaac/cell_logic.py                  # 밀기·집기 판단 자체 시험
python sim_isaac/trials.py selftest-density     # 더미 생성 자체 시험
```

## 코드 구성

| 하는 일 | 파일 |
| --- | --- |
| 전체 흐름 | `flow_line.py` (지금 배치), `flow.py` (초기 트레이 배치, 공통 부품) |
| Arm 1 판단 | `stage1_plan.py` (무엇을 집고 밀지), `belt_split.py` (벨트로 떼어 내기), `hand_clear.py` (손이 옆 박스에 닿는지), `place_path.py` (옮기는 길), `stand_motion.py` (두 팔이 받침을 피하는지) |
| Arm 2 판단 | `stage2_logic.py` (볼 면의 순서, 든 채로 판정), `prescan.py` (고정 카메라로 먼저 읽기. 거울이 필요해 쓰지 않음), `handling.py` (취급 카드), `surface_check.py` (파손) |
| 공통 규칙 | `cell_logic.py` (집기·판정 규칙), `config.py` (설정 읽기) |
| 박스 찾기 | `perception.py`, `perception_data.py`, `seg_train.py`, `lift_rgbd.py` (측면 RGB-D로 이중 들림 확인) |
| 신상품 학습 | `vision/` — `primary_labels.py` (자동 라벨), `head_train.py` (재학습), `unknown.py` (미등록 거르기), `deploy.py` (교체), `jetson_trt.py` (Jetson 변환, 2027-01-02부터 쓰지 않음) |
| 팔 | `so101.py` (역기구학), `arms.py` (Isaac에서 움직이기), `so101_io.py` (실물 연결, 위치 읽기만) |
| 셀 연결 | `cell_port.py` (흐름이 셀에 바라는 약속), `arm_motion.py` (팔 목표 만들기), `isaac_cell.py` (Isaac), `mock_cell.py`·`mock_render.py` (모의 셀) |
| 장면과 박스 | `workcell_scene.py`, `box_model.py`, `incline.py` (벨트 경사) |
| 반복 실험 | `trials.py`, `trial_batch.py`, `sensitivity.py` |
| 실물 전환 | `sim2real.py`, `replay_rgbd.py`, `calibration.py`, `real_box_dielines.py`, `cad/` |
| 부분 시험 | `arm_test.py`, `layout_check.py`, `camera_check.py`, `scan_test.py`, `box_motion_test.py`, `calibration_study.py`, `depth_stress.py` |
| 효과가 없어 꺼 둔 것 | `push_learn.py`, `push_scorer.py` (학습한 밀기 점수, `--push-model`) |
| 그림 정리 | `portfolio.py` (`images/`, `gifs/`로 옮기고 목록 갱신) |

판단 코드는 numpy만 쓰고 Isaac에 묶이지 않습니다. 같은 코드를 실물에서도 씁니다.

## 가정과 확인하지 못한 것

- 위 RGB-D 인지는 Arm 1 계획에만 붙어 있습니다. Arm 2가 쓰는 박스 자세와 어느 면이 위인지는 시뮬레이션 정답값입니다.
- 두 팔은 차례로 움직입니다. 동시에 움직일 때의 충돌은 보지 않았습니다.
- 렌더 영상에는 잡음, 흐림, 움직임 번짐이 없어 실물보다 바코드가 잘 읽힙니다. 스캔 지점에는 그림자가 지지 않는다고 가정했습니다.
- 관절 강성, 토크 제한, 패드와 벨트의 마찰은 실물에서 재지 않은 값입니다.
- 굴리기는 속 물건을 고정한 박스로 돌렸습니다. 박스의 입체 찌그러짐과 말랑한 물건은 없습니다.
- 셀이 도는 중의 자동 라벨은 빈 턴테이블과의 색 차이를 씁니다. SAM 2 라벨과 미등록 거르기는 저장한 사진으로만 확인했습니다.

더 자세한 가정은 [셀 상세 기록](docs/셀_상세_기록.md#가정과-확인하지-못한-것)에 있습니다.
