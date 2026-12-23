// OmniScan 벨트·턴테이블 아두이노 펌웨어 설정 파일
//
// [중요] 현재 레포에는 실물 벨트 제어 보드("4motors&9servo drive board")와
// 아두이노 모델·핀 번호가 기록되어 있지 않습니다.
// 웹에서 같은 이름("4motors&9servo drive board")의 공개 회로도를 찾았으나
// 일치하는 표준 핀 배치는 확인되지 않았습니다(미확인).
// (유사 다채널 로봇 확장 보드들은 TB6612/L298N/L293D 직접 핀, 시프트 레지스터,
//  또는 I2C PCA9685 등 구조가 제각각입니다 — 모두 미확인)
//
// 따라서 아래 핀 번호를 임의로 추측해 넣지 않았습니다.
// 실물 보드의 실크스크린이나 기존에 벨트를 돌리던 스케치에서 핀 번호를 확인한 뒤
// 아래 값을 채우고 OMNISCAN_CONFIG_READY를 1로 바꾸어 컴파일하세요.
//
// 컴파일 확인용 예시 설정은 같은 폴더의 config.example.h에 있습니다.
// (config.example.h의 핀 번호는 예시일 뿐 실물 보드 핀이 아닙니다.)

#ifndef OMNISCAN_MOTION_CONFIG_H
#define OMNISCAN_MOTION_CONFIG_H

// 미설정 핀 표시용 상수
#define PIN_UNSET (-1)

// 벨트 드라이버 구동 방식 선택지
#define BELT_MODE_1DIR_PWM 1  // 방향 핀 1개(DIR) + 속도 핀 1개(PWM)
#define BELT_MODE_2DIR_PWM 2  // 방향 핀 2개(IN1, IN2) + 속도 핀 1개(PWM)

// ---------------------------------------------------------------------------
// 0. 설정 완료 확인 (아래 핀을 모두 실물과 대조한 뒤 1로 변경)
// ---------------------------------------------------------------------------
#define OMNISCAN_CONFIG_READY 0

// ---------------------------------------------------------------------------
// 1. 시리얼 통신 및 안전 정지(워치독·최대 구동 시간)
// ---------------------------------------------------------------------------
#define SERIAL_BAUD 115200UL

// 컴퓨터에서 이 시간(ms) 동안 유효한 명령이 오지 않으면 벨트를 즉시 세웁니다.
// 기본값 1000 ms (1초). 컴퓨터가 멈췄을 때 박스가 벨트 밖으로 떨어지는 것을 막습니다.
#define WATCHDOG_TIMEOUT_MS 1000UL

// 한 번의 BELT 명령으로 계속 돌 수 있는 최대 시간(ms).
// 기본값 12000 ms (12초, 흐름의 한 번 벨트 이동 한도 10초보다 약간 여유).
// 주 프로그램이 멈춰도 백그라운드 PING이 살아 있을 때 벨트가 계속 도는 것을 막습니다.
#define BELT_MAX_RUN_MS 12000UL

// ---------------------------------------------------------------------------
// 2. 컨베이어 벨트 (DC 기어드 모터 GMP 3752 + 4motors&9servo drive board)
// ---------------------------------------------------------------------------
// 보드 구동 방식: BELT_MODE_1DIR_PWM 또는 BELT_MODE_2DIR_PWM 중 실물 보드에 맞게 선택
#define BELT_DRIVE_MODE 0  // 미확인: 1(1DIR+PWM) 또는 2(2DIR+PWM)로 변경

// PWM 출력 핀 (아두이노 하드웨어 PWM 지원 핀: UNO/Nano는 D3, D5, D6, D9, D10, D11)
#define BELT_PIN_PWM PIN_UNSET

// BELT_DRIVE_MODE == BELT_MODE_1DIR_PWM 일 때 사용
#define BELT_PIN_DIR PIN_UNSET

// BELT_DRIVE_MODE == BELT_MODE_2DIR_PWM 일 때 사용
#define BELT_PIN_IN1 PIN_UNSET
#define BELT_PIN_IN2 PIN_UNSET

// TB6612 계열처럼 STBY(활성화) 핀이 따로 있으면 핀 번호 입력, 없으면 PIN_UNSET 유지
#define BELT_PIN_STBY PIN_UNSET

// 정방향(+값)이 실제 셀 진행 방향과 반대이면 1로 변경
#define BELT_INVERT_DIR 0

// PWM 최대값 (8비트 아두이노 기본 255)
#define BELT_PWM_MAX 255

// 벨트 출발·정지 시 0% <-> 100% 가감속 구간 시간(ms).
// 박스가 급출발·급정지로 넘어지지 않도록 짧은 가속 구간을 둡니다.
// (긴급 전체 정지 STOP과 워치독 정지는 가감속 없이 즉시 0으로 차단합니다.)
#define BELT_RAMP_MS 200UL

// ---------------------------------------------------------------------------
// 3. 턴테이블 (28BYJ-48 5V 스텝 모터 + ULN2003 드라이버)
// ---------------------------------------------------------------------------
// 주의: 28BYJ-48 모터 전원은 아두이노 5V 핀이 아니라 별도 5V 2A 어댑터에서 공급하고,
// 어댑터 GND와 아두이노 GND를 반드시 공통 연결하세요.
#define TT_PIN_IN1 PIN_UNSET
#define TT_PIN_IN2 PIN_UNSET
#define TT_PIN_IN3 PIN_UNSET
#define TT_PIN_IN4 PIN_UNSET

// 회전 방향이 원하는 방향과 반대이면 1로 변경
#define TT_INVERT_DIR 0

// 한 바퀴(360도) 스텝 수 (하프스텝 8상 구동 기준)
// 28BYJ-48 공칭 4096 스텝 (일부 감속비 63.68395:1 기어박스는 약 4076 스텝 — 실물 확인 필요)
#define TT_STEPS_PER_REV 4096L

// 스텝 간격(마이크로초). 값이 클수록 천천히 돌며 토크 여유가 생깁니다.
// 2000 us = 초당 500 하프스텝 (4096 스텝 기준 1바퀴 약 8.2초, 30도 약 0.68초)
#define TT_STEP_INTERVAL_US 2000UL

// 회전이 끝난 뒤 코일 전원을 유지할지 여부
// 0: 정지 후 코일 전원 차단 (발열 방지, 기본 권장)
// 1: 정지 후 코일 전원 유지 (외력에 의한 회전 방지, 발열 주의)
#define TT_HOLD_COILS 0

// ---------------------------------------------------------------------------
// 4. 턴테이블 홈 센서 (슬롯형 포토 인터럽터 SMG-A ONE022)
// ---------------------------------------------------------------------------
#define HOME_PIN PIN_UNSET

// 입력 핀 모드: ONE022(LM393 모듈)는 보통 INPUT, 오픈컬렉터 모듈이면 INPUT_PULLUP
#define HOME_PIN_MODE INPUT

// 센서 극성: ONE022는 슬롯이 감지편에 가려지면 HIGH (1)
#define HOME_ACTIVE_HIGH 1

// 홈 찾기 회전 방향 (+1 또는 -1)
#define HOME_DIR 1

// 홈 찾기 최대 탐색 스텝 수 (한 바퀴보다 약간 더 돌아도 못 찾으면 실패 처리)
#define HOME_MAX_STEPS ((long)(TT_STEPS_PER_REV) + (long)(TT_STEPS_PER_REV) / 8L)

// 시작 시 이미 홈 센서가 가려져 있을 때 빠져나오기 위해 허용하는 최대 스텝 수 (1/4바퀴)
#define HOME_CLEAR_MAX_STEPS ((long)(TT_STEPS_PER_REV) / 4L)

// ---------------------------------------------------------------------------
// 5. 설정 검증 (값이 비어 있으면 컴파일을 막습니다)
// ---------------------------------------------------------------------------
#if !OMNISCAN_CONFIG_READY
#error "config.h의 핀 번호와 보드 구동 방식을 실물에 맞게 채운 뒤 OMNISCAN_CONFIG_READY를 1로 바꾸세요. (컴파일 확인용 예시는 config.example.h 참고)"
#endif

#if (BELT_DRIVE_MODE != BELT_MODE_1DIR_PWM) && (BELT_DRIVE_MODE != BELT_MODE_2DIR_PWM)
#error "BELT_DRIVE_MODE를 BELT_MODE_1DIR_PWM(1) 또는 BELT_MODE_2DIR_PWM(2)로 설정하세요."
#endif

#if (BELT_PIN_PWM == PIN_UNSET)
#error "BELT_PIN_PWM 핀 번호를 설정하세요."
#endif

#if (BELT_DRIVE_MODE == BELT_MODE_1DIR_PWM) && (BELT_PIN_DIR == PIN_UNSET)
#error "1DIR+PWM 모드에서는 BELT_PIN_DIR 핀 번호를 설정하세요."
#endif

#if (BELT_DRIVE_MODE == BELT_MODE_2DIR_PWM) && ((BELT_PIN_IN1 == PIN_UNSET) || (BELT_PIN_IN2 == PIN_UNSET))
#error "2DIR+PWM 모드에서는 BELT_PIN_IN1, BELT_PIN_IN2 핀 번호를 모두 설정하세요."
#endif

#if (TT_PIN_IN1 == PIN_UNSET) || (TT_PIN_IN2 == PIN_UNSET) || (TT_PIN_IN3 == PIN_UNSET) || (TT_PIN_IN4 == PIN_UNSET)
#error "턴테이블 ULN2003 핀(TT_PIN_IN1~IN4)을 모두 설정하세요."
#endif

#if (HOME_PIN == PIN_UNSET)
#error "홈 센서 핀(HOME_PIN)을 설정하세요."
#endif

#if (TT_STEPS_PER_REV <= 0)
#error "TT_STEPS_PER_REV는 양수여야 합니다."
#endif

#if (BELT_PWM_MAX <= 0) || (BELT_PWM_MAX > 255)
#error "BELT_PWM_MAX는 1~255 범위여야 합니다."
#endif

#if (BELT_MAX_RUN_MS <= 0)
#error "BELT_MAX_RUN_MS는 양수여야 합니다."
#endif

#if (HOME_DIR != 1) && (HOME_DIR != -1)
#error "HOME_DIR는 1 또는 -1이어야 합니다."
#endif

#endif  // OMNISCAN_MOTION_CONFIG_H
