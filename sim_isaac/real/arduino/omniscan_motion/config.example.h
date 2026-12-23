// OmniScan 펌웨어 컴파일 확인용 예시 설정
//
// [주의 - 미확인 예시]
// 이 파일의 핀 번호는 Arduino UNO / Nano에서 컴파일이 되는지 확인하기 위한 예시입니다.
// 실물 "4motors&9servo drive board"의 실제 핀 번호가 아니므로(미확인),
// 그대로 실물 장비에 올리지 말고 config.h에 실측·확인한 핀 번호를 채워 사용하세요.

#ifndef OMNISCAN_MOTION_CONFIG_H
#define OMNISCAN_MOTION_CONFIG_H

#define PIN_UNSET (-1)
#define BELT_MODE_1DIR_PWM 1
#define BELT_MODE_2DIR_PWM 2

#define OMNISCAN_CONFIG_READY 1

#define SERIAL_BAUD 115200UL
#define WATCHDOG_TIMEOUT_MS 1000UL
#define BELT_MAX_RUN_MS 12000UL

// 예시: 2DIR + PWM 방식 (UNO/Nano 기준 예시 핀 — 실물 미확인)
#define BELT_DRIVE_MODE BELT_MODE_2DIR_PWM
#define BELT_PIN_PWM 5
#define BELT_PIN_DIR PIN_UNSET
#define BELT_PIN_IN1 4
#define BELT_PIN_IN2 7
#define BELT_PIN_STBY PIN_UNSET
#define BELT_INVERT_DIR 0
#define BELT_PWM_MAX 255
#define BELT_RAMP_MS 200UL

// 예시: ULN2003 4핀 (UNO/Nano 기준 예시 핀 — 실물 미확인)
#define TT_PIN_IN1 8
#define TT_PIN_IN2 9
#define TT_PIN_IN3 10
#define TT_PIN_IN4 11
#define TT_INVERT_DIR 0
#define TT_STEPS_PER_REV 4096L
#define TT_STEP_INTERVAL_US 2000UL
#define TT_HOLD_COILS 0

// 예시: ONE022 홈 센서 (UNO/Nano 기준 예시 핀 — 실물 미확인)
#define HOME_PIN 2
#define HOME_PIN_MODE INPUT
#define HOME_ACTIVE_HIGH 1
#define HOME_DIR 1
#define HOME_MAX_STEPS ((long)(TT_STEPS_PER_REV) + (long)(TT_STEPS_PER_REV) / 8L)
#define HOME_CLEAR_MAX_STEPS ((long)(TT_STEPS_PER_REV) / 4L)

#endif  // OMNISCAN_MOTION_CONFIG_H
