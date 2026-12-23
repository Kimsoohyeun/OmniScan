// OmniScan 컨베이어 벨트 + 턴테이블 통합 시리얼 제어 펌웨어
//
// 특징:
// - 한 줄 텍스트 명령(줄바꿈 '\n' 종료), 시리얼 모니터 수동 입력 가능
// - 모든 요청·응답에 시퀀스 번호와 CRC-8 검사합(*HH) 적용
// - delay() 없는 비차단(non-blocking) loop: 턴테이블 회전 중에도 벨트 정지 즉시 처리
// - 안전: 부팅 시 전체 정지, 1초(기본) 무응답 시 벨트 자동 정지(워치독),
//         홈 찾기 1바퀴 초과 시 실패 종료, 벨트 출발·정지 가감속 구간 적용

#include <Arduino.h>
#include <stdlib.h>
#include <string.h>

#ifdef OMNISCAN_USE_EXAMPLE_CONFIG
#include "config.example.h"
#else
#include "config.h"
#endif

static const char* const FW_ID = "OMNISCAN_MOTION";
static const char* const FW_VER = "0.2.0";
static const uint8_t PROTO_VER = 2;

static const size_t LINE_BUF_SIZE = 96;
static const long TREL_MAX_ABS_STEPS = 200000L;

// 28BYJ-48 + ULN2003 8상 하프스텝 시퀀스 (IN1, IN2, IN3, IN4)
static const uint8_t TT_HALF_STEP[8][4] = {
  {1, 0, 0, 0},
  {1, 1, 0, 0},
  {0, 1, 0, 0},
  {0, 1, 1, 0},
  {0, 0, 1, 0},
  {0, 0, 1, 1},
  {0, 0, 0, 1},
  {1, 0, 0, 1},
};

enum TurntableState : uint8_t {
  TT_IDLE = 0,
  TT_MOVING = 1,
  TT_HOMING = 2,
};

enum HomePhase : uint8_t {
  HOME_NONE = 0,
  HOME_CLEARING = 1,
  HOME_SEEKING = 2,
};

enum TurntableResult : uint8_t {
  TT_RES_OK = 0,
  TT_RES_BUSY = 1,
  TT_RES_ABORTED = 2,
  TT_RES_HOME_TIMEOUT = 3,
  TT_RES_HOME_STUCK = 4,
};

// 시리얼 수신 버퍼 (동적 할당 없이 고정 버퍼 사용)
static char g_lineBuf[LINE_BUF_SIZE];
static size_t g_lineLen = 0;
static bool g_lineOverflow = false;

// 벨트 상태
static int8_t g_beltTarget = 0;         // 목표 속도 (-100 ~ 100)
static int8_t g_beltCurrent = 0;        // 현재 출력 속도 (-100 ~ 100)
static uint32_t g_lastRampMs = 0;       // 마지막 가감속 갱신 시각
static uint32_t g_lastCmdMs = 0;        // 마지막 유효 명령 수신 시각
static uint32_t g_beltStartMs = 0;      // 마지막 BELT(비0) 명령 시작 시각
static bool g_wdTripped = false;        // 워치독 정지 발생 여부
static bool g_beltLimitTripped = false; // 최대 연속 구동 시간 초과 정지 여부

// 턴테이블 상태
static TurntableState g_ttState = TT_IDLE;
static HomePhase g_homePhase = HOME_NONE;
static TurntableResult g_ttResult = TT_RES_OK;
static bool g_homed = false;
static long g_ttPos = 0;             // 홈 기준 현재 스텝 위치
static long g_ttRem = 0;             // TREL 남은 스텝 수 (부호 포함)
static long g_homeStepCount = 0;     // 홈 찾기 중 이동한 스텝 수
static uint8_t g_ttPhase = 0;        // 0..7 하프스텝 위상
static uint32_t g_lastStepUs = 0;    // 마지막 스텝 시각

// ---------------------------------------------------------------------------
// CRC-8 (다항식 0x07, 초기값 0x00) — 파이썬 드라이버·테스트와 동일 규칙
// ---------------------------------------------------------------------------
static uint8_t computeCrc8(const char* data, size_t len) {
  uint8_t crc = 0;
  for (size_t i = 0; i < len; ++i) {
    crc ^= (uint8_t)data[i];
    for (uint8_t bit = 0; bit < 8; ++bit) {
      if (crc & 0x80) {
        crc = (uint8_t)((crc << 1) ^ 0x07);
      } else {
        crc = (uint8_t)(crc << 1);
      }
    }
  }
  return crc;
}

static int hexNibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}

static char hexChar(uint8_t nibble) {
  return (nibble < 10) ? (char)('0' + nibble) : (char)('A' + (nibble - 10));
}

static void sendFrame(const char* payload) {
  size_t len = strlen(payload);
  uint8_t crc = computeCrc8(payload, len);
  Serial.write(payload, len);
  Serial.write('*');
  Serial.write(hexChar((crc >> 4) & 0x0F));
  Serial.write(hexChar(crc & 0x0F));
  Serial.write('\n');
}

static void sendErr(unsigned long seq, const char* code) {
  char buf[96];
  snprintf(buf, sizeof(buf), "ERR %lu %s", seq, code);
  sendFrame(buf);
}

// ---------------------------------------------------------------------------
// 하드웨어 출력 헬퍼
// ---------------------------------------------------------------------------
static bool readHomeSensorActive() {
  // 짧은 3회 다수결로 전기적 잡음 완화
  uint8_t activeCount = 0;
  for (uint8_t i = 0; i < 3; ++i) {
    int level = digitalRead(HOME_PIN);
    bool active = HOME_ACTIVE_HIGH ? (level == HIGH) : (level == LOW);
    if (active) ++activeCount;
  }
  return activeCount >= 2;
}

static void applyBeltOutput(int8_t pct) {
  if (pct == 0) {
    analogWrite(BELT_PIN_PWM, 0);
#if BELT_DRIVE_MODE == BELT_MODE_2DIR_PWM
    digitalWrite(BELT_PIN_IN1, LOW);
    digitalWrite(BELT_PIN_IN2, LOW);
#endif
#if BELT_PIN_STBY >= 0
    digitalWrite(BELT_PIN_STBY, LOW);
#endif
    return;
  }

  bool forward = (pct > 0);
  if (BELT_INVERT_DIR) {
    forward = !forward;
  }
  int absPct = (pct > 0) ? pct : -pct;
  if (absPct > 100) absPct = 100;
  uint8_t pwm = (uint8_t)(((long)absPct * (long)BELT_PWM_MAX + 50L) / 100L);

#if BELT_PIN_STBY >= 0
  digitalWrite(BELT_PIN_STBY, HIGH);
#endif

#if BELT_DRIVE_MODE == BELT_MODE_1DIR_PWM
  digitalWrite(BELT_PIN_DIR, forward ? HIGH : LOW);
  analogWrite(BELT_PIN_PWM, pwm);
#elif BELT_DRIVE_MODE == BELT_MODE_2DIR_PWM
  digitalWrite(BELT_PIN_IN1, forward ? HIGH : LOW);
  digitalWrite(BELT_PIN_IN2, forward ? LOW : HIGH);
  analogWrite(BELT_PIN_PWM, pwm);
#endif
}

static void ttWritePhase(uint8_t phase) {
  const uint8_t* p = TT_HALF_STEP[phase & 0x07];
  digitalWrite(TT_PIN_IN1, p[0] ? HIGH : LOW);
  digitalWrite(TT_PIN_IN2, p[1] ? HIGH : LOW);
  digitalWrite(TT_PIN_IN3, p[2] ? HIGH : LOW);
  digitalWrite(TT_PIN_IN4, p[3] ? HIGH : LOW);
}

static void ttReleaseCoils() {
  digitalWrite(TT_PIN_IN1, LOW);
  digitalWrite(TT_PIN_IN2, LOW);
  digitalWrite(TT_PIN_IN3, LOW);
  digitalWrite(TT_PIN_IN4, LOW);
}

static void ttStepOnce(int8_t logicalDir) {
  int8_t hwDir = TT_INVERT_DIR ? (int8_t)(-logicalDir) : logicalDir;
  g_ttPhase = (uint8_t)((g_ttPhase + (hwDir > 0 ? 1 : 7)) & 0x07);
  ttWritePhase(g_ttPhase);
  g_ttPos += logicalDir;
}

static void stopAllImmediate(bool markAbortIfMoving) {
  g_beltTarget = 0;
  g_beltCurrent = 0;
  applyBeltOutput(0);
  g_wdTripped = false;
  g_beltLimitTripped = false;

  if (g_ttState != TT_IDLE) {
    g_ttState = TT_IDLE;
    g_homePhase = HOME_NONE;
    g_ttRem = 0;
    g_homeStepCount = 0;
    if (markAbortIfMoving) {
      g_ttResult = TT_RES_ABORTED;
    }
  }
  ttReleaseCoils();
}

static const char* ttStateStr() {
  switch (g_ttState) {
    case TT_MOVING: return "MOVING";
    case TT_HOMING: return "HOMING";
    default: return "IDLE";
  }
}

static const char* ttResultStr() {
  switch (g_ttResult) {
    case TT_RES_BUSY: return "BUSY";
    case TT_RES_ABORTED: return "ABORTED";
    case TT_RES_HOME_TIMEOUT: return "HOME_TIMEOUT";
    case TT_RES_HOME_STUCK: return "HOME_STUCK";
    default: return "OK";
  }
}

// ---------------------------------------------------------------------------
// 정수 파싱 헬퍼 (끝까지 유효한 숫자인지 엄격 검사)
// ---------------------------------------------------------------------------
static bool parseLongStrict(const char* s, long* out) {
  if (!s || *s == '\0') return false;
  char* end = nullptr;
  long val = strtol(s, &end, 10);
  if (end == s || *end != '\0') return false;
  *out = val;
  return true;
}

static bool parseULongStrict(const char* s, unsigned long* out) {
  if (!s || *s == '\0' || *s == '-' || *s == '+') return false;
  char* end = nullptr;
  unsigned long val = strtoul(s, &end, 10);
  if (end == s || *end != '\0') return false;
  *out = val;
  return true;
}

// ---------------------------------------------------------------------------
// 명령 처리
// ---------------------------------------------------------------------------
static void handleLine(char* line, size_t len) {
  // 끝쪽 CR/공백 제거
  while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == ' ' || line[len - 1] == '\t')) {
    line[--len] = '\0';
  }
  if (len == 0) return;

  // 검사합 위치('*HH') 검증
  if (len < 4 || line[len - 3] != '*') {
    sendErr(0, "BAD_FRAME");
    return;
  }
  int hi = hexNibble(line[len - 2]);
  int lo = hexNibble(line[len - 1]);
  if (hi < 0 || lo < 0) {
    sendErr(0, "BAD_CHECKSUM");
    return;
  }
  uint8_t givenCrc = (uint8_t)((hi << 4) | lo);
  size_t payloadLen = len - 3;
  line[payloadLen] = '\0';
  uint8_t calcCrc = computeCrc8(line, payloadLen);
  if (givenCrc != calcCrc) {
    sendErr(0, "BAD_CHECKSUM");
    return;
  }

  // 토큰 분리: <seq> <CMD> [ARG]
  char* tokSeq = strtok(line, " ");
  char* tokCmd = strtok(nullptr, " ");
  char* tokArg = strtok(nullptr, " ");
  char* tokExtra = strtok(nullptr, " ");

  unsigned long seq = 0;
  if (!parseULongStrict(tokSeq, &seq) || seq == 0 || !tokCmd) {
    sendErr(0, "BAD_FRAME");
    return;
  }
  if (tokExtra != nullptr) {
    sendErr(seq, "BAD_ARG");
    return;
  }

  // 유효한 프레임 수신 시 워치독 타이머 갱신
  g_lastCmdMs = millis();

  char resp[180];

  if (strcmp(tokCmd, "VER") == 0) {
    if (tokArg != nullptr) {
      sendErr(seq, "BAD_ARG");
      return;
    }
    snprintf(
      resp, sizeof(resp),
      "OK %lu VER id=%s proto=%u fw=%s steps_rev=%ld wd_ms=%lu belt_max_ms=%lu",
      seq, FW_ID, (unsigned)PROTO_VER, FW_VER,
      (long)TT_STEPS_PER_REV, (unsigned long)WATCHDOG_TIMEOUT_MS,
      (unsigned long)BELT_MAX_RUN_MS
    );
    sendFrame(resp);
    return;
  }

  if (strcmp(tokCmd, "PING") == 0) {
    if (tokArg != nullptr) {
      sendErr(seq, "BAD_ARG");
      return;
    }
    snprintf(resp, sizeof(resp), "OK %lu PONG", seq);
    sendFrame(resp);
    return;
  }

  if (strcmp(tokCmd, "STAT") == 0) {
    if (tokArg != nullptr) {
      sendErr(seq, "BAD_ARG");
      return;
    }
    snprintf(
      resp, sizeof(resp),
      "OK %lu STAT belt_cmd=%d belt_cur=%d tt_pos=%ld tt_rem=%ld tt_state=%s tt_res=%s homed=%d home_sw=%d wd=%d belt_lim=%d",
      seq,
      (int)g_beltTarget,
      (int)g_beltCurrent,
      g_ttPos,
      g_ttRem,
      ttStateStr(),
      ttResultStr(),
      g_homed ? 1 : 0,
      readHomeSensorActive() ? 1 : 0,
      g_wdTripped ? 1 : 0,
      g_beltLimitTripped ? 1 : 0
    );
    sendFrame(resp);
    return;
  }

  if (strcmp(tokCmd, "BELT") == 0) {
    long pct = 0;
    if (!parseLongStrict(tokArg, &pct) || pct < -100 || pct > 100) {
      sendErr(seq, "BAD_ARG");
      return;
    }
    g_beltTarget = (int8_t)pct;
    g_wdTripped = false;
    g_beltLimitTripped = false;
    uint32_t nowMs = millis();
    g_lastRampMs = nowMs;
    if (pct != 0) {
      g_beltStartMs = nowMs;
    }
    if (BELT_RAMP_MS == 0) {
      g_beltCurrent = g_beltTarget;
      applyBeltOutput(g_beltCurrent);
    }
    snprintf(resp, sizeof(resp), "OK %lu BELT %ld", seq, pct);
    sendFrame(resp);
    return;
  }

  if (strcmp(tokCmd, "BSTOP") == 0) {
    if (tokArg != nullptr) {
      sendErr(seq, "BAD_ARG");
      return;
    }
    g_beltTarget = 0;
    g_wdTripped = false;
    g_beltLimitTripped = false;
    g_lastRampMs = millis();
    if (BELT_RAMP_MS == 0) {
      g_beltCurrent = 0;
      applyBeltOutput(0);
    }
    snprintf(resp, sizeof(resp), "OK %lu BSTOP", seq);
    sendFrame(resp);
    return;
  }

  if (strcmp(tokCmd, "TREL") == 0) {
    long steps = 0;
    if (!parseLongStrict(tokArg, &steps) || steps < -TREL_MAX_ABS_STEPS || steps > TREL_MAX_ABS_STEPS) {
      sendErr(seq, "BAD_ARG");
      return;
    }
    if (g_ttState != TT_IDLE) {
      sendErr(seq, "TT_BUSY");
      return;
    }
    if (steps == 0) {
      g_ttResult = TT_RES_OK;
      snprintf(resp, sizeof(resp), "OK %lu TREL 0", seq);
      sendFrame(resp);
      return;
    }
    g_ttRem = steps;
    g_ttState = TT_MOVING;
    g_ttResult = TT_RES_BUSY;
    g_lastStepUs = micros() - TT_STEP_INTERVAL_US;  // 첫 스텝 즉시 시작
    snprintf(resp, sizeof(resp), "OK %lu TREL %ld", seq, steps);
    sendFrame(resp);
    return;
  }

  if (strcmp(tokCmd, "HOME") == 0) {
    if (tokArg != nullptr) {
      sendErr(seq, "BAD_ARG");
      return;
    }
    if (g_ttState != TT_IDLE) {
      sendErr(seq, "TT_BUSY");
      return;
    }
    g_homed = false;
    g_ttRem = 0;
    g_homeStepCount = 0;
    g_ttState = TT_HOMING;
    g_ttResult = TT_RES_BUSY;
    g_homePhase = readHomeSensorActive() ? HOME_CLEARING : HOME_SEEKING;
    g_lastStepUs = micros() - TT_STEP_INTERVAL_US;
    snprintf(resp, sizeof(resp), "OK %lu HOME STARTED", seq);
    sendFrame(resp);
    return;
  }

  if (strcmp(tokCmd, "STOP") == 0) {
    if (tokArg != nullptr) {
      sendErr(seq, "BAD_ARG");
      return;
    }
    stopAllImmediate(true);
    snprintf(resp, sizeof(resp), "OK %lu STOP", seq);
    sendFrame(resp);
    return;
  }

  sendErr(seq, "UNKNOWN_CMD");
}

// ---------------------------------------------------------------------------
// 비차단 주기 갱신 함수들
// ---------------------------------------------------------------------------
static void pollSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      if (g_lineOverflow) {
        g_lineOverflow = false;
        g_lineLen = 0;
        sendErr(0, "LINE_TOO_LONG");
      } else {
        g_lineBuf[g_lineLen] = '\0';
        size_t len = g_lineLen;
        g_lineLen = 0;
        handleLine(g_lineBuf, len);
      }
      // 한 줄 처리 뒤 loop로 복귀해 모터·워치독이 막히지 않게 합니다.
      return;
    }
    if (!g_lineOverflow) {
      if (g_lineLen + 1 < LINE_BUF_SIZE) {
        g_lineBuf[g_lineLen++] = c;
      } else {
        g_lineOverflow = true;
      }
    }
  }
}

static void updateWatchdog(uint32_t nowMs) {
  if ((g_beltTarget != 0 || g_beltCurrent != 0) &&
      (uint32_t)(nowMs - g_lastCmdMs) >= WATCHDOG_TIMEOUT_MS) {
    g_beltTarget = 0;
    g_beltCurrent = 0;
    applyBeltOutput(0);
    g_wdTripped = true;
  }
}

static void updateBeltLimit(uint32_t nowMs) {
  if (g_beltTarget != 0 &&
      (uint32_t)(nowMs - g_beltStartMs) >= BELT_MAX_RUN_MS) {
    g_beltTarget = 0;
    g_beltCurrent = 0;
    applyBeltOutput(0);
    g_beltLimitTripped = true;
  }
}

static void updateBeltRamp(uint32_t nowMs) {
  if (g_beltCurrent == g_beltTarget) {
    g_lastRampMs = nowMs;
    return;
  }
  if (BELT_RAMP_MS == 0) {
    g_beltCurrent = g_beltTarget;
    applyBeltOutput(g_beltCurrent);
    g_lastRampMs = nowMs;
    return;
  }

  uint32_t elapsed = (uint32_t)(nowMs - g_lastRampMs);
  uint32_t stepMs = BELT_RAMP_MS / 100UL;
  if (stepMs == 0) stepMs = 1;
  if (elapsed < stepMs) return;

  long delta = (long)(elapsed / stepMs);
  g_lastRampMs += (uint32_t)(delta * stepMs);

  if (g_beltCurrent < g_beltTarget) {
    long next = (long)g_beltCurrent + delta;
    g_beltCurrent = (next >= g_beltTarget) ? g_beltTarget : (int8_t)next;
  } else {
    long next = (long)g_beltCurrent - delta;
    g_beltCurrent = (next <= g_beltTarget) ? g_beltTarget : (int8_t)next;
  }
  applyBeltOutput(g_beltCurrent);
}

static void finishTurntable(TurntableResult result) {
  g_ttState = TT_IDLE;
  g_homePhase = HOME_NONE;
  g_ttRem = 0;
  g_homeStepCount = 0;
  g_ttResult = result;
  if (!TT_HOLD_COILS) {
    ttReleaseCoils();
  }
}

static void updateTurntable(uint32_t nowUs) {
  if (g_ttState == TT_IDLE) return;
  if ((uint32_t)(nowUs - g_lastStepUs) < TT_STEP_INTERVAL_US) return;
  g_lastStepUs = nowUs;

  if (g_ttState == TT_MOVING) {
    if (g_ttRem == 0) {
      finishTurntable(TT_RES_OK);
      return;
    }
    int8_t dir = (g_ttRem > 0) ? 1 : -1;
    ttStepOnce(dir);
    g_ttRem -= dir;
    if (g_ttRem == 0) {
      finishTurntable(TT_RES_OK);
    }
    return;
  }

  if (g_ttState == TT_HOMING) {
    bool active = readHomeSensorActive();

    if (g_homePhase == HOME_CLEARING) {
      if (!active) {
        g_homePhase = HOME_SEEKING;
        g_homeStepCount = 0;
        return;
      }
      if (g_homeStepCount >= HOME_CLEAR_MAX_STEPS) {
        finishTurntable(TT_RES_HOME_STUCK);
        return;
      }
      ttStepOnce((int8_t)HOME_DIR);
      g_homeStepCount++;
      return;
    }

    if (g_homePhase == HOME_SEEKING) {
      if (active) {
        g_ttPos = 0;
        g_homed = true;
        finishTurntable(TT_RES_OK);
        return;
      }
      if (g_homeStepCount >= HOME_MAX_STEPS) {
        g_homed = false;
        finishTurntable(TT_RES_HOME_TIMEOUT);
        return;
      }
      ttStepOnce((int8_t)HOME_DIR);
      g_homeStepCount++;
      return;
    }
  }
}

void setup() {
  // 부팅 즉시 모든 출력 핀을 정지 상태로 초기화
  pinMode(BELT_PIN_PWM, OUTPUT);
#if BELT_DRIVE_MODE == BELT_MODE_1DIR_PWM
  pinMode(BELT_PIN_DIR, OUTPUT);
  digitalWrite(BELT_PIN_DIR, LOW);
#elif BELT_DRIVE_MODE == BELT_MODE_2DIR_PWM
  pinMode(BELT_PIN_IN1, OUTPUT);
  pinMode(BELT_PIN_IN2, OUTPUT);
  digitalWrite(BELT_PIN_IN1, LOW);
  digitalWrite(BELT_PIN_IN2, LOW);
#endif
#if BELT_PIN_STBY >= 0
  pinMode(BELT_PIN_STBY, OUTPUT);
  digitalWrite(BELT_PIN_STBY, LOW);
#endif

  pinMode(TT_PIN_IN1, OUTPUT);
  pinMode(TT_PIN_IN2, OUTPUT);
  pinMode(TT_PIN_IN3, OUTPUT);
  pinMode(TT_PIN_IN4, OUTPUT);
  pinMode(HOME_PIN, HOME_PIN_MODE);

  stopAllImmediate(false);

  Serial.begin(SERIAL_BAUD);
  g_lastCmdMs = millis();
  g_lastRampMs = g_lastCmdMs;

  char bootMsg[80];
  snprintf(bootMsg, sizeof(bootMsg), "EVT BOOT %s proto=%u fw=%s", FW_ID, (unsigned)PROTO_VER, FW_VER);
  sendFrame(bootMsg);
}

void loop() {
  pollSerial();
  uint32_t nowMs = millis();
  updateWatchdog(nowMs);
  updateBeltLimit(nowMs);
  updateBeltRamp(nowMs);
  updateTurntable(micros());
}
