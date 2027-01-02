// 벨트 모터가 아두이노의 몇 번 핀에 연결됐는지 찾는 시험 프로그램 (아두이노 UNO용)
//
// 핀 번호를 모르거나 예전 벨트 코드를 못 찾았을 때만 씁니다.
// 쓰기 전에:
//   1. 보드에서 벨트 모터만 남기고 서보, 센서, 턴테이블 선을 모두 뺍니다.
//   2. 벨트 위를 비우고 손을 뗍니다. 벨트가 0.4초씩 최고 속도로 움직입니다.
//   3. 모터 전원을 켜고, 시리얼 모니터를 115200, "새 줄"로 엽니다.
// 화면이 물으면 벨트가 어떻게 움직였는지 숫자로 답합니다.
//   0 = 안 움직임, 1 = 한쪽으로, 2 = 1과 반대쪽으로, r = 한 번 더
// 끝나면 화면에 나온 표를 통째로 복사해 둡니다.

#include <Arduino.h>
#include <Wire.h>

static const uint8_t PINS[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, A0, A1, A2, A3, A4, A5};
static const uint8_t PIN_COUNT = sizeof(PINS) / sizeof(PINS[0]);
static const unsigned long PULSE_MS = 400;
static const uint8_t NONE = 255;

static uint8_t pcaAddr = 0;  // 0이면 아두이노 핀을, 아니면 I2C 모터 칩(PCA9685)의 채널을 시험한다
static char answers[3][PIN_COUNT];
static uint8_t heldLow = NONE;

static uint8_t outputs() { return pcaAddr ? 16 : PIN_COUNT; }

static void pcaWrite(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(pcaAddr);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

static void setOutput(uint8_t i, bool high) {
  if (!pcaAddr) {
    digitalWrite(PINS[i], high ? HIGH : LOW);
    return;
  }
  Wire.beginTransmission(pcaAddr);
  Wire.write(0x06 + 4 * i);
  Wire.write(0);
  Wire.write(high ? 0x10 : 0);  // 늘 켬
  Wire.write(0);
  Wire.write(high ? 0 : 0x10);  // 늘 끔
  Wire.endTransmission();
}

static void setAll(bool high) {
  for (uint8_t i = 0; i < outputs(); ++i) setOutput(i, high);
}

static void printName(uint8_t i) {
  if (pcaAddr) {
    Serial.print(F("채널 "));
    Serial.print(i);
  } else if (PINS[i] >= A0) {
    Serial.print('A');
    Serial.print(PINS[i] - A0);
  } else {
    Serial.print('D');
    Serial.print(PINS[i]);
  }
}

static char readKey() {
  while (true) {
    if (!Serial.available()) continue;
    char c = Serial.read();
    if (c > ' ') return c;
  }
}

// 표 0: 하나만 켠다. 표 1: 하나만 끄고 나머지는 켠다. 표 2: 표 1에서 찾은 핀을 끈 채로 하나 더 끈다.
static void pulse(uint8_t table, uint8_t i) {
  if (table == 0) {
    setOutput(i, true);
  } else {
    // 켜는 차례 때문에 먼저 움직이지 않게 끌 핀은 처음부터 켜지 않는다
    for (uint8_t k = 0; k < outputs(); ++k) {
      if (k != i && !(table == 2 && k == heldLow)) setOutput(k, true);
    }
  }
  delay(PULSE_MS);
  setAll(false);
}

static char ask(uint8_t table, uint8_t i) {
  while (true) {
    Serial.print(F("  "));
    printName(i);
    Serial.print(F(" -> "));
    delay(300);
    pulse(table, i);
    Serial.print(F("움직였나요? (0/1/2/r) "));
    char c = readKey();
    Serial.println(c);
    if (c == '0' || c == '1' || c == '2') return c;
  }
}

static void runTable(uint8_t table) {
  for (uint8_t i = 0; i < outputs(); ++i) {
    answers[table][i] = (table == 2 && i == heldLow) ? '-' : ask(table, i);
  }
}

static void printTable(uint8_t table) {
  Serial.print(F("표"));
  Serial.print(table);
  Serial.print(':');
  for (uint8_t i = 0; i < outputs(); ++i) {
    Serial.print(' ');
    printName(i);
    Serial.print('=');
    Serial.print(answers[table][i]);
  }
  Serial.println();
}

static void findI2c() {
  Wire.begin();
  Wire.setWireTimeout(3000, true);
  Serial.print(F("I2C 장치:"));
  bool any = false;
  for (uint8_t a = 0x08; a < 0x78; ++a) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() != 0) continue;
    any = true;
    Serial.print(F(" 0x"));
    Serial.print(a, HEX);
    if (a >= 0x40 && a < 0x70 && !pcaAddr) pcaAddr = a;
  }
  Serial.println(any ? F("") : F(" 없음"));
}

void setup() {
  // 전원을 켜자마자 모든 핀을 꺼서 벨트가 돌지 않게 한다
  for (uint8_t i = 0; i < PIN_COUNT; ++i) {
    digitalWrite(PINS[i], LOW);
    pinMode(PINS[i], OUTPUT);
  }
  Serial.begin(115200);
  Serial.println(F("\n[벨트 핀 찾기] 모터만 연결하고 벨트 위를 비웠으면 g를 보내세요."));
  while (readKey() != 'g') {}

  findI2c();
  if (pcaAddr) {
    Serial.println(F("모터가 I2C 칩에 연결된 보드 같습니다. 칩의 채널을 시험합니다."));
    pcaWrite(0x00, 0x20);
    pcaWrite(0x01, 0x04);
    delay(5);
  } else {
    Wire.end();
    for (uint8_t i = 0; i < PIN_COUNT; ++i) pinMode(PINS[i], OUTPUT);
  }
  setAll(false);

  Serial.println(F("\n[1/3] 하나씩 켭니다."));
  runTable(0);
  Serial.println(F("\n[2/3] 하나만 끄고 나머지를 켭니다."));
  runTable(1);
  uint8_t moved = 0;
  for (uint8_t i = 0; i < outputs(); ++i) {
    if (answers[1][i] == '0') continue;
    ++moved;
    if (heldLow == NONE) heldLow = i;
  }
  // 거의 다 움직였으면 표 1로 이미 답이 나온 것이다. 몇 개만 움직였을 때만 속도 핀을 더 찾는다.
  bool third = moved > 0 && moved <= 4;
  if (third) {
    Serial.println(F("\n[3/3] 찾은 핀을 끈 채로 하나씩 더 끕니다."));
    runTable(2);
  }

  Serial.println(F("\n===== 여기부터 복사 ====="));
  Serial.print(F("칩: "));
  if (pcaAddr) {
    Serial.print(F("0x"));
    Serial.println(pcaAddr, HEX);
  } else {
    Serial.println(F("없음"));
  }
  printTable(0);
  printTable(1);
  if (third) {
    Serial.print(F("끈 채로 둔 것: "));
    printName(heldLow);
    Serial.println();
    printTable(2);
  }
  Serial.println(F("===== 여기까지 복사 ====="));
}

void loop() {}
