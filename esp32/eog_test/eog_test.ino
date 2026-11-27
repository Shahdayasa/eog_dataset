// Standalone BioAmp EXG Pill test: no WiFi, no server.
// Wiring: BioAmp VCC -> 3V3, GND -> GND, OUT -> GPIO34.
// Open Serial Monitor at 115200. One line per second:
//   mean   : DC level, ~1600 mV when the BioAmp is powered and connected
//   p2p    : peak-to-peak of the raw signal
//   hum    : 50 Hz noise (raw minus its 20 ms moving average)
//   slow   : slow signal = eye movement / blinks (the 20 ms moving average)
// For Serial Plotter instead, set PLOT to true (shows raw and the hum-free signal).

#include <Arduino.h>

const int ADC_PIN = 34;
const bool PLOT = false;

const int N = 1000;          // 1 s at 1000 Hz
const int MA = 20;           // 20 samples = one 50 Hz period -> averages the hum away
uint16_t buf[N];

void setup() {
  Serial.begin(115200);
  delay(1000);
  analogReadResolution(12);
  analogSetPinAttenuation(ADC_PIN, ADC_11db);
  Serial.println("\nBioAmp test started (no WiFi)");
}

void loop() {
  uint32_t t = micros();
  for (int i = 0; i < N; i++) {
    while (micros() - t < 1000) {}
    t += 1000;
    buf[i] = analogReadMilliVolts(ADC_PIN);
  }

  double mean = 0; int lo = 4095, hi = 0, clip = 0;
  for (int i = 0; i < N; i++) {
    mean += buf[i]; lo = min(lo, (int)buf[i]); hi = max(hi, (int)buf[i]);
    if (buf[i] <= 150 || buf[i] >= 3100) clip++;
  }
  mean /= N;

  // moving average over one 50 Hz period
  double humSq = 0, slowMin = 1e9, slowMax = -1e9; long sum = 0; int n = 0;
  for (int i = 0; i < N; i++) {
    sum += buf[i];
    if (i >= MA) sum -= buf[i - MA];
    if (i >= MA - 1) {
      double ma = sum / (double)MA;
      double h = buf[i - MA / 2] - ma;
      humSq += h * h; n++;
      slowMin = min(slowMin, ma); slowMax = max(slowMax, ma);
      if (PLOT && i % 4 == 0) Serial.printf("raw:%d clean:%.0f\n", buf[i - MA / 2], ma);
    }
  }
  if (PLOT) return;
  double hum = sqrt(humSq / n);

  const char *verdict;
  if (hi - lo < 5)            verdict = "FLAT: no signal from BioAmp (check VCC->3V3, GND, OUT->GPIO34)";
  else if (clip > N / 20)     verdict = "CLIPPING: input floating or electrode off";
  else if (hum > 100)         verdict = "HIGH HUM: an input is not connected (cable/plug/electrode)";
  else if (hum > 30)          verdict = "some hum: press electrodes, check reference";
  else                        verdict = "OK";

  Serial.printf("mean %4.0f mV | p2p %4d | hum %5.1f mV | slow %4.0f mV | clip %3d%% | %s\n",
                mean, hi - lo, hum, slowMax - slowMin, clip * 100 / N, verdict);
}
