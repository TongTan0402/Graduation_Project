#pragma once

#include "driver/gpio.h"
#include "hal/adc_types.h"

namespace board {

// XIAO ESP32-S3 header pins D0/A0 and D1/A1.
constexpr gpio_num_t current_input = GPIO_NUM_1;
constexpr gpio_num_t warning_led = GPIO_NUM_2;
constexpr bool led_active_high = false;
constexpr adc_atten_t adc_attenuation = ADC_ATTEN_DB_12;
constexpr unsigned sample_rate_hz = 10'000;

static_assert(current_input != warning_led);

}  // namespace board
