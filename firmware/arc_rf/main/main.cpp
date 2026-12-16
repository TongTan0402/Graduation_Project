#include "rf_pipeline.hpp"
#include "board_config.hpp"

#include "esp_adc/adc_continuous.h"
#include "esp_attr.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "soc/soc_caps.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace {

constexpr char tag[] = "rf_trial";
constexpr uint32_t pool_overflow_bit = 1U;
constexpr uint32_t read_timeout_ms = 100;
constexpr std::size_t frame_samples = 100;
constexpr std::size_t frame_bytes = frame_samples * sizeof(adc_digi_output_data_t);
constexpr std::size_t pool_bytes = 32 * frame_bytes;
constexpr adc_unit_t current_unit = ADC_UNIT_1;
RfPipeline pipeline;

static_assert(SOC_ADC_DIGI_RESULT_BYTES == sizeof(adc_digi_output_data_t));
static_assert(board::sample_rate_hz >= SOC_ADC_SAMPLE_FREQ_THRES_LOW);
static_assert(board::sample_rate_hz <= SOC_ADC_SAMPLE_FREQ_THRES_HIGH);
static_assert(board::sample_rate_hz == 10000);

void set_led(bool on) {
    gpio_set_level(board::warning_led, on == board::led_active_high);
}

bool IRAM_ATTR on_pool_overflow(adc_continuous_handle_t, const adc_continuous_evt_data_t*, void* context) {
    BaseType_t task_woken = pdFALSE;
    xTaskNotifyFromISR(static_cast<TaskHandle_t>(context), pool_overflow_bit, eSetBits, &task_woken);
    return task_woken == pdTRUE;
}

bool pool_overflowed() {
    uint32_t bits = 0;
    return xTaskNotifyWait(0, pool_overflow_bit, &bits, 0) == pdTRUE && (bits & pool_overflow_bit);
}

adc_continuous_handle_t init_adc(adc_channel_t& channel) {
    adc_unit_t unit{};
    ESP_ERROR_CHECK(adc_continuous_io_to_channel(board::current_input, &unit, &channel));
    if (unit != current_unit) {
        ESP_ERROR_CHECK(ESP_ERR_INVALID_ARG);
    }

    adc_continuous_handle_cfg_t handle_config{};
    handle_config.max_store_buf_size = pool_bytes;
    handle_config.conv_frame_size = frame_bytes;
    adc_continuous_handle_t handle{};
    ESP_ERROR_CHECK(adc_continuous_new_handle(&handle_config, &handle));

    adc_digi_pattern_config_t pattern{};
    pattern.atten = board::adc_attenuation;
    pattern.channel = channel;
    pattern.unit = unit;
    pattern.bit_width = ADC_BITWIDTH_12;

    adc_continuous_config_t config{};
    config.sample_freq_hz = board::sample_rate_hz;
    config.conv_mode = ADC_CONV_SINGLE_UNIT_1;
    config.format = ADC_DIGI_OUTPUT_FORMAT_TYPE2;
    config.pattern_num = 1;
    config.adc_pattern = &pattern;
    ESP_ERROR_CHECK(adc_continuous_config(handle, &config));

    adc_continuous_evt_cbs_t callbacks{};
    callbacks.on_pool_ovf = on_pool_overflow;
    ESP_ERROR_CHECK(adc_continuous_register_event_callbacks(handle, &callbacks, xTaskGetCurrentTaskHandle()));
    return handle;
}

const char* process_adc(adc_continuous_handle_t adc, adc_channel_t channel) {
    std::array<adc_digi_output_data_t, frame_samples> frame{};
    uint32_t max_frame_us = 0;
    for (;;) {
        uint32_t bytes_read = 0;
        const auto status = adc_continuous_read(
            adc, reinterpret_cast<uint8_t*>(frame.data()), frame_bytes, &bytes_read, read_timeout_ms);
        if (pool_overflowed()) return "ADC pool overflow";
        if (status != ESP_OK) return esp_err_to_name(status);
        if (bytes_read == 0 || bytes_read > frame_bytes || bytes_read % sizeof(frame[0]) != 0) {
            return "invalid ADC frame length";
        }

        const int64_t start = esp_timer_get_time();
        RfPipeline::Decision decision{};
        bool evaluated = false;
        for (std::size_t i = 0; i < bytes_read / sizeof(frame[0]); ++i) {
            const auto& data = frame[i].type2;
            if (data.unit != current_unit || data.channel != channel) return "unexpected ADC channel";
            if (pipeline.push(data.data, decision)) evaluated = true;
        }
        const auto usec = uint32_t(esp_timer_get_time() - start);
        if (usec > max_frame_us) max_frame_us = usec;
        if (pool_overflowed()) return "ADC pool overflow during inference";
        if (evaluated) {
            const bool arc = decision.average > RfPipeline::threshold;
            set_led(arc);
            ESP_LOGI(tag, "avg=%.6f threshold=%.2f min=%.6f max=%.6f windows=%u led=%u active=%s max_frame_us=%lu",
                     decision.average, RfPipeline::threshold, decision.minimum, decision.maximum, decision.windows,
                     unsigned(arc), board::led_active_high ? "HIGH" : "LOW",
                     static_cast<unsigned long>(max_frame_us));
            max_frame_us = 0;
        }
    }
}

}  // namespace

extern "C" void app_main() {
    set_led(false);
    gpio_config_t led_config{};
    led_config.pin_bit_mask = 1ULL << board::warning_led;
    led_config.mode = GPIO_MODE_OUTPUT;
    ESP_ERROR_CHECK(gpio_config(&led_config));
    set_led(false);

    adc_channel_t channel{};
    const auto adc = init_adc(channel);
    ESP_LOGI(tag, "RF 80 trees: ADC GPIO%d at %u Hz, LED GPIO%d (active %s)",
             board::current_input, board::sample_rate_hz, board::warning_led,
             board::led_active_high ? "HIGH" : "LOW");

    for (;;) {
        pipeline.reset();
        pool_overflowed();
        ESP_ERROR_CHECK(adc_continuous_start(adc));
        const char* reason = process_adc(adc, channel);
        set_led(false);
        ESP_ERROR_CHECK(adc_continuous_stop(adc));
        ESP_ERROR_CHECK(adc_continuous_flush_pool(adc));
        ESP_LOGW(tag, "Restarting acquisition: %s", reason);
        vTaskDelay(pdMS_TO_TICKS(100));
    }
}
