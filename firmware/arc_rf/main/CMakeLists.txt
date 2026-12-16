idf_component_register(SRCS "main.cpp" "rf_pipeline.cpp" PRIV_REQUIRES esp_adc esp_driver_gpio esp_timer)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffp-contract=off)
