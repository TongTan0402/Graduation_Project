idf_component_register(
    SRCS "main.cpp" "../core/arc_features.cpp" "../core/arc_model.cpp" "../core/arc_replay.cpp"
    INCLUDE_DIRS "../core"
    PRIV_REQUIRES esp_adc esp_driver_gpio esp_timer
)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffp-contract=off)
