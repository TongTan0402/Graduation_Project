#pragma once

#include <cstdint>

class ArcAlarm {
public:
    bool update(bool arc) {
        if (!arc) {
            consecutive_arc_ = 0;
        } else if (consecutive_arc_ < required_windows) {
            ++consecutive_arc_;
        }
        return active();
    }

    bool active() const { return consecutive_arc_ == required_windows; }

private:
    static constexpr uint8_t required_windows = 3;
    uint8_t consecutive_arc_ = 0;
};
