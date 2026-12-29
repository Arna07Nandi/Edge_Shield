#include <stdint.h>
#include <math.h>
#include "unicorn_model.h"

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT int unicorn_predict_raw(const int64_t *f, int64_t *scores_out) {
    return unicorn_predict_i64(f, scores_out);
}

EXPORT int unicorn_predict_gated(const int64_t *f, const double *thresholds, double *probs_out) {
    int64_t raw[UNICORN_NUM_CLASSES];
    int best_cls = unicorn_predict_i64(f, raw);

    double s[UNICORN_NUM_CLASSES];
    double max_s = (double)raw[0] / (double)UNICORN_FIXED_SCALE;
    for (int c = 0; c < UNICORN_NUM_CLASSES; c++) {
        s[c] = (double)raw[c] / (double)UNICORN_FIXED_SCALE;
        if (s[c] > max_s) max_s = s[c];
    }
    double sum = 0.0;
    for (int c = 0; c < UNICORN_NUM_CLASSES; c++) {
        s[c] = exp(s[c] - max_s);
        sum += s[c];
    }
    for (int c = 0; c < UNICORN_NUM_CLASSES; c++) {
        s[c] /= sum;
        if (probs_out) probs_out[c] = s[c];
    }
    if (best_cls != 0 && thresholds && s[best_cls] < thresholds[best_cls]) {
        return 0;
    }
    return best_cls;
}
