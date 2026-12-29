#include <stdio.h>
#include <stdint.h>
#include "unicorn_model.h"

#ifdef _WIN32
#include <windows.h>
static double now_us(void) {
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1e6 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}
#endif

int main(void) {
    int64_t f[UNICORN_NUM_FEATURES] = { 1000000LL, 1000000LL, 1000000LL, 1000000LL, 1000000LL, 1000000LL, 1000000LL, 1000000LL, 1000000LL, 1000000LL, 1000000LL, 1000000LL, 1000000LL };
    int64_t scores[UNICORN_NUM_CLASSES];
    volatile int sink = 0;
    const int ITERS = 100000;

    /* Warmup */
    for (int i = 0; i < 1000; i++) sink += unicorn_predict_i64(f, scores);

    double t0 = now_us();
    for (int i = 0; i < ITERS; i++) {
        f[0] += (i & 1);
        sink += unicorn_predict_i64(f, scores);
    }
    double elapsed_us = now_us() - t0;
    double us_per_flow = elapsed_us / (double)ITERS;
    double kflows_sec = ((double)ITERS / (elapsed_us / 1e6)) / 1000.0;

    printf("[C Bench] %d trees | %d features | %.3f us/flow (%.1f k flows/sec) | sink=%d\n",
           UNICORN_NUM_TREES, UNICORN_NUM_FEATURES, us_per_flow, kflows_sec, sink);
    return 0;
}
