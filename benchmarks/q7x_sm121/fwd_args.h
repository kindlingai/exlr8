#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct FwdArgs {
    const float*    X;
    int32_t         n_tiles;
    int32_t         mode;
    int32_t         offset;
    int32_t         bp_t0;
    int32_t         t_start;
    int32_t         t_end;
    const int32_t*  init_p;
    const float*    cb;
    uint8_t*        bp;
    uint64_t*       best;
    float*          costs;
    uint32_t*       barrier;
} FwdArgs;
static_assert(sizeof(FwdArgs) == 0x50, "FwdArgs must be exactly 80 bytes");
static_assert(offsetof(FwdArgs, X)       == 0x00, "offset X");
static_assert(offsetof(FwdArgs, n_tiles) == 0x08, "offset n_tiles");
static_assert(offsetof(FwdArgs, mode)    == 0x0c, "offset mode");
static_assert(offsetof(FwdArgs, offset)  == 0x10, "offset offset");
static_assert(offsetof(FwdArgs, bp_t0)   == 0x14, "offset bp_t0");
static_assert(offsetof(FwdArgs, t_start) == 0x18, "offset t_start");
static_assert(offsetof(FwdArgs, t_end)   == 0x1c, "offset t_end");
static_assert(offsetof(FwdArgs, init_p)  == 0x20, "offset init_p");
static_assert(offsetof(FwdArgs, cb)      == 0x28, "offset cb");
static_assert(offsetof(FwdArgs, bp)      == 0x30, "offset bp");
static_assert(offsetof(FwdArgs, best)    == 0x38, "offset best");
static_assert(offsetof(FwdArgs, costs)   == 0x40, "offset costs");
static_assert(offsetof(FwdArgs, barrier) == 0x48, "offset barrier");
