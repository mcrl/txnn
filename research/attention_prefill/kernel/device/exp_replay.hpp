#pragma once

#include "api/compute/eltwise_unary/exp.h"

#if !defined(DISABLE_SFPLOADMACRO) && (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)) && \
    (defined(TRISC_MATH) || defined(TRISC_PACK))
// Run the configured 32-instruction exponential replay twice per DST tile, then drain the group.
ALWI void replay_exp_tiles(uint32_t tiles) {
    _llk_math_eltwise_sfpu_start_(0);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_7);
#ifdef TRISC_PACK
#pragma GCC unroll 8
#endif
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        lltt::replay(0, 32);
        lltt::replay(0, 32);
    }
    TTI_SFPNOP;
    TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
    TTI_SFPNOP;
    TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
    TTI_SFPNOP;
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();
}
#endif
