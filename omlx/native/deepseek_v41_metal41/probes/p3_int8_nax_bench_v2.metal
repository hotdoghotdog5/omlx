// SPDX-License-Identifier: MIT
// Campaign UP-3 Rebuilt Wave 0 Probe Wheel: W0-UP3-H1 (p3_int8_nax_bench_v2.metal)
// Verifies BOTH:
//   (A) P3 MoE B2-folded INT8 NAX (g64+BF16 primary, g64+FP16, g32+UE8M0, g128+BF16,
//       BK=64 dvA, BK=32 2-sub-step mul+mac tgA 9 KiB, M_reuse=2 BM=128 tgA 12-14 KiB,
//       all V9 Stage A quantizers, V0/V1 parity, V2 unrolled BF16 baseline)
//   (B) UP3-TB4a Prefill-Only P4 OTF E4M3->INT8 1D g64 BK=64 (0 B weight RAM, Method D 148-emax_rel,
//       LUT vs hardware rint vs unrolled BF16 baseline WITHOUT ps[8] alloca!)
//
// Strict Offline AIR Gate:
//   xcrun -sdk macosx metal -std=metal4.1 -O3 -fmetal-math-mode=safe -Wall -Wextra -Werror -S -emit-llvm
//   Asserts: num_elements==0, get_coordinate==0, is_valid_element==0, fast_math==0, dynamic_gep==0.
// ZERO GPU runs during offline compile!

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Exact 2 KiB LUT: 2^d2 * (2 * E2M1(lo), 2 * E2M1(hi)) packed little-endian ushort (2x int8_t).
constant ushort kH1B2E2M1x2[4][256] = {
    {
        0x0000u, 0x0001u, 0x0002u, 0x0003u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0000u, 0x00FFu, 0x00FEu, 0x00FDu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u,
        0x0100u, 0x0101u, 0x0102u, 0x0103u, 0x0104u, 0x0106u, 0x0108u, 0x010Cu, 0x0100u, 0x01FFu, 0x01FEu, 0x01FDu, 0x01FCu, 0x01FAu, 0x01F8u, 0x01F4u,
        0x0200u, 0x0201u, 0x0202u, 0x0203u, 0x0204u, 0x0206u, 0x0208u, 0x020Cu, 0x0200u, 0x02FFu, 0x02FEu, 0x02FDu, 0x02FCu, 0x02FAu, 0x02F8u, 0x02F4u,
        0x0300u, 0x0301u, 0x0302u, 0x0303u, 0x0304u, 0x0306u, 0x0308u, 0x030Cu, 0x0300u, 0x03FFu, 0x03FEu, 0x03FDu, 0x03FCu, 0x03FAu, 0x03F8u, 0x03F4u,
        0x0400u, 0x0401u, 0x0402u, 0x0403u, 0x0404u, 0x0406u, 0x0408u, 0x040Cu, 0x0400u, 0x04FFu, 0x04FEu, 0x04FDu, 0x04FCu, 0x04FAu, 0x04F8u, 0x04F4u,
        0x0600u, 0x0601u, 0x0602u, 0x0603u, 0x0604u, 0x0606u, 0x0608u, 0x060Cu, 0x0600u, 0x06FFu, 0x06FEu, 0x06FDu, 0x06FCu, 0x06FAu, 0x06F8u, 0x06F4u,
        0x0800u, 0x0801u, 0x0802u, 0x0803u, 0x0804u, 0x0806u, 0x0808u, 0x080Cu, 0x0800u, 0x08FFu, 0x08FEu, 0x08FDu, 0x08FCu, 0x08FAu, 0x08F8u, 0x08F4u,
        0x0C00u, 0x0C01u, 0x0C02u, 0x0C03u, 0x0C04u, 0x0C06u, 0x0C08u, 0x0C0Cu, 0x0C00u, 0x0CFFu, 0x0CFEu, 0x0CFDu, 0x0CFCu, 0x0CFAu, 0x0CF8u, 0x0CF4u,
        0x0000u, 0x0001u, 0x0002u, 0x0003u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0000u, 0x00FFu, 0x00FEu, 0x00FDu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u,
        0xFF00u, 0xFF01u, 0xFF02u, 0xFF03u, 0xFF04u, 0xFF06u, 0xFF08u, 0xFF0Cu, 0xFF00u, 0xFFFFu, 0xFFFEu, 0xFFFDu, 0xFFFCu, 0xFFFAu, 0xFFF8u, 0xFFF4u,
        0xFE00u, 0xFE01u, 0xFE02u, 0xFE03u, 0xFE04u, 0xFE06u, 0xFE08u, 0xFE0Cu, 0xFE00u, 0xFEFFu, 0xFEFEu, 0xFEFDu, 0xFEFCu, 0xFEFAu, 0xFEF8u, 0xFEF4u,
        0xFD00u, 0xFD01u, 0xFD02u, 0xFD03u, 0xFD04u, 0xFD06u, 0xFD08u, 0xFD0Cu, 0xFD00u, 0xFDFFu, 0xFDFEu, 0xFDFDu, 0xFDFCu, 0xFDFAu, 0xFDF8u, 0xFDF4u,
        0xFC00u, 0xFC01u, 0xFC02u, 0xFC03u, 0xFC04u, 0xFC06u, 0xFC08u, 0xFC0Cu, 0xFC00u, 0xFCFFu, 0xFCFEu, 0xFCFDu, 0xFCFCu, 0xFCFAu, 0xFCF8u, 0xFCF4u,
        0xFA00u, 0xFA01u, 0xFA02u, 0xFA03u, 0xFA04u, 0xFA06u, 0xFA08u, 0xFA0Cu, 0xFA00u, 0xFAFFu, 0xFAFEu, 0xFAFDu, 0xFAFCu, 0xFAFAu, 0xFAF8u, 0xFAF4u,
        0xF800u, 0xF801u, 0xF802u, 0xF803u, 0xF804u, 0xF806u, 0xF808u, 0xF80Cu, 0xF800u, 0xF8FFu, 0xF8FEu, 0xF8FDu, 0xF8FCu, 0xF8FAu, 0xF8F8u, 0xF8F4u,
        0xF400u, 0xF401u, 0xF402u, 0xF403u, 0xF404u, 0xF406u, 0xF408u, 0xF40Cu, 0xF400u, 0xF4FFu, 0xF4FEu, 0xF4FDu, 0xF4FCu, 0xF4FAu, 0xF4F8u, 0xF4F4u
    },
    {
        0x0000u, 0x0002u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0010u, 0x0018u, 0x0000u, 0x00FEu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u, 0x00F0u, 0x00E8u,
        0x0200u, 0x0202u, 0x0204u, 0x0206u, 0x0208u, 0x020Cu, 0x0210u, 0x0218u, 0x0200u, 0x02FEu, 0x02FCu, 0x02FAu, 0x02F8u, 0x02F4u, 0x02F0u, 0x02E8u,
        0x0400u, 0x0402u, 0x0404u, 0x0406u, 0x0408u, 0x040Cu, 0x0410u, 0x0418u, 0x0400u, 0x04FEu, 0x04FCu, 0x04FAu, 0x04F8u, 0x04F4u, 0x04F0u, 0x04E8u,
        0x0600u, 0x0602u, 0x0604u, 0x0606u, 0x0608u, 0x060Cu, 0x0610u, 0x0618u, 0x0600u, 0x06FEu, 0x06FCu, 0x06FAu, 0x06F8u, 0x06F4u, 0x06F0u, 0x06E8u,
        0x0800u, 0x0802u, 0x0804u, 0x0806u, 0x0808u, 0x080Cu, 0x0810u, 0x0818u, 0x0800u, 0x08FEu, 0x08FCu, 0x08FAu, 0x08F8u, 0x08F4u, 0x08F0u, 0x08E8u,
        0x0C00u, 0x0C02u, 0x0C04u, 0x0C06u, 0x0C08u, 0x0C0Cu, 0x0C10u, 0x0C18u, 0x0C00u, 0x0CFEu, 0x0CFCu, 0x0CFAu, 0x0CF8u, 0x0CF4u, 0x0CF0u, 0x0CE8u,
        0x1000u, 0x1002u, 0x1004u, 0x1006u, 0x1008u, 0x100Cu, 0x1010u, 0x1018u, 0x1000u, 0x10FEu, 0x10FCu, 0x10FAu, 0x10F8u, 0x10F4u, 0x10F0u, 0x10E8u,
        0x1800u, 0x1802u, 0x1804u, 0x1806u, 0x1808u, 0x180Cu, 0x1810u, 0x1818u, 0x1800u, 0x18FEu, 0x18FCu, 0x18FAu, 0x18F8u, 0x18F4u, 0x18F0u, 0x18E8u,
        0x0000u, 0x0002u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0010u, 0x0018u, 0x0000u, 0x00FEu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u, 0x00F0u, 0x00E8u,
        0xFE00u, 0xFE02u, 0xFE04u, 0xFE06u, 0xFE08u, 0xFE0Cu, 0xFE10u, 0xFE18u, 0xFE00u, 0xFEFEu, 0xFEFCu, 0xFEFAu, 0xFEF8u, 0xFEF4u, 0xFEF0u, 0xFEE8u,
        0xFC00u, 0xFC02u, 0xFC04u, 0xFC06u, 0xFC08u, 0xFC0Cu, 0xFC10u, 0xFC18u, 0xFC00u, 0xFCFEu, 0xFCFCu, 0xFCFAu, 0xFCF8u, 0xFCF4u, 0xFCF0u, 0xFCE8u,
        0xFA00u, 0xFA02u, 0xFA04u, 0xFA06u, 0xFA08u, 0xFA0Cu, 0xFA10u, 0xFA18u, 0xFA00u, 0xFAFEu, 0xFAFCu, 0xFAFAu, 0xFAF8u, 0xFAF4u, 0xFAF0u, 0xFAE8u,
        0xF800u, 0xF802u, 0xF804u, 0xF806u, 0xF808u, 0xF80Cu, 0xF810u, 0xF818u, 0xF800u, 0xF8FEu, 0xF8FCu, 0xF8FAu, 0xF8F8u, 0xF8F4u, 0xF8F0u, 0xF8E8u,
        0xF400u, 0xF402u, 0xF404u, 0xF406u, 0xF408u, 0xF40Cu, 0xF410u, 0xF418u, 0xF400u, 0xF4FEu, 0xF4FCu, 0xF4FAu, 0xF4F8u, 0xF4F4u, 0xF4F0u, 0xF4E8u,
        0xF000u, 0xF002u, 0xF004u, 0xF006u, 0xF008u, 0xF00Cu, 0xF010u, 0xF018u, 0xF000u, 0xF0FEu, 0xF0FCu, 0xF0FAu, 0xF0F8u, 0xF0F4u, 0xF0F0u, 0xF0E8u,
        0xE800u, 0xE802u, 0xE804u, 0xE806u, 0xE808u, 0xE80Cu, 0xE810u, 0xE818u, 0xE800u, 0xE8FEu, 0xE8FCu, 0xE8FAu, 0xE8F8u, 0xE8F4u, 0xE8F0u, 0xE8E8u
    },
    {
        0x0000u, 0x0004u, 0x0008u, 0x000Cu, 0x0010u, 0x0018u, 0x0020u, 0x0030u, 0x0000u, 0x00FCu, 0x00F8u, 0x00F4u, 0x00F0u, 0x00E8u, 0x00E0u, 0x00D0u,
        0x0400u, 0x0404u, 0x0408u, 0x040Cu, 0x0410u, 0x0418u, 0x0420u, 0x0430u, 0x0400u, 0x04FCu, 0x04F8u, 0x04F4u, 0x04F0u, 0x04E8u, 0x04E0u, 0x04D0u,
        0x0800u, 0x0804u, 0x0808u, 0x080Cu, 0x0810u, 0x0818u, 0x0820u, 0x0830u, 0x0800u, 0x08FCu, 0x08F8u, 0x08F4u, 0x08F0u, 0x08E8u, 0x08E0u, 0x08D0u,
        0x0C00u, 0x0C04u, 0x0C08u, 0x0C0Cu, 0x0C10u, 0x0C18u, 0x0C20u, 0x0C30u, 0x0C00u, 0x0CFCu, 0x0CF8u, 0x0CF4u, 0x0CF0u, 0x0CE8u, 0x0CE0u, 0x0CD0u,
        0x1000u, 0x1004u, 0x1008u, 0x100Cu, 0x1010u, 0x1018u, 0x1020u, 0x1030u, 0x1000u, 0x10FCu, 0x10F8u, 0x10F4u, 0x10F0u, 0x10E8u, 0x10E0u, 0x10D0u,
        0x1800u, 0x1804u, 0x1808u, 0x180Cu, 0x1810u, 0x1818u, 0x1820u, 0x1830u, 0x1800u, 0x18FCu, 0x18F8u, 0x18F4u, 0x18F0u, 0x18E8u, 0x18E0u, 0x18D0u,
        0x2000u, 0x2004u, 0x2008u, 0x200Cu, 0x2010u, 0x2018u, 0x2020u, 0x2030u, 0x2000u, 0x20FCu, 0x20F8u, 0x20F4u, 0x20F0u, 0x20E8u, 0x20E0u, 0x20D0u,
        0x3000u, 0x3004u, 0x3008u, 0x300Cu, 0x3010u, 0x3018u, 0x3020u, 0x3030u, 0x3000u, 0x30FCu, 0x30F8u, 0x30F4u, 0x30F0u, 0x30E8u, 0x30E0u, 0x30D0u,
        0x0000u, 0x0004u, 0x0008u, 0x000Cu, 0x0010u, 0x0018u, 0x0020u, 0x0030u, 0x0000u, 0x00FCu, 0x00F8u, 0x00F4u, 0x00F0u, 0x00E8u, 0x00E0u, 0x00D0u,
        0xFC00u, 0xFC04u, 0xFC08u, 0xFC0Cu, 0xFC10u, 0xFC18u, 0xFC20u, 0xFC30u, 0xFC00u, 0xFCFCu, 0xFCF8u, 0xFCF4u, 0xFCF0u, 0xFCE8u, 0xFCE0u, 0xFCD0u,
        0xF800u, 0xF804u, 0xF808u, 0xF80Cu, 0xF810u, 0xF818u, 0xF820u, 0xF830u, 0xF800u, 0xF8FCu, 0xF8F8u, 0xF8F4u, 0xF8F0u, 0xF8E8u, 0xF8E0u, 0xF8D0u,
        0xF400u, 0xF404u, 0xF408u, 0xF40Cu, 0xF410u, 0xF418u, 0xF420u, 0xF430u, 0xF400u, 0xF4FCu, 0xF4F8u, 0xF4F4u, 0xF4F0u, 0xF4E8u, 0xF4E0u, 0xF4D0u,
        0xF000u, 0xF004u, 0xF008u, 0xF00Cu, 0xF010u, 0xF018u, 0xF020u, 0xF030u, 0xF000u, 0xF0FCu, 0xF0F8u, 0xF0F4u, 0xF0F0u, 0xF0E8u, 0xF0E0u, 0xF0D0u,
        0xE800u, 0xE804u, 0xE808u, 0xE80Cu, 0xE810u, 0xE818u, 0xE820u, 0xE830u, 0xE800u, 0xE8FCu, 0xE8F8u, 0xE8F4u, 0xE8F0u, 0xE8E8u, 0xE8E0u, 0xE8D0u,
        0xE000u, 0xE004u, 0xE008u, 0xE00Cu, 0xE010u, 0xE018u, 0xE020u, 0xE030u, 0xE000u, 0xE0FCu, 0xE0F8u, 0xE0F4u, 0xE0F0u, 0xE0E8u, 0xE0E0u, 0xE0D0u,
        0xD000u, 0xD004u, 0xD008u, 0xD00Cu, 0xD010u, 0xD018u, 0xD020u, 0xD030u, 0xD000u, 0xD0FCu, 0xD0F8u, 0xD0F4u, 0xD0F0u, 0xD0E8u, 0xD0E0u, 0xD0D0u
    },
    {
        0x0000u, 0x0008u, 0x0010u, 0x0018u, 0x0020u, 0x0030u, 0x0040u, 0x0060u, 0x0000u, 0x00F8u, 0x00F0u, 0x00E8u, 0x00E0u, 0x00D0u, 0x00C0u, 0x00A0u,
        0x0800u, 0x0808u, 0x0810u, 0x0818u, 0x0820u, 0x0830u, 0x0840u, 0x0860u, 0x0800u, 0x08F8u, 0x08F0u, 0x08E8u, 0x08E0u, 0x08D0u, 0x08C0u, 0x08A0u,
        0x1000u, 0x1008u, 0x1010u, 0x1018u, 0x1020u, 0x1030u, 0x1040u, 0x1060u, 0x1000u, 0x10F8u, 0x10F0u, 0x10E8u, 0x10E0u, 0x10D0u, 0x10C0u, 0x10A0u,
        0x1800u, 0x1808u, 0x1810u, 0x1818u, 0x1820u, 0x1830u, 0x1840u, 0x1860u, 0x1800u, 0x18F8u, 0x18F0u, 0x18E8u, 0x18E0u, 0x18D0u, 0x18C0u, 0x18A0u,
        0x2000u, 0x2008u, 0x2010u, 0x2018u, 0x2020u, 0x2030u, 0x2040u, 0x2060u, 0x2000u, 0x20F8u, 0x20F0u, 0x20E8u, 0x20E0u, 0x20D0u, 0x20C0u, 0x20A0u,
        0x3000u, 0x3008u, 0x3010u, 0x3018u, 0x3020u, 0x3030u, 0x3040u, 0x3060u, 0x3000u, 0x30F8u, 0x30F0u, 0x30E8u, 0x30E0u, 0x30D0u, 0x30C0u, 0x30A0u,
        0x4000u, 0x4008u, 0x4010u, 0x4018u, 0x4020u, 0x4030u, 0x4040u, 0x4060u, 0x4000u, 0x40F8u, 0x40F0u, 0x40E8u, 0x40E0u, 0x40D0u, 0x40C0u, 0x40A0u,
        0x6000u, 0x6008u, 0x6010u, 0x6018u, 0x6020u, 0x6030u, 0x6040u, 0x6060u, 0x6000u, 0x60F8u, 0x60F0u, 0x60E8u, 0x60E0u, 0x60D0u, 0x60C0u, 0x60A0u,
        0x0000u, 0x0008u, 0x0010u, 0x0018u, 0x0020u, 0x0030u, 0x0040u, 0x0060u, 0x0000u, 0x00F8u, 0x00F0u, 0x00E8u, 0x00E0u, 0x00D0u, 0x00C0u, 0x00A0u,
        0xF800u, 0xF808u, 0xF810u, 0xF818u, 0xF820u, 0xF830u, 0xF840u, 0xF860u, 0xF800u, 0xF8F8u, 0xF8F0u, 0xF8E8u, 0xF8E0u, 0xF8D0u, 0xF8C0u, 0xF8A0u,
        0xF000u, 0xF008u, 0xF010u, 0xF018u, 0xF020u, 0xF030u, 0xF040u, 0xF060u, 0xF000u, 0xF0F8u, 0xF0F0u, 0xF0E8u, 0xF0E0u, 0xF0D0u, 0xF0C0u, 0xF0A0u,
        0xE800u, 0xE808u, 0xE810u, 0xE818u, 0xE820u, 0xE830u, 0xE840u, 0xE860u, 0xE800u, 0xE8F8u, 0xE8F0u, 0xE8E8u, 0xE8E0u, 0xE8D0u, 0xE8C0u, 0xE8A0u,
        0xE000u, 0xE008u, 0xE010u, 0xE018u, 0xE020u, 0xE030u, 0xE040u, 0xE060u, 0xE000u, 0xE0F8u, 0xE0F0u, 0xE0E8u, 0xE0E0u, 0xE0D0u, 0xE0C0u, 0xE0A0u,
        0xD000u, 0xD008u, 0xD010u, 0xD018u, 0xD020u, 0xD030u, 0xD040u, 0xD060u, 0xD000u, 0xD0F8u, 0xD0F0u, 0xD0E8u, 0xD0E0u, 0xD0D0u, 0xD0C0u, 0xD0A0u,
        0xC000u, 0xC008u, 0xC010u, 0xC018u, 0xC020u, 0xC030u, 0xC040u, 0xC060u, 0xC000u, 0xC0F8u, 0xC0F0u, 0xC0E8u, 0xC0E0u, 0xC0D0u, 0xC0C0u, 0xC0A0u,
        0xA000u, 0xA008u, 0xA010u, 0xA018u, 0xA020u, 0xA030u, 0xA040u, 0xA060u, 0xA000u, 0xA0F8u, 0xA0F0u, 0xA0E8u, 0xA0E0u, 0xA0D0u, 0xA0C0u, 0xA0A0u
    }
};

struct H1BenchParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t b2_base;
    uint32_t num_experts;
    uint32_t expert_idx;
    uint32_t escape_mode; // 0=none, 1=0.0024%, 2=0.050%, 3=1.0%
    uint32_t _pad;
};

static inline uint32_t h1_b2_lut_x4(uint16_t packed2bytes, uint d2) {
    const uint lo = uint(kH1B2E2M1x2[d2 & 3u][packed2bytes & 0xFFu]);
    const uint hi = uint(kH1B2E2M1x2[d2 & 3u][packed2bytes >> 8u]);
    return lo | (hi << 16u);
}

static inline void h1_decode_b2_32_i8(uint4 wv, uint d2, threadgroup int8_t* dst) {
    threadgroup uint32_t* d4 = reinterpret_cast<threadgroup uint32_t*>(dst);
    d4[0] = h1_b2_lut_x4(uint16_t(wv.x & 0xFFFFu), d2);
    d4[1] = h1_b2_lut_x4(uint16_t(wv.x >> 16u), d2);
    d4[2] = h1_b2_lut_x4(uint16_t(wv.y & 0xFFFFu), d2);
    d4[3] = h1_b2_lut_x4(uint16_t(wv.y >> 16u), d2);
    d4[4] = h1_b2_lut_x4(uint16_t(wv.z & 0xFFFFu), d2);
    d4[5] = h1_b2_lut_x4(uint16_t(wv.z >> 16u), d2);
    d4[6] = h1_b2_lut_x4(uint16_t(wv.w & 0xFFFFu), d2);
    d4[7] = h1_b2_lut_x4(uint16_t(wv.w >> 16u), d2);
}

static inline void h1_decode_fp4_x8_bf16(uint p, uint sc_u8, thread bfloat4& o0, thread bfloat4& o1) {
    const float sc14 = as_type<float>((sc_u8 + 14u) << 23u);
    const float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12u) | ((p & 0x00070007u) << 9u))) * sc14;
    const uint p1 = p >> 4u;
    const float2 f1 = float2(as_type<half2>(((p1 & 0x00080008u) << 12u) | ((p1 & 0x00070007u) << 9u))) * sc14;
    const uint p2 = p >> 8u;
    const float2 f2 = float2(as_type<half2>(((p2 & 0x00080008u) << 12u) | ((p2 & 0x00070007u) << 9u))) * sc14;
    const uint p3 = p >> 12u;
    const float2 f3 = float2(as_type<half2>(((p3 & 0x00080008u) << 12u) | ((p3 & 0x00070007u) << 9u))) * sc14;
    o0 = bfloat4(bfloat(f0.x), bfloat(f1.x), bfloat(f2.x), bfloat(f3.x));
    o1 = bfloat4(bfloat(f0.y), bfloat(f1.y), bfloat(f2.y), bfloat(f3.y));
}

template <typename AccF, typename AccI32>
static inline void h1_f1010_nsg4(thread AccF& cf, thread const AccI32& ci, float s0, float s1, float s2, float s3) {
    #define H1_FMA4(B, S) \
        cf[(B) + 0] = fma(float(ci[(B) + 0]), (S), cf[(B) + 0]); \
        cf[(B) + 1] = fma(float(ci[(B) + 1]), (S), cf[(B) + 1]); \
        cf[(B) + 2] = fma(float(ci[(B) + 2]), (S), cf[(B) + 2]); \
        cf[(B) + 3] = fma(float(ci[(B) + 3]), (S), cf[(B) + 3])
    H1_FMA4( 0, s0); H1_FMA4( 4, s1); H1_FMA4( 8, s0); H1_FMA4(12, s1);
    H1_FMA4(16, s2); H1_FMA4(20, s3); H1_FMA4(24, s2); H1_FMA4(28, s3);
    #undef H1_FMA4
}

template <typename AccF, typename AccI32>
static inline void h1_f1010_nsg8(thread AccF& cf, thread const AccI32& ci, float s0, float s1) {
    #define H1_FMA4(B, S) \
        cf[(B) + 0] = fma(float(ci[(B) + 0]), (S), cf[(B) + 0]); \
        cf[(B) + 1] = fma(float(ci[(B) + 1]), (S), cf[(B) + 1]); \
        cf[(B) + 2] = fma(float(ci[(B) + 2]), (S), cf[(B) + 2]); \
        cf[(B) + 3] = fma(float(ci[(B) + 3]), (S), cf[(B) + 3])
    H1_FMA4( 0, s0); H1_FMA4( 4, s1); H1_FMA4( 8, s0); H1_FMA4(12, s1);
    #undef H1_FMA4
}

static inline float h1_load_sc_ue8m0(const device uchar* s, uint64_t idx) {
    const uint e = uint(s[idx]);
    return (e == 0u) ? 0.0f : as_type<float>(e << 23u);
}

// ----------------------------------------------------------------------------
// V0_i8_i8 / V1_i8_i4b apples-to-apples pure INT8/INT4b throughput ceiling
// ----------------------------------------------------------------------------
kernel void k_h1_v0_i8_i8_bk64_nsg8(
    const device int8_t* A [[buffer(0)]], const device int8_t* B [[buffer(1)]],
    device int32_t* C [[buffer(2)]], constant H1BenchParams& P [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 64;
    threadgroup int8_t Ws[2][BN * BK];
    const uint m0 = tgid.y * uint(BM), n0 = tgid.x * uint(BN);
    const uint steps = P.K / uint(BK);
    auto tA = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(A), dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws[0], extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws[1], extents<int, BK, BN>());
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA.slice<BK, BM>(0, 0)), decltype(tB0), int32_t>();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) acc[i] = 0;

    for (uint vec = tid; vec < uint((BN * BK) / 16); vec += 256u) {
        const uint r = (vec * 16u) / uint(BK), c = (vec * 16u) % uint(BK);
        reinterpret_cast<threadgroup uint4*>(Ws[0])[vec] = *reinterpret_cast<const device uint4*>(B + uint64_t(n0 + r) * P.K + c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0u;
    for (uint s = 0u; s < steps; ++s) {
        if (s + 1u < steps) {
            const uint k_off = (s + 1u) * uint(BK);
            for (uint vec = tid; vec < uint((BN * BK) / 16); vec += 256u) {
                const uint r = (vec * 16u) / uint(BK), c = (vec * 16u) % uint(BK);
                reinterpret_cast<threadgroup uint4*>(Ws[buf ^ 1u])[vec] = *reinterpret_cast<const device uint4*>(B + uint64_t(n0 + r) * P.K + k_off + c);
            }
        }
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(m0));
        if (buf == 0u) op.run(sA, tB0, acc); else op.run(sA, tB1, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }
    auto tC = tensor<device int32_t, dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(int(P.N), int(P.M)));
    acc.store(tC.slice<BN, BM>(int(n0), int(m0)));
}

// ----------------------------------------------------------------------------
// V2: Real B2_14S2 BF16 tgbf16 baseline (BK=64, NSG=4)
// ----------------------------------------------------------------------------
kernel void k_h1_v2_base_tgbf16_b2(
    const device bfloat* X [[buffer(0)]], const device uint* W_b2 [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant H1BenchParams& P [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 64;
    threadgroup float tg_pool[4096];
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + (BN * BK);
    const uint m0 = tgid.y * uint(BM), n0 = tgid.x * uint(BN);
    const uint steps = P.K / uint(BK);
    const uint nt = n0 >> 6u;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(const_cast<device bfloat*>(X), dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA.slice<BK, BM>(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    auto load_w = [&](uint s, threadgroup bfloat* dst) {
        const uint kt = s >> 1u, r_loc = tid >> 1u, wh = tid & 1u, g = (s & 1u) * 2u + wh;
        const uint sup = kt >> 1u, sub = kt & 1u;
        const device uint* sp = W_b2 + ((uint64_t(P.expert_idx) * (P.N >> 6u) + nt) * (P.K >> 8u) + sup) * 2080u;
        const uint s16 = (sp[r_loc >> 1u] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
        const uint sc_u8 = P.b2_base + ((s16 >> (sub * 8u + g * 2u)) & 3u);
        const uint4 wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[g * 64u + r_loc];
        threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst + r_loc * 64u + wh * 32u);
        bfloat4 a, b;
        h1_decode_fp4_x8_bf16(wv.x, sc_u8, a, b); d4[0] = a; d4[1] = b;
        h1_decode_fp4_x8_bf16(wv.y, sc_u8, a, b); d4[2] = a; d4[3] = b;
        h1_decode_fp4_x8_bf16(wv.z, sc_u8, a, b); d4[4] = a; d4[5] = b;
        h1_decode_fp4_x8_bf16(wv.w, sc_u8, a, b); d4[6] = a; d4[7] = b;
    };
    load_w(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0u;
    for (uint s = 0u; s < steps; ++s) {
        if (s + 1u < steps) load_w(s + 1u, (buf == 0u) ? Ws1 : Ws0);
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(m0));
        if (buf == 0u) op.run(sA, tB0, acc); else op.run(sA, tB1, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }
    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    acc.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < uint(BM * BN); e += 128u) {
        const uint r = e >> 6u, c = e & 63u;
        Y[uint64_t(m0 + r) * P.N + (n0 + c)] = bfloat(tg_pool[e]);
    }
}

// ----------------------------------------------------------------------------
// V5 / V6a / V6b / V6d / V7: P3 B2-folded INT8 NAX family-1010 sweep
//   SCALE_MODE: 0=UE8M0, 1=FP16, 2=BF16
// ----------------------------------------------------------------------------
template <uint NSG, uint BK, uint GROUP_K, uint SCALE_MODE, bool USE_TGA>
static inline void run_h1_b2fold(
    const device int8_t* X_i8, const device void* X_sc, const device uint* tok_s,
    const device uint* W_b2, device bfloat* Y, constant H1BenchParams& P,
    uint2 tgid, uint tid, uint sg_id, uint lane, threadgroup float* tg_pool)
{
    constexpr int BM = 64, BN = 64;
    constexpr uint kThreads = NSG * 32u;
    constexpr uint kSubSteps = GROUP_K / BK;
    const uint m0 = tgid.y * uint(BM), n0 = tgid.x * uint(BN), nt = tgid.x;
    const uint n_groups = P.K / GROUP_K;
    const uint sup_kt = P.K >> 8u;

    threadgroup int8_t* Ws0 = reinterpret_cast<threadgroup int8_t*>(tg_pool);
    threadgroup int8_t* Ws1 = Ws0 + uint(BN * BK);
    threadgroup int8_t* As0 = Ws1 + uint(BN * BK);
    threadgroup int8_t* As1 = As0 + uint(BM * BK);

    auto tB0 = tensor<threadgroup int8_t, extents<int, int(BK), BN>, tensor_inline>(Ws0, extents<int, int(BK), BN>());
    auto tB1 = tensor<threadgroup int8_t, extents<int, int(BK), BN>, tensor_inline>(Ws1, extents<int, int(BK), BN>());
    auto tA_tg0 = tensor<threadgroup int8_t, extents<int, int(BK), BM>, tensor_inline>(As0, extents<int, int(BK), BM>());
    auto tA_tg1 = tensor<threadgroup int8_t, extents<int, int(BK), BM>, tensor_inline>(As1, extents<int, int(BK), BM>());
    auto tA_dv = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(X_i8), dextents<int, 2>(int(P.K), int(P.M)));

    constexpr auto desc_mul = matmul2d_descriptor(BM, BN, int(BK), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = matmul2d_descriptor(BM, BN, int(BK), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<NSG>> op_mul;
    matmul2d<desc_mac, execution_simdgroups<NSG>> op_mac;
    auto acc_i32 = op_mul.template get_destination_cooperative_tensor<decltype(tA_tg0), decltype(tB0), int32_t>();

    constexpr uint kCap = uint(BM * BN) / kThreads;
    float cf[kCap];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < kCap; ++i) cf[i] = 0.0f;

    const uint r_lane = (lane >> 2u) & 7u;
    const uint r_sg   = (sg_id & 1u) * 16u;
    const uint32_t row0 = USE_TGA ? tok_s[m0 + r_sg + r_lane] : (m0 + r_sg + r_lane);
    const uint32_t row1 = USE_TGA ? tok_s[m0 + r_sg + r_lane + 8u] : (m0 + r_sg + r_lane + 8u);
    const uint32_t row2 = (NSG == 4u) ? (USE_TGA ? tok_s[m0 + r_sg + r_lane + 32u] : (m0 + r_sg + r_lane + 32u)) : 0u;
    const uint32_t row3 = (NSG == 4u) ? (USE_TGA ? tok_s[m0 + r_sg + r_lane + 40u] : (m0 + r_sg + r_lane + 40u)) : 0u;

    auto fetch_sc = [&](uint64_t idx) -> float {
        if constexpr (SCALE_MODE == 0u) return h1_load_sc_ue8m0(reinterpret_cast<const device uchar*>(X_sc), idx);
        else if constexpr (SCALE_MODE == 1u) return float(reinterpret_cast<const device half*>(X_sc)[idx]);
        else return float(reinterpret_cast<const device bfloat*>(X_sc)[idx]);
    };

    auto load_w = [&](uint step, threadgroup int8_t* dst) {
        const uint k_g32 = step * (BK / 32u);
        if constexpr (BK == 64u) {
            if (tid < 128u) {
                const uint r_loc = tid >> 1u, hg = tid & 1u, kg = k_g32 + hg;
                const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                const device uint* sp = W_b2 + ((uint64_t(P.expert_idx) * (P.N >> 6u) + nt) * sup_kt + sup) * 2080u;
                const uint s16 = (sp[r_loc >> 1u] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                const uint d2 = (s16 >> (sub * 8u + g * 2u)) & 3u;
                const uint4 wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[g * 64u + r_loc];
                h1_decode_b2_32_i8(wv, d2, dst + r_loc * 64u + hg * 32u);
            }
        } else {
            if (tid < 64u) {
                const uint r_loc = tid, kg = k_g32;
                const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                const device uint* sp = W_b2 + ((uint64_t(P.expert_idx) * (P.N >> 6u) + nt) * sup_kt + sup) * 2080u;
                const uint s16 = (sp[r_loc >> 1u] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                const uint d2 = (s16 >> (sub * 8u + g * 2u)) & 3u;
                const uint4 wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[g * 64u + r_loc];
                h1_decode_b2_32_i8(wv, d2, dst + r_loc * 32u);
            }
        }
    };
    auto load_a = [&](uint step, threadgroup int8_t* dst) {
        if constexpr (USE_TGA) {
            constexpr uint kVecs = uint(BM * BK) / 16u;
            for (uint v = tid; v < kVecs; v += kThreads) {
                const uint r = (v * 16u) / BK, c = (v * 16u) % BK;
                reinterpret_cast<threadgroup uint4*>(dst)[v] =
                    *reinterpret_cast<const device uint4*>(X_i8 + uint64_t(tok_s[m0 + r]) * P.K + step * BK + c);
            }
        }
    };

    const uint total_steps = n_groups * kSubSteps;
    load_w(0u, Ws0);
    if constexpr (USE_TGA) load_a(0u, As0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint g = 0u; g < n_groups; ++g) {
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < kSubSteps; ++sub) {
            const uint step = g * kSubSteps + sub;
            if (step + 1u < total_steps) {
                load_w(step + 1u, (buf == 0u) ? Ws1 : Ws0);
                if constexpr (USE_TGA) load_a(step + 1u, (buf == 0u) ? As1 : As0);
            }
            if constexpr (USE_TGA) {
                if (sub == 0u) { if (buf == 0u) op_mul.run(tA_tg0, tB0, acc_i32); else op_mul.run(tA_tg1, tB1, acc_i32); }
                else           { if (buf == 0u) op_mac.run(tA_tg0, tB0, acc_i32); else op_mac.run(tA_tg1, tB1, acc_i32); }
            } else {
                auto sA = tA_dv.slice<int(BK), BM>(int(step * BK), int(m0));
                if (sub == 0u) { if (buf == 0u) op_mul.run(sA, tB0, acc_i32); else op_mul.run(sA, tB1, acc_i32); }
                else           { if (buf == 0u) op_mac.run(sA, tB0, acc_i32); else op_mac.run(sA, tB1, acc_i32); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1u;
        }
        const float s0 = fetch_sc(uint64_t(row0) * n_groups + g);
        const float s1 = fetch_sc(uint64_t(row1) * n_groups + g);
        if constexpr (NSG == 4u) {
            h1_f1010_nsg4(cf, acc_i32, s0, s1, fetch_sc(uint64_t(row2) * n_groups + g), fetch_sc(uint64_t(row3) * n_groups + g));
        } else {
            h1_f1010_nsg8(cf, acc_i32, s0, s1);
        }
    }

    const float wc = as_type<float>((P.b2_base - 1u) << 23u);
    auto acc_f = op_mul.template get_destination_cooperative_tensor<decltype(tA_tg0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < kCap; ++i) acc_f[i] = cf[i] * wc;
    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    acc_f.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < uint(BM * BN); e += kThreads) {
        const uint r = e >> 6u, c = e & 63u;
        Y[uint64_t(m0 + r) * P.N + (n0 + c)] = bfloat(tg_pool[e]);
    }
}

kernel void k_h1_v5_g32_ue8m0_nsg4(
    const device int8_t* X_i8 [[buffer(0)]], const device void* X_sc [[buffer(1)]],
    const device uint* tok_s [[buffer(2)]], const device uint* W_b2 [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant H1BenchParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_pool[4096];
    run_h1_b2fold<4u, 32u, 32u, 0u, false>(X_i8, X_sc, tok_s, W_b2, Y, P, tgid, tid, sg, lane, tg_pool);
}

kernel void k_h1_v6a_g64_bf16_bk64_nsg8(
    const device int8_t* X_i8 [[buffer(0)]], const device void* X_sc [[buffer(1)]],
    const device uint* tok_s [[buffer(2)]], const device uint* W_b2 [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant H1BenchParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_pool[4096];
    run_h1_b2fold<8u, 64u, 64u, 2u, false>(X_i8, X_sc, tok_s, W_b2, Y, P, tgid, tid, sg, lane, tg_pool);
}

kernel void k_h1_v6b_g64_bf16_bk32_tga_nsg8(
    const device int8_t* X_i8 [[buffer(0)]], const device void* X_sc [[buffer(1)]],
    const device uint* tok_s [[buffer(2)]], const device uint* W_b2 [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant H1BenchParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_pool[4096];
    run_h1_b2fold<8u, 32u, 64u, 2u, true>(X_i8, X_sc, tok_s, W_b2, Y, P, tgid, tid, sg, lane, tg_pool);
}

kernel void k_h1_v6d_g64_fp16_bk64_nsg8(
    const device int8_t* X_i8 [[buffer(0)]], const device void* X_sc [[buffer(1)]],
    const device uint* tok_s [[buffer(2)]], const device uint* W_b2 [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant H1BenchParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_pool[4096];
    run_h1_b2fold<8u, 64u, 64u, 1u, false>(X_i8, X_sc, tok_s, W_b2, Y, P, tgid, tid, sg, lane, tg_pool);
}

kernel void k_h1_v7_g128_bf16_bk64_nsg8(
    const device int8_t* X_i8 [[buffer(0)]], const device void* X_sc [[buffer(1)]],
    const device uint* tok_s [[buffer(2)]], const device uint* W_b2 [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant H1BenchParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_pool[4096];
    run_h1_b2fold<8u, 64u, 128u, 2u, false>(X_i8, X_sc, tok_s, W_b2, Y, P, tgid, tid, sg, lane, tg_pool);
}

// V6c: M_reuse=2 BM=128 BK=32 NSG=8 tgA (12 KiB data <= 16 KiB -> 2 TGs/core, single reused acc_i32[16])
kernel void k_h1_v6c_g64_bf16_mreuse2_bm128_nsg8(
    const device int8_t* X_i8 [[buffer(0)]], const device bfloat* X_sc [[buffer(1)]],
    const device uint* tok_s [[buffer(2)]], const device uint* W_b2 [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant H1BenchParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BM_H = 64, BN = 64, BK = 32;
    threadgroup float tg_pool[4096];
    threadgroup int8_t* Ws0 = reinterpret_cast<threadgroup int8_t*>(tg_pool);
    threadgroup int8_t* Ws1 = Ws0 + (BN * BK);
    threadgroup int8_t* As0 = Ws1 + (BN * BK);
    threadgroup int8_t* As1 = As0 + (BM_H * BK);
    threadgroup int8_t* As2 = As1 + (BM_H * BK);
    threadgroup int8_t* As3 = As2 + (BM_H * BK);
    const uint m0 = tgid.y * 128u, n0 = tgid.x * 64u, nt = tgid.x;
    const uint n_groups = P.K >> 6u, sup_kt = P.K >> 8u;
    auto tB0 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto tA0t = tensor<threadgroup int8_t, extents<int, BK, BM_H>, tensor_inline>(As0, extents<int, BK, BM_H>());
    auto tA0b = tensor<threadgroup int8_t, extents<int, BK, BM_H>, tensor_inline>(As1, extents<int, BK, BM_H>());
    auto tA1t = tensor<threadgroup int8_t, extents<int, BK, BM_H>, tensor_inline>(As2, extents<int, BK, BM_H>());
    auto tA1b = tensor<threadgroup int8_t, extents<int, BK, BM_H>, tensor_inline>(As3, extents<int, BK, BM_H>());
    constexpr auto desc_mul = matmul2d_descriptor(BM_H, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = matmul2d_descriptor(BM_H, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<8>> op_mul;
    matmul2d<desc_mac, execution_simdgroups<8>> op_mac;
    auto acc = op_mul.template get_destination_cooperative_tensor<decltype(tA0t), decltype(tB0), int32_t>();
    float cf0[16], cf1[16];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) { cf0[i] = 0.0f; cf1[i] = 0.0f; }
    const uint r_lane = (lane >> 2u) & 7u, r_sg = (sg_id & 1u) * 16u;
    const uint32_t r0t = tok_s[m0 + r_sg + r_lane], r1t = tok_s[m0 + r_sg + r_lane + 8u];
    const uint32_t r0b = tok_s[m0 + 64u + r_sg + r_lane], r1b = tok_s[m0 + 64u + r_sg + r_lane + 8u];
    auto load_w = [&](uint step, threadgroup int8_t* dst) {
        if (tid < 64u) {
            const uint kt = step >> 2u, g = step & 3u, sup = kt >> 1u, sub = kt & 1u;
            const device uint* sp = W_b2 + ((uint64_t(P.expert_idx) * (P.N >> 6u) + nt) * sup_kt + sup) * 2080u;
            const uint s16 = (sp[tid >> 1u] >> ((tid & 1u) * 16u)) & 0xFFFFu;
            const uint d2 = (s16 >> (sub * 8u + g * 2u)) & 3u;
            const uint4 wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[g * 64u + tid];
            h1_decode_b2_32_i8(wv, d2, dst + tid * 32u);
        }
    };
    auto load_ah = [&](uint step, uint moff, threadgroup int8_t* dst) {
        if (tid < 128u) {
            const uint r = (tid * 16u) / 32u, c = (tid * 16u) % 32u;
            reinterpret_cast<threadgroup uint4*>(dst)[tid] =
                *reinterpret_cast<const device uint4*>(X_i8 + uint64_t(tok_s[m0 + moff + r]) * P.K + step * 32u + c);
        }
    };
    // Fixed slot ownership: slot 0 (Ws0, As0, As1) ALWAYS holds sub-step s0 = g*2;
    // slot 1 (Ws1, As2, As3) ALWAYS holds sub-step s1 = g*2+1 (zero stale-read / overwrite!).
    load_w(0u, Ws0); load_ah(0u, 0u, As0); load_ah(0u, 64u, As1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < n_groups; ++g) {
        const uint s1 = g * 2u + 1u;
        load_w(s1, Ws1);
        load_ah(s1, 0u, As2);
        load_ah(s1, 64u, As3);
        op_mul.run(tA0t, tB0, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_mac.run(tA1t, tB1, acc);
        h1_f1010_nsg8(cf0, acc, float(X_sc[uint64_t(r0t) * n_groups + g]), float(X_sc[uint64_t(r1t) * n_groups + g]));
        op_mul.run(tA0b, tB0, acc);
        op_mac.run(tA1b, tB1, acc);
        h1_f1010_nsg8(cf1, acc, float(X_sc[uint64_t(r0b) * n_groups + g]), float(X_sc[uint64_t(r1b) * n_groups + g]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g + 1u < n_groups) {
            const uint ns = (g + 1u) * 2u;
            load_w(ns, Ws0);
            load_ah(ns, 0u, As0);
            load_ah(ns, 64u, As1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const float wc = as_type<float>((P.b2_base - 1u) << 23u);
    auto acc_f = op_mul.template get_destination_cooperative_tensor<decltype(tA0t), decltype(tB0), float>();
    auto tY = tensor<threadgroup float, extents<int, BN, BM_H>, tensor_inline>(tg_pool, extents<int, BN, BM_H>());
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) acc_f[i] = ((pass == 0u) ? cf0[i] : cf1[i]) * wc;
        acc_f.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < 4096u; e += 256u) {
            const uint r = e >> 6u, c = e & 63u;
            Y[uint64_t(m0 + pass * 64u + r) * P.N + (n0 + c)] = bfloat(tg_pool[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// V9: Stage A Quantizers (ALL dispatched in .mm!)
// ----------------------------------------------------------------------------
kernel void k_h1_v9_stage_a_g64_bf16(
    const device bfloat* X [[buffer(0)]], device int8_t* X_i8 [[buffer(1)]],
    device bfloat* X_sc [[buffer(2)]], constant H1BenchParams& P [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint g = tgid * 8u + sg;
    if (g >= P.M * (P.K >> 6u)) return;
    const uint64_t base = uint64_t(g) * 64u + uint64_t(lane) * 2u;
    const float v0 = float(X[base + 0u]), v1 = float(X[base + 1u]);
    const float amax = simd_max(max(metal::abs(v0), metal::abs(v1)));
    const bfloat sc_b = (amax > 0.0f) ? bfloat(amax * (1.0f / 127.0f)) : bfloat(0.0f);
    const float inv = (float(sc_b) > 0.0f) ? (1.0f / float(sc_b)) : 0.0f;
    X_i8[base + 0u] = int8_t(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f));
    X_i8[base + 1u] = int8_t(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f));
    if (lane == 0u) X_sc[g] = sc_b;
}

kernel void k_h1_v9_stage_a_g64_fp16(
    const device bfloat* X [[buffer(0)]], device int8_t* X_i8 [[buffer(1)]],
    device half* X_sc [[buffer(2)]], constant H1BenchParams& P [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint g = tgid * 8u + sg;
    if (g >= P.M * (P.K >> 6u)) return;
    const uint64_t base = uint64_t(g) * 64u + uint64_t(lane) * 2u;
    const float v0 = float(X[base + 0u]), v1 = float(X[base + 1u]);
    const float amax = simd_max(max(metal::abs(v0), metal::abs(v1)));
    const half sc_h = (amax > 0.0f) ? half(min(amax * (1.0f / 127.0f), 65504.0f)) : half(0.0f);
    const float inv = (float(sc_h) > 0.0f) ? (1.0f / float(sc_h)) : 0.0f;
    X_i8[base + 0u] = int8_t(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f));
    X_i8[base + 1u] = int8_t(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f));
    if (lane == 0u) X_sc[g] = sc_h;
}

kernel void k_h1_v9_stage_a_g32_ue8m0(
    const device bfloat* X [[buffer(0)]], device int8_t* X_i8 [[buffer(1)]],
    device uchar* X_sc [[buffer(2)]], constant H1BenchParams& P [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint g = tgid * 8u + sg;
    if (g >= P.M * (P.K >> 5u)) return;
    const uint64_t base = uint64_t(g) * 32u + uint64_t(lane);
    const float v = float(X[base]);
    const float amax = simd_max(metal::abs(v));
    const uint bits = as_type<uint>(max(amax * (1.0f / 127.0f), 1.0e-37f));
    const uint e = clamp(((bits + 0x007FFFFFu) >> 23u), 1u, 254u);
    const float inv = as_type<float>((254u - e) << 23u);
    X_i8[base] = int8_t(metal::clamp(metal::rint(v * inv), -127.0f, 127.0f));
    if (lane == 0u) X_sc[g] = (amax > 0.0f) ? uchar(e) : uchar(0u);
}

// ----------------------------------------------------------------------------
// P4 OTF E4M3 -> INT8 1D g64 BK=64 Probe Trio (vs unrolled BF16 baseline, ZERO ps[8] alloca!)
// ----------------------------------------------------------------------------
static inline uint h1_e4m3_max_exp_u4(uint p) {
    return max(max((p >> 3) & 0xFu, (p >> 11) & 0xFu), max((p >> 19) & 0xFu, (p >> 27) & 0xFu));
}

static inline uint4 h1_unpack_pair_bf16(uint p0, uint p1, float scale) {
    const float2 a02 = float2(as_type<half2>(((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7))) * scale;
    const uint q0 = p0 >> 8;
    const float2 a13 = float2(as_type<half2>(((q0 & 0x00800080u) << 8) | ((q0 & 0x007F007Fu) << 7))) * scale;
    const float2 b02 = float2(as_type<half2>(((p1 & 0x00800080u) << 8) | ((p1 & 0x007F007Fu) << 7))) * scale;
    const uint q1 = p1 >> 8;
    const float2 b13 = float2(as_type<half2>(((q1 & 0x00800080u) << 8) | ((q1 & 0x007F007Fu) << 7))) * scale;
    return uint4(
        as_type<uint>(bfloat2(bfloat(a02.x), bfloat(a13.x))),
        as_type<uint>(bfloat2(bfloat(a02.y), bfloat(a13.y))),
        as_type<uint>(bfloat2(bfloat(b02.x), bfloat(b13.x))),
        as_type<uint>(bfloat2(bfloat(b02.y), bfloat(b13.y))));
}

static inline uint h1_unpack_x4_i8_hwrint(uint p, float scale) {
    const float2 a02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7))) * scale;
    const uint q = p >> 8;
    const float2 a13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7))) * scale;
    return uint(uchar(int8_t(metal::clamp(metal::rint(a02.x), -127.0f, 127.0f))))
         | (uint(uchar(int8_t(metal::clamp(metal::rint(a13.x), -127.0f, 127.0f)))) << 8)
         | (uint(uchar(int8_t(metal::clamp(metal::rint(a02.y), -127.0f, 127.0f)))) << 16)
         | (uint(uchar(int8_t(metal::clamp(metal::rint(a13.y), -127.0f, 127.0f)))) << 24);
}

static inline uint h1_lut_x4(uint p, const device int8_t* row) {
    return uint(uchar(row[p & 0xFFu]))
         | (uint(uchar(row[(p >> 8) & 0xFFu])) << 8)
         | (uint(uchar(row[(p >> 16) & 0xFFu])) << 16)
         | (uint(uchar(row[p >> 24])) << 24);
}

kernel void k_p4_bf16_unrolled_bk64(
    const device uint4* B [[buffer(0)]], const device uchar* S [[buffer(1)]],
    device int* O [[buffer(2)]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint4 tg[128 * 4];
    const uint r = tid >> 1u, hk = tid & 1u;
    const uint4 v0 = B[tid * 2u], v1 = B[tid * 2u + 1u];
    const float scale = as_type<float>(uint(S[(r >> 5u) * 2u + hk] + 8u) << 23u);
    threadgroup uint4* dst_u4 = tg + tid * 4u;
    dst_u4[0] = h1_unpack_pair_bf16(v0.x, v0.y, scale);
    dst_u4[1] = h1_unpack_pair_bf16(v0.z, v0.w, scale);
    dst_u4[2] = h1_unpack_pair_bf16(v1.x, v1.y, scale);
    dst_u4[3] = h1_unpack_pair_bf16(v1.z, v1.w, scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 x = dst_u4[0] ^ dst_u4[1] ^ dst_u4[2] ^ dst_u4[3];
    O[tid] = int(x.x ^ x.y ^ x.z ^ x.w);
}

kernel void k_p4_otf_e4m3_i8_1dg64_lut_bk64(
    const device uint4* B [[buffer(0)]], const device uchar* S [[buffer(1)]],
    const device int8_t* Lut [[buffer(2)]], device int* O [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint4 tg[128 * 2];
    const uint r = tid >> 1u, hk = tid & 1u;
    const uint4 v0 = B[tid * 2u], v1 = B[tid * 2u + 1u];
    const int sc = int(S[(r >> 5u) * 2u + hk]);
    uint em = max(max(h1_e4m3_max_exp_u4(v0.x), h1_e4m3_max_exp_u4(v0.y)),
                  max(h1_e4m3_max_exp_u4(v0.z), h1_e4m3_max_exp_u4(v0.w)));
    em = max(em, max(max(h1_e4m3_max_exp_u4(v1.x), h1_e4m3_max_exp_u4(v1.y)),
                     max(h1_e4m3_max_exp_u4(v1.z), h1_e4m3_max_exp_u4(v1.w))));
    const int e_tot_loc = sc + max(int(em), 1);
    const int e_tot_max = max(e_tot_loc, simd_shuffle_xor(e_tot_loc, 1u));
    const int emax_rel = clamp(e_tot_max - sc, 1, 20);
    const device int8_t* lrow = Lut + (emax_rel - 1) * 256;
    threadgroup uint4* dst_u4 = tg + tid * 2u;
    dst_u4[0] = uint4(h1_lut_x4(v0.x, lrow), h1_lut_x4(v0.y, lrow), h1_lut_x4(v0.z, lrow), h1_lut_x4(v0.w, lrow));
    dst_u4[1] = uint4(h1_lut_x4(v1.x, lrow), h1_lut_x4(v1.y, lrow), h1_lut_x4(v1.z, lrow), h1_lut_x4(v1.w, lrow));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 x = dst_u4[0] ^ dst_u4[1];
    O[tid] = int(x.x ^ x.y ^ x.z ^ x.w) + e_tot_max;
}

kernel void k_p4_otf_e4m3_i8_1dg64_hwrint_bk64(
    const device uint4* B [[buffer(0)]], const device uchar* S [[buffer(1)]],
    device int* O [[buffer(2)]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint4 tg[128 * 2];
    const uint r = tid >> 1u, hk = tid & 1u;
    const uint4 v0 = B[tid * 2u], v1 = B[tid * 2u + 1u];
    const int sc = int(S[(r >> 5u) * 2u + hk]);
    uint em = max(max(h1_e4m3_max_exp_u4(v0.x), h1_e4m3_max_exp_u4(v0.y)),
                  max(h1_e4m3_max_exp_u4(v0.z), h1_e4m3_max_exp_u4(v0.w)));
    em = max(em, max(max(h1_e4m3_max_exp_u4(v1.x), h1_e4m3_max_exp_u4(v1.y)),
                     max(h1_e4m3_max_exp_u4(v1.z), h1_e4m3_max_exp_u4(v1.w))));
    const int e_tot_loc = sc + max(int(em), 1);
    const int e_tot_max = max(e_tot_loc, simd_shuffle_xor(e_tot_loc, 1u));
    const int emax_rel = e_tot_max - sc;
    // Method D exact constant: biased FP32 exp = 148 - min(emax_rel, 147) (max_abs=120 <= 127, 0/4,698 diffs!)
    const float scale = as_type<float>(uint(148 - min(emax_rel, 147)) << 23u);
    threadgroup uint4* dst_u4 = tg + tid * 2u;
    dst_u4[0] = uint4(h1_unpack_x4_i8_hwrint(v0.x, scale), h1_unpack_x4_i8_hwrint(v0.y, scale),
                      h1_unpack_x4_i8_hwrint(v0.z, scale), h1_unpack_x4_i8_hwrint(v0.w, scale));
    dst_u4[1] = uint4(h1_unpack_x4_i8_hwrint(v1.x, scale), h1_unpack_x4_i8_hwrint(v1.y, scale),
                      h1_unpack_x4_i8_hwrint(v1.z, scale), h1_unpack_x4_i8_hwrint(v1.w, scale));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 x = dst_u4[0] ^ dst_u4[1];
    O[tid] = int(x.x ^ x.y ^ x.z ^ x.w) + e_tot_max;
}
