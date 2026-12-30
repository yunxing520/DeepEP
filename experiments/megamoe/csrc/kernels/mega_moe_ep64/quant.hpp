#pragma once

#include "layout.hpp"
#include "kernels/mega_moe/epilogue/activation/swiglu_activation.hpp"
#include "kernels/mega_moe_common/epilogue/quant/mx_quant_compute_scale.hpp"
#include "kernels/mega_moe_common/epilogue/quant/mxfp4_quant.hpp"

namespace MegaMoeImpl::EP64 {
// Four consecutive FP32 vector registers form one Sylvester block. Each
// Stockham step extracts all even/odd pairs, then concatenates sums and differences.
__simd_vf__ inline void rotate256(__ubuf__ bfloat16_t* input, uint16_t blocks)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t i = 0; i < blocks; ++i) {
        __ubuf__ bfloat16_t* block = input + i * 256;
        RegTensor<float> a, b, c, d, e0, e1, o0, o1;
        RegTensor<bfloat16_t> x0, x1, x2, x3;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x0, block);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x1, block + 64);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x2, block + 128);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x3, block + 192);
        Cast<float, bfloat16_t, Activation::CAST_INPUT_TO_FP32>(a, x0, mask);
        Cast<float, bfloat16_t, Activation::CAST_INPUT_TO_FP32>(b, x1, mask);
        Cast<float, bfloat16_t, Activation::CAST_INPUT_TO_FP32>(c, x2, mask);
        Cast<float, bfloat16_t, Activation::CAST_INPUT_TO_FP32>(d, x3, mask);
        for (uint16_t stage = 0; stage < 8; ++stage) {
            DeInterleave(e0, o0, a, b);
            DeInterleave(e1, o1, c, d);
            Add(a, e0, o0, mask);
            Add(b, e1, o1, mask);
            Sub(c, e0, o0, mask);
            Sub(d, e1, o1, mask);
        }
        Muls(a, a, 0.0625f, mask);
        Muls(b, b, 0.0625f, mask);
        Muls(c, c, 0.0625f, mask);
        Muls(d, d, 0.0625f, mask);
        Cast<bfloat16_t, float, Activation::CAST_FP32_TO_BF16>(x0, a, mask);
        Cast<bfloat16_t, float, Activation::CAST_FP32_TO_BF16>(x1, b, mask);
        Cast<bfloat16_t, float, Activation::CAST_FP32_TO_BF16>(x2, c, mask);
        Cast<bfloat16_t, float, Activation::CAST_FP32_TO_BF16>(x3, d, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(block, x0, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(block + 64, x1, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(block + 128, x2, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(block + 192, x3, mask);
    }
}

// RNE can turn a small negative input into -0. The reference encoder
// assigns zero the positive nibble even when the source has its sign bit set.
__simd_vf__ inline void canonicalizeZero(__ubuf__ uint8_t* bytes, uint16_t vectors)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<uint8_t> packed, lo, hi, lowMask, highMask, negativeLow, negativeHigh, zero;
    Duplicate(lowMask, uint8_t(15));
    Duplicate(highMask, uint8_t(240));
    Duplicate(negativeLow, uint8_t(8));
    Duplicate(negativeHigh, uint8_t(128));
    Duplicate(zero, uint8_t(0));
    for (uint16_t i = 0; i < vectors; ++i) {
        MaskReg lowZero, highZero;
        LoadAlign(packed, bytes + i * 256);
        And(lo, packed, lowMask, mask);
        And(hi, packed, highMask, mask);
        Compare<uint8_t, AscendC::CMPMODE::EQ>(lowZero, lo, negativeLow, mask);
        Compare<uint8_t, AscendC::CMPMODE::EQ>(highZero, hi, negativeHigh, mask);
        Select(lo, zero, lo, lowZero);
        Select(hi, zero, hi, highZero);
        Or(packed, lo, hi, mask);
        StoreAlign(bytes + i * 256, packed, mask);
    }
}

// MTE3 advances by one 32-byte UB block for each 8-byte scale write.
// Place each pair of scale words at the front of a block using two gathers.
__simd_vf__ inline void padScales(__ubuf__ int32_t* src, __ubuf__ int32_t* dst)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<int32_t, MaskPattern::ALL>();
    RegTensor<int32_t> words, lane, row, word, index, padded;
    LoadAlign(words, src);
    Arange(lane, 0);
    ShiftRights(row, lane, int16_t(3), mask);
    ShiftLefts(row, row, int16_t(1), mask);
    Duplicate(word, 1);
    And(word, lane, word, mask);
    Add(index, row, word, mask);
    Gather(padded, words, reinterpret_cast<RegTensor<uint32_t>&>(index));
    StoreAlign(dst, padded, mask);
    Adds(index, index, 16, mask);
    Gather(padded, words, reinterpret_cast<RegTensor<uint32_t>&>(index));
    StoreAlign(dst + 64, padded, mask);
}

// Each FC1 pair yields one independent H256 group per valid row.
// At most 16 rows fit one vector of 128 scale exponents.
constexpr uint32_t QuantRows = 16;
constexpr uint32_t ScalePerBlock = Rotation / ScaleGroup;
static_assert(QuantRows * ScalePerBlock == 128);

__aicore__ inline void rotateQuantH256(AscendC::LocalTensor<bfloat16_t> input, uint16_t rows,
                                      GM_ADDR data, GM_ADDR scales)
{
    using namespace AscendC;
    auto* src = reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr());
    auto packed = ub<uint8_t>(16384, QuantRows * Rotation / 2);
    auto sf = ub<uint8_t>(20480, 256);
    auto* peak = reinterpret_cast<__ubuf__ uint16_t*>(20992);
    auto* inverse = reinterpret_cast<__ubuf__ uint16_t*>(21504);
    asc_vf_call<rotate256>(src, rows);
    PipeBarrier<PIPE_V>();
    MxQuant::ComputeGroupMaxExp(src, peak, rows * Rotation, rows);
    PipeBarrier<PIPE_V>();
    MxQuant::ComputeMxScale<fp4x2_e2m1_t>(peak, reinterpret_cast<__ubuf__ uint16_t*>(sf.GetPhyAddr()),
                                          inverse, rows * ScalePerBlock, 1);
    PipeBarrier<PIPE_V>();
    auto padded = ub<uint8_t>(22528, QuantRows * 32);
    asc_vf_call<padScales>(reinterpret_cast<__ubuf__ int32_t*>(sf.GetPhyAddr()),
                           reinterpret_cast<__ubuf__ int32_t*>(padded.GetPhyAddr()));
    fence<HardEvent::V_MTE3>();
    DataCopyPad(gm<uint8_t>(scales), padded,
                DataCopyExtParams{rows, ScalePerBlock, 0, I / ScaleGroup - ScalePerBlock, 0});
    PipeBarrier<PIPE_V>();
    MxQuant::QuantizeMxFp4Data<fp4x2_e2m1_t>(src, inverse,
        reinterpret_cast<__ubuf__ int8_t*>(packed.GetPhyAddr()), rows * Rotation, rows);
    PipeBarrier<PIPE_V>();
    asc_vf_call<canonicalizeZero>(reinterpret_cast<__ubuf__ uint8_t*>(packed.GetPhyAddr()),
                                  static_cast<uint16_t>((rows + 1) / 2));
    fence<HardEvent::V_MTE3>();
    DataCopyPad(gm<uint8_t>(data), packed, DataCopyExtParams{rows, Rotation / 2, 0, (I - Rotation) / 2, 0});
    fence<HardEvent::MTE3_V>();
}

constexpr AscendC::Reg::CastTrait RoundInt = {AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait ExpandInt = {AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

// Load only the experts selected by this token. The first row initializes
// the register accumulator, and the peak is reduced before spilling the sum.
__simd_vf__ inline void foldPeak(__ubuf__ bfloat16_t* rows, __ubuf__ float* coefficients,
                                uint16_t count, __ubuf__ float* sum)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> peak, value, weight, acc;
    RegTensor<bfloat16_t> src;
    Duplicate(peak, 0.f);
    for (uint16_t i = 0; i < H / 64; ++i) {
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(src, rows + i * 64);
        Cast<float, bfloat16_t, Activation::CAST_INPUT_TO_FP32>(value, src, mask);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, coefficients);
        Mul(acc, value, weight, mask);
        for (uint16_t j = 1; j < count; ++j) {
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(src, rows + j * H + i * 64);
            Cast<float, bfloat16_t, Activation::CAST_INPUT_TO_FP32>(value, src, mask);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, coefficients + j);
            Mul(value, value, weight, mask);
            Add(acc, acc, value, mask);
        }
        StoreAlign(sum + i * 64, acc, mask);
        Abs(value, acc, mask);
        Max(peak, peak, value, mask);
    }
    StoreAlign(sum + H, peak, mask);
}

// Scale belongs to the full FP32 contribution of one expert rank for one token.
// Keep the original zero scale in the trailer, clamp only the divisor.
__simd_vf__ inline void encode(__ubuf__ float* sum, __ubuf__ int8_t* packet)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> peak, value, scale, divisor;
    LoadAlign(peak, sum + H);
    ReduceMax(peak, peak, mask);
    Duplicate(peak, peak, mask);
    Duplicate(divisor, 127.f);
    Div(scale, peak, divisor, mask);
    uint32_t trailer = 16;
    auto trailerMask = UpdateMask<float>(trailer);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(packet + H), scale, trailerMask);
    Maxs(divisor, scale, 1.e-30f, mask);
    for (uint16_t i = 0; i < H / 64; ++i) {
        RegTensor<int32_t> q;
        LoadAlign(value, sum + i * 64);
        Div(value, value, divisor, mask);
        Maxs(value, value, -127.f, mask);
        Mins(value, value, 127.f, mask);
        Cast<int32_t, float, RoundInt>(q, value, mask);
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(packet + i * 64, reinterpret_cast<RegTensor<int8_t>&>(q), mask);
    }
}

// Accumulate in ascending owner order in registers and round once to BF16.
__simd_vf__ inline void decodeFold(__ubuf__ int8_t* packets, uint16_t count, __ubuf__ bfloat16_t* output)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> scale, value, acc;
    for (uint16_t i = 0; i < H / 64; ++i) {
        Duplicate(acc, 0.f);
        for (uint16_t j = 0; j < count; ++j) {
            auto* packet = packets + j * PacketBytes;
            RegTensor<int32_t> q;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale, reinterpret_cast<__ubuf__ float*>(packet + H));
            LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(reinterpret_cast<RegTensor<int8_t>&>(q), packet + i * 64);
            ShiftLefts(q, q, static_cast<int16_t>(24), mask);
            ShiftRights(q, q, static_cast<int16_t>(24), mask);
            Cast<float, int32_t, ExpandInt>(value, q, mask);
            Mul(value, value, scale, mask);
            Add(acc, acc, value, mask);
        }
        RegTensor<bfloat16_t> result;
        Cast<bfloat16_t, float, Activation::CAST_FP32_TO_BF16>(result, acc, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + i * 64, result, mask);
    }
}
}  // namespace MegaMoeImpl::EP64
