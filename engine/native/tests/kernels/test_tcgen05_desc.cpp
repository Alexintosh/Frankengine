// Host-side bit-exact verification of sm_100a / sm_103a tcgen05 UMMA descriptors and swizzle layouts
// against the PTX ISA 8.7+ / CUTLASS SM100 specification. Runs on CPU with zero GPU requirement.
#include "kernels/common/tcgen05.cuh"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace ingine::kernels::tcgen05;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

uint32_t bits32(uint32_t v, int lo, int width) {
  return (v >> lo) & ((1u << width) - 1u);
}

uint64_t bits64(uint64_t v, int lo, int width) {
  return (v >> lo) & ((1ull << width) - 1ull);
}

// Reference CuTe Swizzle<B, M=4, S=3>: XORs bits [7, 7+B) into bits [4, 4+B).
int cute_swizzle_ref(int B, int offset) {
  const int mask = ((1 << B) - 1) << 7;
  return offset ^ ((offset & mask) >> 3);
}

void test_swizzles() {
  // SWIZZLE_32B (B=1): 128 rows x 2 chunks of 16B = 4096B
  {
    std::array<bool, 128 * 2> seen{};
    for (int r = 0; r < 128; ++r) {
      for (int c = 0; c < 2; ++c) {
        const int off = r * 32 + c * 16;
        const int ref = cute_swizzle_ref(1, off);
        const int got = swz32(r, c);
        check(got == ref, "swz32 matches CuTe Swizzle<1,4,3>");
        check((got & 15) == 0 && got >= 0 && got < 4096, "swz32 bounds");
        seen[got >> 4] = true;
      }
    }
    for (bool s : seen) check(s, "swz32 bijective");
  }

  // SWIZZLE_64B (B=2): 128 rows x 4 chunks of 16B = 8192B
  {
    std::array<bool, 128 * 4> seen{};
    for (int r = 0; r < 128; ++r) {
      for (int c = 0; c < 4; ++c) {
        const int off = r * 64 + c * 16;
        const int ref = cute_swizzle_ref(2, off);
        const int got = swz64(r, c);
        check(got == ref, "swz64 matches CuTe Swizzle<2,4,3>");
        check((got & 15) == 0 && got >= 0 && got < 8192, "swz64 bounds");
        seen[got >> 4] = true;
      }
    }
    for (bool s : seen) check(s, "swz64 bijective");
  }

  // SWIZZLE_128B (B=3): 128 rows x 8 chunks of 16B = 16384B
  {
    std::array<bool, 128 * 8> seen{};
    for (int r = 0; r < 128; ++r) {
      for (int c = 0; c < 8; ++c) {
        const int off = r * 128 + c * 16;
        const int ref = cute_swizzle_ref(3, off);
        const int got = swz128(r, c);
        check(got == ref, "swz128 matches CuTe Swizzle<3,4,3>");
        check((got & 15) == 0 && got >= 0 && got < 16384, "swz128 bounds");
        seen[got >> 4] = true;
      }
    }
    for (bool s : seen) check(s, "swz128 bijective");
  }
}

void test_sf_layout() {
  // CUTLASS Sm1xxBlockScaledBasicChunk::SfKMajorAtom:
  //   Shape<Shape<32, 4>, 4> : Stride<Stride<16, 4>, 1>
  std::array<bool, 512> seen{};
  for (int r = 0; r < 128; ++r) {
    for (int sfk = 0; sfk < 4; ++sfk) {
      const int ref = (r % 32) * 16 + (r / 32) * 4 + sfk;
      const int got = sf_smem_byte(r, sfk);
      check(got == ref, "sf_smem_byte matches SfKMajorAtom");
      check(got >= 0 && got < 512, "sf_smem_byte bounds");
      seen[got] = true;
    }
  }
  for (bool s : seen) check(s, "sf_smem_byte bijective over 512B atom");
}

void test_smem_descriptors() {
  const uint64_t d128 = make_smem_desc_k_sw128(0x2000u);
  check(bits64(d128, 0, 14) == (0x2000u >> 4), "sw128 start_address");
  check(bits64(d128, 16, 14) == (16u >> 4), "sw128 lbo");
  check(bits64(d128, 32, 14) == (1024u >> 4), "sw128 sbo");
  check(bits64(d128, 46, 2) == 1u, "sw128 version == 1");
  check(bits64(d128, 49, 3) == 0u, "sw128 base_offset == 0");
  check(bits64(d128, 52, 1) == 0u, "sw128 lbo_mode == 0");
  check(bits64(d128, 61, 3) == 2u, "sw128 layout_type == SWIZZLE_128B (2)");

  const uint64_t d64 = make_smem_desc_k_sw64(0x1420u);
  check(bits64(d64, 0, 14) == (0x1420u >> 4), "sw64 start_address (+32B K subtile)");
  check(bits64(d64, 16, 14) == 1u, "sw64 lbo");
  check(bits64(d64, 32, 14) == (512u >> 4), "sw64 sbo");
  check(bits64(d64, 46, 2) == 1u, "sw64 version == 1");
  check(bits64(d64, 61, 3) == 4u, "sw64 layout_type == SWIZZLE_64B (4)");

  const uint64_t d32 = make_smem_desc_k_sw32(0x1000u);
  check(bits64(d32, 0, 14) == (0x1000u >> 4), "sw32 start_address");
  check(bits64(d32, 16, 14) == 1u, "sw32 lbo");
  check(bits64(d32, 32, 14) == (256u >> 4), "sw32 sbo");
  check(bits64(d32, 46, 2) == 1u, "sw32 version == 1");
  check(bits64(d32, 61, 3) == 6u, "sw32 layout_type == SWIZZLE_32B (6)");

  const uint64_t dutccp = make_smem_desc_utccp(0x3800u);
  check(bits64(dutccp, 0, 14) == (0x3800u >> 4), "utccp start_address");
  check(bits64(dutccp, 16, 14) == 1u, "utccp lbo");
  check(bits64(dutccp, 32, 14) == (128u >> 4), "utccp sbo");
  check(bits64(dutccp, 46, 2) == 1u, "utccp version == 1");
  check(bits64(dutccp, 61, 3) == 0u, "utccp layout_type == SWIZZLE_NONE (0)");
}

void test_instruction_descriptors() {
  // Dense FP8 E4M3 128x128
  const uint32_t fp8 = make_idesc_f8_e4m3(128, 128);
  check(bits32(fp8, 4, 2) == 1u, "fp8 c_format == F32 (1)");
  check(bits32(fp8, 7, 3) == 0u, "fp8 a_format == E4M3 (0)");
  check(bits32(fp8, 10, 3) == 0u, "fp8 b_format == E4M3 (0)");
  check(bits32(fp8, 15, 1) == 0u && bits32(fp8, 16, 1) == 0u, "fp8 K-major");
  check(bits32(fp8, 17, 6) == 16u, "fp8 n_dim == 128>>3");
  check(bits32(fp8, 24, 5) == 8u, "fp8 m_dim == 128>>4");

  // Dense BF16 128x64
  const uint32_t bf16 = make_idesc_bf16(128, 64);
  check(bits32(bf16, 4, 2) == 1u, "bf16 c_format == F32 (1)");
  check(bits32(bf16, 7, 3) == 1u, "bf16 a_format == BF16 (1)");
  check(bits32(bf16, 10, 3) == 1u, "bf16 b_format == BF16 (1)");
  check(bits32(bf16, 17, 6) == 8u, "bf16 n_dim == 64>>3");
  check(bits32(bf16, 24, 5) == 8u, "bf16 m_dim == 128>>4");

  // Block-scaled NVFP4 128x{16, 32, 64}
  for (int N : {16, 32, 64}) {
    const uint32_t nvf4 = make_idesc_nvfp4(128, N);
    check(bits32(nvf4, 4, 2) == 0u, "nvfp4 b_sf_id == 0");
    check(bits32(nvf4, 7, 3) == 1u, "nvfp4 a_format == MXF4::E2M1 (1)");
    check(bits32(nvf4, 10, 3) == 1u, "nvfp4 b_format == MXF4::E2M1 (1)");
    check(bits32(nvf4, 17, 6) == static_cast<uint32_t>(N >> 3), "nvfp4 n_dim");
    check(bits32(nvf4, 23, 1) == 0u, "nvfp4 scale_format == UE4M3 (0)");
    check(bits32(nvf4, 24, 5) == 8u, "nvfp4 m_dim == 128>>4");
    check(bits32(nvf4, 29, 2) == 0u, "nvfp4 a_sf_id == 0");
    check(bits32(nvf4, 31, 1) == 0u, "nvfp4 k_size == 0 (K=64)");
  }

  // Block-scaled MXFP8 128x{16, 32, 64} across all 4 scale-factor byte lanes
  for (int N : {16, 32, 64}) {
    for (uint32_t sf = 0; sf < 4; ++sf) {
      const uint32_t mxf8 = make_idesc_mxfp8(128, N, sf, sf);
      check(bits32(mxf8, 4, 2) == sf, "mxfp8 b_sf_id");
      check(bits32(mxf8, 7, 3) == 0u, "mxfp8 a_format == E4M3 (0)");
      check(bits32(mxf8, 10, 3) == 0u, "mxfp8 b_format == E4M3 (0)");
      check(bits32(mxf8, 17, 6) == static_cast<uint32_t>(N >> 3), "mxfp8 n_dim");
      check(bits32(mxf8, 23, 1) == 1u, "mxfp8 scale_format == UE8M0 (1)");
      check(bits32(mxf8, 24, 5) == 8u, "mxfp8 m_dim == 128>>4");
      check(bits32(mxf8, 29, 2) == sf, "mxfp8 a_sf_id");
      check(bits32(mxf8, 31, 1) == 0u, "mxfp8 k_size == 0 (K=32)");
    }
  }

  // TMEM address encoding
  check(tmem_addr(64, 0) == 64u, "tmem_addr lane 0");
  check(tmem_addr(32, 96) == ((96u << 16) | 32u), "tmem_addr lane 96 col 32");
}

}  // namespace

int main() {
  test_swizzles();
  test_sf_layout();
  test_smem_descriptors();
  test_instruction_descriptors();
  if (g_failures != 0) {
    std::fprintf(stderr, "test_tcgen05_desc: %d failures\n", g_failures);
    return 1;
  }
  std::printf("test_tcgen05_desc: PASS\n");
  return 0;
}
