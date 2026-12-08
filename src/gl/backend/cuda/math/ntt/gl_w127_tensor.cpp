#include "math/ntt/gl_w127_tensor.hpp"

#include "math/modarith.hpp"

namespace cuda_gl {

std::vector<uint32_t> gl_w127_table(uint32_t q, uint32_t zeta, uint32_t scale) {
    constexpr int H = 63, ginv = 85;  // 85 = 3^-1 mod 127, 3 a primitive root
    // The Rader kernel v_k = zeta^(3^-k); the blocks are (v_d +- v_{d+63}) / 2.
    uint64_t v[2 * H];
    for (int k = 0, e = 1; k < 2 * H; ++k, e = e * ginv % 127) v[k] = powmod(zeta, uint64_t(e), q);
    const uint64_t inv2 = (uint64_t(q) + 1) / 2 * scale % q;
    uint32_t words[2][4][128] = {};  // [half][byte plane][x]
    for (int h = 0; h < 2; ++h)
        for (int x = 0; x < 126; ++x) {  // negative wraps, negated in the negacyclic half
            const int d = x >= H ? x - H : x;
            uint64_t c = h ? (v[d] + q - v[d + H]) % q : (v[d] + v[d + H]) % q;
            if (h && x < H) c = (q - c) % q;
            c = c * inv2 % q;
            for (int l = 0; l < 4; ++l, c = (c << 8) % q) {
                int64_t b = c > q / 2 ? int64_t(c) - int64_t(q) : int64_t(c);
                for (int j = 0; j < 4; ++j) {
                    const int8_t byte = int8_t(b & 0xff);
                    words[h][j][x] |= uint32_t(uint8_t(byte)) << (8 * l);
                    b = (b - byte) >> 8;
                }
            }
        }
    std::vector<uint32_t> table;
    for (int h = 0; h < 2; ++h)
        for (int j = 0; j < 4; ++j)
            for (int x = 0; x < 128; ++x)
                table.push_back(words[h][j][x]), table.push_back(x < 120 ? words[h][j][x + 8] : 0);
    return table;
}

}  // namespace cuda_gl
