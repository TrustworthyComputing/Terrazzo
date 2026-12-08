#include "gl/parameters/gl_device_parameter_generation.hpp"
#include "operations/keyswitch/gl_keyswitch_driver.hpp"
#include "runtime/gl_device_memory.hpp"

namespace cuda_gl {

namespace {

constexpr size_t kGlKsMaxLimbBatches = 16;

}  // namespace

template <typename Part>
GLKeyswitchKey::GLKeyswitchKey(
    const GLNTTTables& tables, const GLKeyswitchGeometry& geom,
    const std::vector<const Part*>& parts,
    const std::vector<size_t>& key_index_of_position,
    GLDeviceBuffer destination)
    : digit_count_(geom.digit_count()), qp_count_(geom.qp_count()),
      plane_words_(tables.phi() * tables.n() *
          (std::is_same_v<Part, GLHybridSwitchKeyPart3D> ? tables.n() : 1)),
      storage_qp_count_(geom.qp_count()), key_index_(key_index_of_position) {
    constexpr bool big = std::is_same_v<Part, GLHybridSwitchKeyPart3D>;
    if (parts.size() != digit_count_ || key_index_.size() != qp_count_)
        throw std::invalid_argument("GLKeyswitchKey: invalid part count/key index map");
    seeded_ = !parts.empty() && parts[0]->a_seed.active;
    if (seeded_) seed_ = parts[0]->a_seed;
    comp_count_ = seeded_ ? 1 : 2;
    const size_t n = tables.n(), phi = tables.phi();
    const size_t plane_count = digit_count_ * qp_count_ * comp_count_ * 2;
    storage_bytes_ = plane_count * plane_words_ * sizeof(int32_t);
    owns_storage_ = !destination;
    storage_owner_ = destination ? std::move(destination)
        : gl_device_make_buffer(storage_bytes_, cudaStreamPerThread);
    storage_ = static_cast<int32_t*>(storage_owner_.get());

    using Poly = std::remove_cv_t<std::remove_reference_t<decltype(parts[0]->b_qp[0])>>;
    std::vector<std::tuple<const Poly*, const GLHostMont*, size_t>> sources;
    sources.reserve(plane_count);
    for (const Part* part : parts) {
        for (size_t pos = 0; pos < qp_count_; ++pos) {
            const size_t kidx = key_index_[pos];
            if (kidx >= part->a_qp.size() || kidx >= part->b_qp.size())
                throw std::invalid_argument("GLKeyswitchKey: key index out of range");
            for (size_t comp = 0; comp < comp_count_; ++comp) {
                const auto& poly = comp == 0 ? part->b_qp[kidx] : part->a_qp[kidx];
                if constexpr (big) {
                    if (poly.n != n || poly.phi_p != phi)
                        throw std::invalid_argument("GLKeyswitchKey: key plane shape mismatch");
                } else if (poly.u.n != n || poly.u.phi_p != phi) {
                    throw std::invalid_argument("GLKeyswitchKey: key plane shape mismatch");
                }
                for (size_t uv = 0; uv < 2; ++uv)
                    sources.emplace_back(&poly, &tables.host_mont(geom.table_limb(pos)), uv);
            }
        }
    }
    const size_t chunk_planes = big ? std::min(plane_count, size_t{16}) : plane_count;
    const size_t chunk_bytes = chunk_planes * plane_words_ * sizeof(int32_t);
    const std::shared_ptr<void> pinned = big ? gl_device_pinned_host(chunk_bytes) : nullptr;
    std::vector<int32_t> pageable(pinned ? 0 : chunk_planes * plane_words_);
    int32_t* staging = pinned ? static_cast<int32_t*>(pinned.get()) : pageable.data();
    for (size_t first = 0; first < plane_count; first += chunk_planes) {
        const size_t count = std::min(chunk_planes, plane_count - first);
        if constexpr (big) {
            #pragma omp parallel for
            for (size_t task = 0; task < count * n; ++task) {
                const size_t plane = task / n, column = task % n;
                const auto& [poly, mont, uv] = sources[first + plane];
                const auto& half = uv == 0 ? poly->u_slices : poly->v_slices;
                int32_t* output = staging + plane * plane_words_;
                for (size_t wb = 0; wb < phi; wb += 16)
                    for (size_t i = 0; i < n; ++i)
                        for (size_t w = wb; w < std::min(wb + 16, phi); ++w) {
                            const size_t x = seeded_ ? i : column, y = seeded_ ? column : i;
                            output[seeded_ ? (y * phi + w) * n + x : (w * n + x) * n + y] =
                                gl_host_to_mont_centered(half[y].data[x * phi + w], *mont);
                        }
            }
        }
        else {
            const auto materialize_plane = [&](size_t plane) {
                const auto& [poly, mont, uv] = sources[first + plane];
                const auto& half = uv == 0 ? poly->u : poly->v;
                int32_t* output = staging + plane * plane_words_;
                for (size_t index = 0; index < plane_words_; ++index)
                    output[index] = gl_host_to_mont_centered(
                        half.data[(index % n) * phi + index / n], *mont);
            };
#pragma omp parallel for
            for (size_t plane = 0; plane < count; ++plane) materialize_plane(plane);
        }
        GL_CUDA_CHECK(cudaMemcpy(storage_ + first * plane_words_, staging,
            count * plane_words_ * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
}

template GLKeyswitchKey::GLKeyswitchKey(
    const GLNTTTables&, const GLKeyswitchGeometry&,
    const std::vector<const GLHybridSwitchKeyPart*>&, const std::vector<size_t>&, GLDeviceBuffer);
template GLKeyswitchKey::GLKeyswitchKey(
    const GLNTTTables&, const GLKeyswitchGeometry&,
    const std::vector<const GLHybridSwitchKeyPart3D*>&, const std::vector<size_t>&, GLDeviceBuffer);

GLKeyswitchKey::GLKeyswitchKey(
    const GLKeyswitchKey& src,
    size_t digit_count,
    const std::vector<size_t>& src_position_of_position)
    : digit_count_(digit_count),
      qp_count_(src_position_of_position.size()),
      plane_words_(src.plane_words_),
      comp_count_(src.comp_count_),
      storage_qp_count_(src.storage_qp_count_),
      src_position_(src_position_of_position),
      key_index_(src.key_index_),
      seeded_(src.seeded_),
      seed_(src.seed_),
      owns_storage_(false),
      storage_owner_(src.storage_owner_),
      storage_(src.storage_),
      storage_bytes_(src.storage_bytes_) {
    gl_device_require(digit_count_ != 0 && !(digit_count_ > src.digit_count_),
        "GLKeyswitchKey: view digit count exceeds the source key");
    gl_device_require(storage_ != nullptr,
        "GLKeyswitchKey: view of an empty key");
    for (const size_t pos : src_position_) {
        gl_device_require(pos < storage_qp_count_,
            "GLKeyswitchKey: view position outside the source key");
    }
}

GLKeyswitchKey::~GLKeyswitchKey() = default;

const int32_t* GLKeyswitchKey::plane(size_t digit,
                                       size_t pos,
                                       size_t comp,
                                       size_t part) const {
    if (comp >= comp_count_) return nullptr;
    const size_t storage_pos = src_position_.empty() ? pos : src_position_[pos];
    return storage_ +
        (((digit * storage_qp_count_ + storage_pos) * comp_count_ + comp) * 2 + part) * plane_words_;
}

GLWBsgsKeyView GLWRotationKeys::view() const {
    return {full_storage_, plane_words_, qp_count_, digit_count_, baby_step_count_,
            static_cast<uint32_t>(storage_index_for_rotation(1))};
}

GLWRotationKeys::GLWRotationKeys(
    const GLNTTTables& tables,
    const GLKeyswitchGeometry& geom,
    size_t baby_step_count,
    const std::vector<uint16_t>& rotation_steps,
    const std::vector<const MyVector<GLHybridSwitchKeyPart>*>& rotation_keys,
    const std::vector<size_t>& key_index_of_position)
    : rotation_count_(rotation_keys.size()),
      baby_step_count_(baby_step_count),
      digit_count_(geom.digit_count()),
      qp_count_(geom.qp_count()),
      p_count_(geom.p_count()),
      phi_(tables.phi()),
      plane_words_(tables.n() * tables.phi()),
      table_limbs_(geom.qp_count()) {
    rotation_storage_index_.fill(std::numeric_limits<uint16_t>::max());
    gl_device_require(rotation_count_ != 0 && rotation_steps.size() == rotation_count_ &&
        gl_device_w_bsgs_baby_supported(phi_, baby_step_count_), "GLWRotationKeys: invalid W BSGS key shape");
    for (size_t i = 0; i < rotation_steps.size(); ++i) {
        const size_t step = rotation_steps[i];
        gl_device_require(step != 0 && step < phi_ &&
            rotation_storage_index_[step] == std::numeric_limits<uint16_t>::max(),
            "GLWRotationKeys: invalid or duplicate rotation step");
        rotation_storage_index_[step] = static_cast<uint16_t>(i);
    }
    for (size_t step = 1; step < baby_step_count_; ++step) {
        gl_device_require(rotation_storage_index_[step] != std::numeric_limits<uint16_t>::max(),
            "GLWRotationKeys: missing BSGS baby rotation");
        gl_device_require(step == 1 || rotation_storage_index_[step] == rotation_storage_index_[step - 1] + 1,
            "GLWRotationKeys: BSGS baby rotations must be contiguous");
    }
    for (size_t step = baby_step_count_; step < phi_;
         step += baby_step_count_) {
        gl_device_require(rotation_storage_index_[step] != std::numeric_limits<uint16_t>::max(),
            "GLWRotationKeys: missing BSGS giant rotation");
    }
    gl_device_require(digit_count_ != 0 && key_index_of_position.size() == qp_count_,
        "GLWRotationKeys: invalid key geometry");
    for (size_t pos = 0; pos < qp_count_; ++pos) {
        table_limbs_[pos] = geom.table_limb(pos);
    }

    gl_device_require(rotation_keys[0] && !rotation_keys[0]->empty() && !rotation_keys[0]->front().a_seed.active,
        "GLWRotationKeys: the W BSGS kernel reads materialized keys");
    const size_t words_per_rotation = digit_count_ * qp_count_ * 4 * plane_words_;
    if (rotation_count_ >
        std::numeric_limits<size_t>::max() / words_per_rotation) {
        throw std::overflow_error(
            "GLWRotationKeys: full int32 key size overflow");
    }
    full_words_ = rotation_count_ * words_per_rotation;
    full_storage_owner_ = gl_device_make_buffer(
        full_words_ * sizeof(int32_t), cudaStreamPerThread);
    full_storage_ = static_cast<int32_t*>(full_storage_owner_.get());

    full_rotation_keys_.reserve(rotation_count_);
    for (size_t rot = 0; rot < rotation_count_; ++rot) {
        const auto* family = rotation_keys[rot];
        gl_device_require(family != nullptr && !(family->size() < digit_count_),
            "GLWRotationKeys: incomplete W-rotation family");
        std::vector<const GLHybridSwitchKeyPart*> parts(digit_count_);
        for (size_t d = 0; d < digit_count_; ++d) {
            parts[d] = &(*family)[d];
        }
        full_rotation_keys_.push_back(std::make_unique<GLKeyswitchKey>(
            tables, geom, parts, key_index_of_position, GLDeviceBuffer(
                full_storage_owner_, full_storage_ + rot * words_per_rotation)));
    }
}

size_t GLWRotationKeys::position_for_table_limb(uint32_t limb) const {
    const auto it = std::find(table_limbs_.begin(), table_limbs_.end(), limb);
    gl_device_require(it != table_limbs_.end(),
        "GLWRotationKeys: requested level limb is absent from the max-level key");
    return static_cast<size_t>(it - table_limbs_.begin());
}

size_t GLWRotationKeys::storage_index_for_rotation(size_t step) const {
    gl_device_require(step != 0 && step < rotation_storage_index_.size() &&
        rotation_storage_index_[step] != std::numeric_limits<uint16_t>::max(),
        "GLWRotationKeys: requested rotation is absent from the BSGS key");
    return rotation_storage_index_[step];
}

std::unique_ptr<GLKeyswitchKey> GLWRotationKeys::full_key_for_rotation(
    size_t step, const GLKeyswitchGeometry& geom) const {
    std::vector<size_t> source_positions(geom.qp_count());
    for (size_t pos = 0; pos < geom.qp_count(); ++pos)
        source_positions[pos] = position_for_table_limb(geom.key_limb(pos));
    return std::make_unique<GLKeyswitchKey>(
        *full_rotation_keys_.at(storage_index_for_rotation(step)), geom.digit_count(), source_positions);
}

const int32_t* GLWRotationKeys::full_plane_for_rotation(
    size_t step, size_t digit, uint32_t limb, size_t comp, size_t part) const {
    return full_rotation_keys_[storage_index_for_rotation(step)]->plane(
        digit, position_for_table_limb(limb), comp, part);
}

GLWScalarDiagonals::GLWScalarDiagonals(const GLKeyswitchGeometry& geom,
                                       std::vector<int32_t> centered_montgomery_diagonals)
    : qp_count_(geom.qp_count()) {
    gl_device_require(centered_montgomery_diagonals.size() % (2 * qp_count_) == 0 && !centered_montgomery_diagonals.empty(),
        "GLWScalarDiagonals: diagonal table shape mismatch");
    storage_owner_ = gl_device_upload(centered_montgomery_diagonals.data(),
                                      centered_montgomery_diagonals.size() * sizeof(int32_t));
    storage_ = static_cast<int32_t*>(storage_owner_.get());
}

GLWScalarDiagonals::~GLWScalarDiagonals() = default;

std::unique_ptr<GLKeyswitchData> make_keyswitch_data(
    const GLNTTTables& tables, GLKeyswitchGeometry geom,
    GLScratchStack& workspace, size_t transient_budget, size_t tile_extent,
    size_t requested_limb_batches, bool big_output_accumulators,
    std::map<size_t, std::shared_ptr<GLKeyswitchTables>>* prepared,
    GLKeyswitchSprout sprout, bool galois_tiles) {
    std::unique_ptr<GLKeyswitchData> data(new GLKeyswitchData{tables, std::move(geom)});
    auto& im = *data;
    gl_device_require(tile_extent != 0 && tile_extent <= tables.n(),
        "keyswitch: invalid Y extent");
    im.tile_extent = tile_extent;
    im.elems = tables.n() * tables.phi() * tile_extent;
    const size_t qc = im.geometry.q_count();
    const size_t pc = im.geometry.p_count();
    const size_t qp = im.geometry.qp_count();
    const size_t digits = im.geometry.digit_count();
    const size_t sc = sprout.shadows.size();
    validate_keyswitch_geometry(tables, im.geometry, sc);

    im.big_output_accumulators = big_output_accumulators;
    if (sprout.sprout_bits != 0) {
        gl_device_require(sprout.sprout_bits <= 31 && sc <= kGlMaxShadows, "sprout keyswitch: invalid sprout or shadows");
        // The grafted bottom digit 2^sprout_bits U scales every keyswitch noise term by its excess over P.
        double excess_bits = static_cast<double>(sprout.sprout_bits);
        for (const uint32_t pos : im.geometry.digits[0]) excess_bits += std::log2(tables.modulus(im.geometry.q_limbs[pos]));
        for (const uint32_t limb : im.geometry.p_limbs) excess_bits -= std::log2(tables.modulus(limb));
        gl_device_require(excess_bits < 5.0, "sprout keyswitch: the grafted bottom digit exceeds the P bank");
        im.sprout_bits = sprout.sprout_bits;
        im.shadow_count = sc;
        im.fc = gl_make_shadow_crt_consts(tables, sprout.shadows, sprout.sprout_bits);
        im.inv_u = gl_inverse_mod_sprout(tables, keyswitch_digit_sources(im.geometry, 0), sprout.sprout_bits);
        im.u = im.inv_u;  // Newton inverse mod 2^64, masked to the sprout width
        for (int it = 0; it < 6; ++it) im.u *= 2 - im.inv_u * im.u;
        im.u &= im.fc.mask;
    }

    gl_device_require(!galois_tiles || (requested_limb_batches == 1 && sc == 0),
        "keyswitch: Galois tiles are one sprout-free limb batch");
    im.galois_tiles = galois_tiles;

    im.acc_planes = galois_tiles ? 0 : 4 * (big_output_accumulators ? pc : qp + im.shadow_count);
    const size_t conv_planes = big_output_accumulators ? 2 * qc : 4 * qc;
    im.src_planes = 2 * (qc + im.shadow_count);

    const size_t plane_bytes = im.elems * sizeof(int32_t);
    auto planes_at = [&](size_t limb_batches) {
        const size_t w = (qp + limb_batches - 1) / limb_batches;
        const size_t dig = 2 * digits * (w + im.shadow_count);
        return im.acc_planes + std::max(im.src_planes + dig, conv_planes);
    };
    size_t limb_batches = requested_limb_batches;
    if (limb_batches == 0) {
        limb_batches = 1;
        while (limb_batches < kGlKsMaxLimbBatches &&
               planes_at(limb_batches) * plane_bytes > transient_budget) {
            ++limb_batches;
        }
    }
    im.limb_batches = std::max<size_t>(1, std::min(limb_batches, qp));
    im.batch_positions = (qp + im.limb_batches - 1) / im.limb_batches;
    size_t smallest = qc;
    for (const auto& digit : im.geometry.digits) smallest = std::min(smallest, digit.size());
    im.dig_stride = im.batch_positions + im.shadow_count - (galois_tiles ? smallest : 0);
    const size_t dig_planes = 2 * digits * im.dig_stride;
    size_t region_planes;
    if (conv_planes <= dig_planes) {
        im.conv_base = im.src_planes;
        region_planes = im.src_planes + dig_planes;
    } else {
        im.conv_base = 0;  // CONV aliases SRC + DIG (disjoint in time)
        region_planes =
            std::max(im.src_planes + dig_planes, conv_planes);
    }
    size_t arena_planes = im.acc_planes + region_planes;
    if (prepared) im.prepared = (*prepared)[im.limb_batches];
    if (!im.prepared) {
        im.prepared = make_keyswitch_tables(tables, im.geometry, im.limb_batches, im.batch_positions,
                                            sprout.shadows, sprout.sprout_bits);
        if (prepared) (*prepared)[im.limb_batches] = im.prepared;
    }
    im.rational_rescale_cache->survivor_tables = &im.prepared->survivor_tables;

    im.ws = &workspace;
    im.scratch_bytes = arena_planes * im.elems * sizeof(int32_t);
    return data;
}

size_t hoisted_keyswitch_workspace_bytes(
    const GLKeyswitchData& baby, const GLKeyswitchData& giant, size_t baby_step_count,
    const GLWRotationKeys& key) {
    gl_device_require(key.baby_step_count() == baby_step_count && baby.elems % giant.elems == 0,
        "W BSGS workspace: invalid base, key or tiles");
    const size_t nonzero_giants = baby.tables.phi() / baby_step_count - 1;
    const size_t extra_planes = 2 * (2 + nonzero_giants) * baby.geometry.qp_count();
    return std::max(baby.scratch_bytes, giant.scratch_bytes) + extra_planes * baby.elems * sizeof(int32_t);
}

void keyswitch_input_staging(
    GLKeyswitchData& im,
    std::vector<int32_t*>& u, std::vector<int32_t*>& v) {
    int32_t* base = im.ws->data(im.scratch_bytes);
    const size_t qc = im.geometry.q_count();
    if (im.big_output_accumulators) {
        u.assign(qc, nullptr);
        v.assign(qc, nullptr);
        for (size_t d = 0; d < im.geometry.digits.size(); ++d) {
            for (size_t i = 0; i < im.geometry.digits[d].size(); ++i) {
                const size_t pos = im.geometry.digits[d][i];
                u[pos] = src(im, base, d, 0, i);
                v[pos] = src(im, base, d, 1, i);
            }
        }
        return;
    }
    // A limb's keymult reads its own digit there before overwriting it.
    u.clear();
    v.clear();
    for (size_t z = 0; z < qc + im.shadow_count; ++z) {
        const size_t position = z < qc ? z : im.geometry.qp_count() + z - qc;
        u.push_back(acc(im, base, 2, position));
        v.push_back(acc(im, base, 3, position));
    }
}

GLScratch::GLScratch(GLScratchStack& stack, size_t bytes, cudaStream_t stream)
    : stack_(stack), outer_(stack.top_) {
    if (outer_ != nullptr) {
        gl_device_require<std::logic_error>(bytes <= outer_->bytes_,
            "GLScratch: a nested scope needs more than its enclosing scope holds");
        data_ = outer_->data_;
        bytes_ = outer_->bytes_;
    } else if (bytes != 0) {
        owner_ = gl_device_make_buffer(bytes, stream);
        data_ = static_cast<int32_t*>(owner_.get());
        bytes_ = bytes;
    }
    stack_.top_ = this;
}

GLScratch::~GLScratch() {
    if (stack_.top_ != this) {
        std::fprintf(stderr, "GLScratch: scopes ended out of order\n");
        std::abort();
    }
    stack_.top_ = outer_;
}

int32_t* GLScratchStack::data(size_t bytes) const {
    gl_device_require<std::logic_error>(top_ != nullptr && bytes <= top_->bytes_,
        "GLScratchStack: no live scope holds the requested scratch");
    return top_->data_;
}

}  // namespace cuda_gl
