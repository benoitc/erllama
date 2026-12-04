// Include the pinned streaming checker's translation unit to exercise its real
// tensor and zero-padding boundaries on the CPU without opening a CUDA device.
#include "loader/devimage.cpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

struct Verdict {
    uint64_t bytes = 0, nonzero = 0;
    size_t nbad = 0;
    bool complete = false;
    std::string bad;
    double seconds = 0;
};

// Streams the canonical pack file through the Checker without modifying it.
// `gap` zero bytes are injected at file offset `gap_at` (the padded fixture),
// stream positions in `flips` have one bit toggled, and feeding stops at
// stream position `limit` (the truncated input).
Verdict run(const std::string &path, const std::vector<g6::Entry> &entries, uint64_t gap_at, uint64_t gap,
            const std::vector<uint64_t> &flips, uint64_t limit) {
    g6::Checker checker(entries);
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("pack open failed");
    std::vector<uint8_t> chunk(8 << 20), zeros;
    Verdict v;
    uint64_t stream = 0, file = 0;
    auto feed = [&](uint8_t *p, size_t n) {
        if (stream >= limit) return;
        n = static_cast<size_t>(std::min<uint64_t>(n, limit - stream));
        for (const auto pos : flips) {
            if (pos >= stream && pos < stream + n) p[pos - stream] ^= 1;
        }
        checker.feed(p, n);
        stream += n;
    };
    const auto begin = std::chrono::steady_clock::now();
    while (input.read(reinterpret_cast<char *>(chunk.data()), chunk.size()) || input.gcount()) {
        const auto count = static_cast<size_t>(input.gcount());
        size_t head = count;
        if (gap && gap_at >= file && gap_at < file + count) head = static_cast<size_t>(gap_at - file);
        feed(chunk.data(), head);
        if (head != count) {
            zeros.assign(gap, 0);
            feed(zeros.data(), zeros.size());
            feed(chunk.data() + head, count - head);
        }
        file += count;
    }
    if (!input.eof()) throw std::runtime_error("pack read failed");
    v.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    v.bytes = stream;
    v.nbad = checker.nbad;
    v.nonzero = checker.nonzero;
    v.complete = checker.complete();
    v.bad = checker.bad;
    return v;
}

void expect(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(std::string("unexpected verdict: ") + what);
}

}  // namespace

int main(int argc, char **argv) try {
    const std::string mode = argc == 3 ? argv[2] : "";
    if (mode != "intact" && mode != "corrupt" && mode != "truncate" && mode != "padded" && mode != "padded-dirty") {
        throw std::runtime_error("usage: verify <rank pack prefix> <intact|corrupt|truncate|padded|padded-dirty>");
    }
    const std::string prefix = argv[1];
    g6::Pack pack;
    std::string error;
    if (!pack.open_manifest(prefix + ".manifest.json", error)) throw std::runtime_error(error);
    const auto &entries = pack.entries();
    if (entries.size() != 5) throw std::runtime_error("expected five tensors");

    // Real padding is any byte outside a tensor: before the first, between two, or after the last.
    std::vector<uint64_t> middles;
    uint64_t previous_end = 0, real_padding = UINT64_MAX;
    for (const auto &entry : entries) {
        if (!entry.nbytes) throw std::runtime_error("empty tensor");
        if (entry.offset < previous_end) throw std::runtime_error("overlapping tensors");
        if (real_padding == UINT64_MAX && entry.offset > previous_end) real_padding = previous_end;
        middles.push_back(entry.offset + entry.nbytes / 2);
        previous_end = entry.offset + entry.nbytes;
    }
    if (pack.bytes() < previous_end) throw std::runtime_error("manifest shorter than its tensors");
    if (real_padding == UINT64_MAX && pack.bytes() > previous_end) real_padding = previous_end;
    const bool has_padding = real_padding != UINT64_MAX;

    const std::string path = prefix + ".pack";
    const uint64_t all = UINT64_MAX;
    Verdict v;
    if (mode == "intact") {
        v = run(path, entries, 0, 0, {}, all);
        expect(v.complete && v.bytes == pack.bytes(), "incomplete pack");
        expect(v.nbad == 0 && v.nonzero == 0, "valid pack rejected");
    } else if (mode == "corrupt") {
        auto flips = middles;
        if (has_padding) flips.push_back(real_padding);
        v = run(path, entries, 0, 0, flips, all);
        expect(v.complete && v.bytes == pack.bytes(), "incomplete pack");
        expect(v.nbad == entries.size(), "a corrupted tensor passed");
        for (const auto &entry : entries) expect(v.bad.find(entry.name) != std::string::npos, "missing tensor failure");
        expect(v.nonzero == (has_padding ? 1u : 0u), "padding verdict");
    } else if (mode == "truncate") {
        v = run(path, entries, 0, 0, {}, middles.back());
        expect(!v.complete, "truncated pack reported complete");
        expect(v.bytes == middles.back() && v.nbad == 0 && v.nonzero == 0, "truncated prefix verdict");
    } else {
        // The same tensors and manifest digests with one page of padding
        // inserted before the second tensor: every later entry moves by it.
        const uint64_t gap = 4096, at = entries[1].offset;
        std::vector<g6::Entry> shifted(entries.begin(), entries.end());
        for (size_t i = 1; i < shifted.size(); ++i) shifted[i].offset += gap;
        const bool dirty = mode == "padded-dirty";
        v = run(path, shifted, at, gap, dirty ? std::vector<uint64_t>{at + gap / 2} : std::vector<uint64_t>{}, all);
        expect(v.complete && v.bytes == pack.bytes() + gap, "incomplete padded stream");
        expect(v.nbad == 0, "padded tensors rejected");
        expect(v.nonzero == (dirty ? 1u : 0u), "padding verdict");
    }
    std::cout << mode << "," << v.bytes << "," << entries.size() << "," << v.nbad << "," << v.nonzero << ","
              << (v.complete ? 1 : 0) << "," << (has_padding ? 1 : 0) << "," << std::fixed << std::setprecision(6)
              << v.seconds << "\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
