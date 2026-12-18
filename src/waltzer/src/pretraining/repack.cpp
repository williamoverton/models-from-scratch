// Offline conversion of frozen 8K streams. Python supplies Unicode classes and BPE ranks.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
using Id = uint16_t;
using Tokens = std::vector<Id>;
std::vector<std::string> pieces;
std::unordered_map<uint32_t, Id> ranks;
std::vector<uint8_t> classes;
Id old_eod, new_eod;

uint32_t key(Id a, Id b) { return (uint32_t(a) << 16) | b; }

// Merge in rank order, breaking overlapping ties from left to right. The linked
// indices avoid rescanning long runs such as whitespace and source code fences.
Tokens encode(std::string_view text) {
    using Candidate = std::pair<Id, size_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    Tokens ids(text.size());
    const size_t n = ids.size();
    std::vector<size_t> next(n), prev(n);
    auto offer = [&](size_t i, size_t j) {
        auto pair = ranks.find(key(ids[i], ids[j]));
        if (pair != ranks.end()) queue.emplace(pair->second, i);
    };
    for (size_t i = 0; i < n; ++i) {
        ids[i] = static_cast<uint8_t>(text[i]);
        prev[i] = i - 1;
        next[i] = i + 1;
        if (i) offer(i - 1, i);
    }
    while (!queue.empty()) {
        auto [rank, i] = queue.top();
        queue.pop();
        size_t j = next[i];
        if (j == n) continue;
        auto pair = ranks.find(key(ids[i], ids[j]));
        if (pair == ranks.end() || pair->second != rank) continue;
        ids[i] = rank;
        next[i] = next[j];
        next[j] = n;
        if (i) offer(prev[i], i);
        if (next[i] != n) {
            prev[next[i]] = i;
            offer(i, next[i]);
        }
    }
    size_t count = 0;
    for (size_t i = 0; i < n; i = next[i]) ids[count++] = ids[i];
    ids.resize(count);
    return ids;
}

// A bounded per-worker cache keeps common words off the merge heap.
struct Entry { std::string text; Tokens ids; };
void append(std::string_view text, Tokens& out) {
    if (text.empty()) return;
    if (text.size() == 1) {
        out.push_back(static_cast<uint8_t>(text[0]));
        return;
    }
    if (text.size() > 128) {
        auto ids = encode(text);
        out.insert(out.end(), ids.begin(), ids.end());
        return;
    }
    thread_local std::vector<Entry> cache(65536);
    auto& entry = cache[std::hash<std::string_view>{}(text) % cache.size()];
    if (entry.text != text) {
        entry.text = text;
        entry.ids = encode(text);
    }
    out.insert(out.end(), entry.ids.begin(), entry.ids.end());
}

// Match LEADING_SPACE exactly. A split can end with an incomplete UTF-8 character;
// retain its bytes rather than inserting replacement characters.
void document(std::string_view text, Tokens& out) {
    size_t start = 0;
    int previous = -1;
    for (size_t i = 0; i < text.size();) {
        size_t pos = i;
        uint32_t cp = uint8_t(text[i++]);
        if (cp >= 128) {
            int extra = cp < 224 ? 1 : cp < 240 ? 2 : 3;
            cp &= 0x7f >> (extra + 1);
            if (i + extra > text.size()) {
                append(text.substr(start, pos - start), out);
                for (; pos < text.size(); ++pos) out.push_back(uint8_t(text[pos]));
                return;
            }
            while (extra--) cp = (cp << 6) | (text[i++] & 63);
            if (cp >= classes.size()) throw std::runtime_error("Invalid Unicode scalar");
        }
        int kind = classes[cp];
        if (pos && (kind != previous || kind == 0)) {
            size_t boundary = pos - (kind == 1 && text[pos - 1] == ' ');
            append(text.substr(start, boundary - start), out);
            start = boundary;
        }
        previous = kind;
    }
    append(text.substr(start), out);
}
} // namespace

// Initialize once before starting threads. Each input batch ends at a document boundary.
extern "C" void configure(const char* bytes, const uint32_t* offsets, size_t count,
                          const Id* pairs, size_t merges, const uint8_t* kinds, Id from, Id to) {
    for (size_t i = 0; i < count; ++i)
        pieces.emplace_back(bytes + offsets[i], offsets[i + 1] - offsets[i]);
    for (size_t i = 0; i < merges; ++i)
        ranks.emplace(key(pairs[2*i], pairs[2*i+1]), 256 + i);
    classes.assign(kinds, kinds + 0x110000);
    old_eod = from;
    new_eod = to;
}

extern "C" int64_t convert(const Id* ids, size_t count, const Id** result) {
    try {
        thread_local Tokens out;
        out.clear();
        std::string text;
        for (size_t i = 0; i < count; ++i) {
            if (ids[i] == old_eod) {
                document(text, out);
                out.push_back(new_eod);
                text.clear();
            } else {
                if (ids[i] >= pieces.size()) return -1;
                text += pieces[ids[i]];
            }
        }
        document(text, out);
        *result = out.data();
        return out.size();
    } catch (...) {
        return -1;
    }
}
