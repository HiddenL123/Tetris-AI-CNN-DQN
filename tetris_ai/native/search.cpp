// Ordered placement enumeration only. Python owns rules, observations and RNG.
// The C ABI uses caller-owned buffers; no C++ objects cross the boundary.
#include <algorithm>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

EXPORT int tetris_search_abi() { return 1; }

struct Node {
    int x, y, rotation, last, depth, parent;
    unsigned char key;
};

EXPORT int tetris_enumerate(
    const uint8_t* board, int height, int width, const int32_t* shapes,
    const int32_t* kicks, const int32_t* kick_counts,
    int start_x, int start_y, int start_rotation, int rotate_enabled, int max_depth,
    int32_t* output, int output_capacity, uint8_t* paths, int path_capacity) noexcept {
    if (!board || !shapes || !kicks || !kick_counts || !output || !paths ||
        height < 4 || height > 128 || width < 4 || width > 128 ||
        start_rotation < 0 || start_rotation > 3 || max_depth < 0 || max_depth > 64 ||
        output_capacity < 1 || path_capacity < 1) return -1;
    for (int i = 0; i < 32; ++i) if (shapes[i] < 0 || shapes[i] > 3) return -1;
    for (int i = 0; i < 8; ++i) if (kick_counts[i] < 1 || kick_counts[i] > 5) return -1;
    for (int i = 0; i < 80; ++i) if (kicks[i] < -4 || kicks[i] > 4) return -1;
    try {
        const int gw = width + 8, gh = height + 8, plane = gw * gh;
        const int count = plane * 4;
        std::vector<uint8_t> valid(count, 0), seen(count * 3, 0);
        std::vector<int> placement_index(count * 3, -1);
        auto cell = [&](int x, int y, int r) { return r * plane + (y + 4) * gw + x + 4; };
        auto allowed = [&](int x, int y, int r) {
            return x >= -4 && x < width + 4 && y >= -4 && y < height + 4 && valid[cell(x, y, r)];
        };
        for (int r = 0; r < 4; ++r) {
            for (int y = -3; y < height; ++y) {
                for (int x = -3; x < width; ++x) {
                    bool ok = true;
                    for (int k = 0; k < 4; ++k) {
                        const int bx = x + shapes[r * 8 + k * 2];
                        const int by = y + shapes[r * 8 + k * 2 + 1];
                        if (bx < 0 || bx >= width || by < 0 || by >= height || board[by * width + bx]) {
                            ok = false;
                            break;
                        }
                    }
                    valid[cell(x, y, r)] = static_cast<uint8_t>(ok);
                }
            }
        }
        if (!allowed(start_x, start_y, start_rotation)) return -1;
        int landed_y = start_y;
        while (allowed(start_x, landed_y + 1, start_rotation)) ++landed_y;
        int placements = 1, used_paths = 1;
        output[0] = start_x; output[1] = landed_y; output[2] = start_rotation;
        output[3] = 1; output[4] = 0; output[5] = 1; paths[0] = ' ';
        placement_index[cell(start_x, landed_y, start_rotation) * 3 + 1] = 0;

        std::vector<Node> nodes;
        nodes.reserve(count * 3);
        nodes.push_back({start_x, start_y, start_rotation, 0, 0, -1, 0});
        seen[cell(start_x, start_y, start_rotation) * 3] = 1;
        auto enqueue = [&](int x, int y, int r, int last, int depth, int parent, unsigned char key) {
            if (depth > max_depth) return;
            const int index = cell(x, y, r) * 3 + last;
            if (!seen[index]) {
                seen[index] = 1;
                nodes.push_back({x, y, r, last, depth, parent, key});
            }
        };
        std::vector<uint8_t> sequence;
        for (size_t head = 0; head < nodes.size(); ++head) {
            const Node n = nodes[head]; // copy: enqueue may reallocate nodes
            const bool down = allowed(n.x, n.y + 1, n.rotation);
            if (!down) {
                const int key = cell(n.x, n.y, n.rotation) * 3 + n.last;
                const int previous = placement_index[key];
                if (previous < 0 || output[previous * 6 + 5] > 1) {
                    sequence.clear();
                    for (int i = static_cast<int>(head); nodes[i].parent >= 0; i = nodes[i].parent)
                        sequence.push_back(nodes[i].key);
                    std::reverse(sequence.begin(), sequence.end());
                    while (!sequence.empty() && sequence.back() == 's') sequence.pop_back();
                    sequence.push_back(' ');
                    const int length = static_cast<int>(sequence.size());
                    if (previous < 0 || length < output[previous * 6 + 5]) {
                        if (used_paths + length > path_capacity || (previous < 0 && placements >= output_capacity)) return -2;
                        const int index = previous < 0 ? placements++ : previous;
                        placement_index[key] = index;
                        int32_t* out = output + index * 6;
                        out[0] = n.x; out[1] = n.y; out[2] = n.rotation; out[3] = n.last;
                        out[4] = used_paths; out[5] = length;
                        std::copy(sequence.begin(), sequence.end(), paths + used_paths);
                        used_paths += length;
                    }
                }
            }
            // Identical neighbor order, soft-drop depth and first-successful kicks.
            if (allowed(n.x - 1, n.y, n.rotation))
                enqueue(n.x - 1, n.y, n.rotation, 1, n.depth + 1, static_cast<int>(head), 'a');
            if (allowed(n.x + 1, n.y, n.rotation))
                enqueue(n.x + 1, n.y, n.rotation, 1, n.depth + 1, static_cast<int>(head), 'd');
            if (down)
                enqueue(n.x, n.y + 1, n.rotation, n.last ? n.last : 1, n.depth, static_cast<int>(head), 's');
            if (rotate_enabled) {
                for (int direction = 0; direction < 2; ++direction) {
                    const int r = (n.rotation + (direction ? 3 : 1)) % 4;
                    const int group = n.rotation * 2 + direction;
                    for (int k = 0; k < kick_counts[group]; ++k) {
                        const int x = n.x + kicks[group * 10 + k * 2];
                        const int y = n.y - kicks[group * 10 + k * 2 + 1];
                        if (allowed(x, y, r)) {
                            enqueue(x, y, r, 2, n.depth + 1, static_cast<int>(head), direction ? 'q' : 'e');
                            break;
                        }
                    }
                }
            }
        }
        return placements;
    } catch (...) {
        return -3; // Never propagate C++ exceptions through ctypes.
    }
}
