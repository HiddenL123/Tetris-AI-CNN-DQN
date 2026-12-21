// Ordered placement enumeration, candidate geometry and exact movement replay.
// Python owns rules, observations, attack accounting and RNG.
// The C ABI uses caller-owned buffers; no C++ objects cross the boundary.
#include <algorithm>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

EXPORT int tetris_search_abi() { return 2; }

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

// Batch candidate preparation for binary 10-column boards. Row bitmasks
// preserve all occupied cells, including hidden rows. No floating arithmetic.
// Output: original placed board, line-cleared board, (lines, holes, bump, sumheight).
EXPORT int tetris_candidate_geometry(
    const uint8_t* board, int height, int hidden, const int32_t* shapes,
    const int32_t* placements, int count, uint8_t* placed, uint8_t* cleared,
    int32_t* stats) noexcept {
    if (!board || !shapes || !placements || !placed || !cleared || !stats ||
        height < 4 || height > 128 || hidden < 0 || hidden >= height ||
        count < 1 || count > 100000) return -1;
    constexpr int width = 10;
    constexpr uint16_t full = (1u << width) - 1;
    uint16_t base[128] = {};
    for (int y=0; y<height; ++y)
        for (int x=0; x<width; ++x) {
            uint8_t v=board[y*width+x];
            if (v>1) return -1;
            if (v) base[y] |= uint16_t(1u<<x);
        }
    for (int i=0; i<32; ++i) if (shapes[i]<0 || shapes[i]>3) return -1;
    for (int i=0; i<count; ++i) {
        int x=placements[i*3], y=placements[i*3+1], r=placements[i*3+2];
        if (r<0 || r>3 || x < -3 || x>=width || y < -3 || y>=height) return -1;
        uint16_t rows[128], rest[128]={};
        std::copy(base,base+height,rows);
        for (int k=0;k<4;++k) {
            int bx=x+shapes[r*8+k*2], by=y+shapes[r*8+k*2+1];
            if (bx<0 || bx>=width || by<0 || by>=height) return -1;
            // Match Python _add_piece_to_board: set, rather than toggle.
            rows[by] |= uint16_t(1u<<bx);
        }
        int dst=height-1;
        for (int j=height-1;j>=0;--j)
            if (rows[j]!=full) rest[dst--]=rows[j];
        int holes=0, bump=0, sumheight=0, previous=0;
        for (int col=0;col<width;++col) {
            int h=0;bool seen=false;
            for (int row=hidden;row<height;++row) {
                bool filled=(rest[row]>>col)&1u;
                if (filled && !seen) {seen=true;h=height-row;}
                if (!filled && seen) ++holes;
            }
            sumheight+=h;
            if(col) bump+=h>=previous?h-previous:previous-h;
            previous=h;
        }
        auto offset=static_cast<size_t>(i)*height*width;
        for(int j=0;j<height;++j)
            for(int k=0;k<width;++k) {
                placed[offset+j*width+k]=uint8_t((rows[j]>>k)&1u);
                cleared[offset+j*width+k]=uint8_t((rest[j]>>k)&1u);
            }
        stats[4*i]=dst+1;stats[4*i+1]=holes;stats[4*i+2]=bump;stats[4*i+3]=sumheight;
    }
    return 0;
}

// Reproduce Tetris.move/rotate/hard_drop without changing Python's lock,
// scoring, queue, RNG or garbage semantics. last=0 means preserve original
// last_move; 1 means horizontal movement; 2 means successful rotation.
EXPORT int tetris_replay_landing(
    const uint8_t* board, int height, int width, const int32_t* shapes,
    const int32_t* kicks, const int32_t* counts,
    int x, int y, int r, int rotate_enabled,
    const uint8_t* sequence, int length, int32_t* result) noexcept {
    if(!board || !shapes || !kicks || !counts || !sequence || !result ||
       height<4 || height>128 || width!=10 || r<0 || r>3 || length<1 || length>4096 ||
       x < -4 || x>=width+4 || y < -4 || y>=height+4) return -1;
    for(int i=0;i<32;++i) if(shapes[i]<0 || shapes[i]>3) return -1;
    for(int i=0;i<8;++i) if(counts[i]<1 || counts[i]>5) return -1;
    for(int i=0;i<80;++i) if(kicks[i]<-4 || kicks[i]>4) return -1;
    auto valid=[&](int px,int py,int pr){
        for(int k=0;k<4;++k) {
            int bx=px+shapes[pr*8+k*2],by=py+shapes[pr*8+k*2+1];
            if(bx<0||bx>=width||by<0||by>=height||board[by*width+bx]) return false;
        }
        return true;
    };
    // Unsupported starting state uses the reference implementation.
    if(!valid(x,y,r))return -1;
    int last=0;
    for(int i=0;i<length;++i) {
        unsigned char key=sequence[i];
        if(key==' ')break;
        if(key=='a'||key=='d'||key=='s') {
            int nx=x+(key=='a'?-1:key=='d'?1:0),ny=y+(key=='s');
            if(!valid(nx,ny,r)) return -2;
            x=nx;y=ny;if(key!='s')last=1;
        } else if(key=='q'||key=='e') {
            if(!rotate_enabled)continue;
            int direction=(key=='q'),nr=(r+(direction?3:1))%4,group=r*2+direction;
            bool ok=false;
            for(int k=0;k<counts[group];++k) {
                int nx=x+kicks[group*10+k*2],ny=y-kicks[group*10+k*2+1];
                if(valid(nx,ny,nr)){x=nx;y=ny;r=nr;last=2;ok=true;break;}
            }
            if(!ok)return -2;
        } else return -1;
    }
    while(valid(x,y+1,r))++y;
    result[0]=x;result[1]=y;result[2]=r;result[3]=last;
    return 0;
}
