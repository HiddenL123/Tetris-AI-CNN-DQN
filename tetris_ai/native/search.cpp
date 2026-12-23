// Ordered placement enumeration, candidate geometry and exact movement replay.
// Python owns rules, observations, attack accounting and RNG.
// The C ABI uses caller-owned buffers; no C++ objects cross the boundary.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <new>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

EXPORT int tetris_search_abi() { return 9; }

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
// Standard 4x4 piece bitmap and aligned row masks. Cache the table per
// calling thread so repeated candidate batches do not re-decode coordinates.
static bool align_piece_rows(const uint16_t bitmap,int x,std::array<uint16_t,4>& out) noexcept {
    if(x< -3||x>9)return false;
    for(int dy=0;dy<4;++dy){
        unsigned row=(bitmap>>(4*dy))&15u;
        if(x<0){
            if(row&((1u<<(-x))-1u))return false;
            row>>=-x;
        }else row<<=x;
        if(row&~1023u)return false;
        out[dy]=static_cast<uint16_t>(row);
    }
    return true;
}
static bool piece_bitmap(const int32_t* shape,uint16_t& bitmap) noexcept {
    bitmap=0;
    for(int k=0;k<4;++k){
        int x=shape[2*k],y=shape[2*k+1];
        if(x<0||x>3||y<0||y>3)return false;
        bitmap|=static_cast<uint16_t>(1u<<(4*y+x));
    }
    return true;
}
struct AlignedPieces {
    std::array<int32_t,32> source{};
    std::array<std::array<std::array<uint16_t,4>,13>,4> rows{};
    std::array<std::array<bool,13>,4> valid{};
    bool initialized=false;
    bool prepare(const int32_t* shapes) noexcept {
        if(initialized&&std::equal(source.begin(),source.end(),shapes))return true;
        initialized=false;
        for(int r=0;r<4;++r){
            uint16_t bitmap;
            if(!piece_bitmap(shapes+r*8,bitmap))return false;
            for(int x=-3;x<10;++x)valid[r][x+3]=align_piece_rows(bitmap,x,rows[r][x+3]);
        }
        std::copy(shapes,shapes+32,source.begin());initialized=true;
        return true;
    }
};

static int candidate_geometry_impl(
    const uint8_t* board,const uint16_t* packed, int height, int hidden, const int32_t* shapes,
    const int32_t* placements, int count, uint8_t* placed, uint8_t* cleared,
    int32_t* stats) noexcept {
    if ((!board && !packed) || !shapes || !placements || !placed || !cleared || !stats ||
        height < 4 || height > 128 || hidden < 0 || hidden >= height ||
        count < 1 || count > 100000) return -1;
    constexpr int width = 10;
    constexpr uint16_t full = (1u << width) - 1;
    uint16_t base[128] = {};
    if(packed){
        for(int y=0;y<height;++y){if(packed[y]>full)return -1;base[y]=packed[y];}
    }else for (int y=0; y<height; ++y)
        for (int x=0; x<width; ++x) {
            uint8_t v=board[y*width+x];
            if (v>1) return -1;
            if (v) base[y] |= uint16_t(1u<<x);
        }
    static thread_local AlignedPieces table;
    if(!table.prepare(shapes))return -1;
    for (int i=0; i<count; ++i) {
        int x=placements[i*3], y=placements[i*3+1], r=placements[i*3+2];
        if (r<0 || r>3 || x < -3 || x>=width || y < -3 || y>=height) return -1;
        uint16_t rows[128], rest[128]={};
        std::copy(base,base+height,rows);
        if(!table.valid[r][x+3])return -1;
        const auto& masks=table.rows[r][x+3];
        for(int dy=0;dy<4;++dy)if(masks[dy]){
            int by=y+dy;
            if(by<0||by>=height)return -1;
            // Match Python _add_piece_to_board: set, rather than toggle.
            rows[by]|=masks[dy];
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
EXPORT int tetris_candidate_geometry(const uint8_t* board,int h,int hidden,const int32_t* shapes,
    const int32_t* poses,int count,uint8_t* placed,uint8_t* cleared,int32_t* stats) noexcept {
    return candidate_geometry_impl(board,nullptr,h,hidden,shapes,poses,count,placed,cleared,stats);
}
EXPORT int tetris_candidate_rows(const uint16_t* rows,int h,int hidden,const int32_t* shapes,
    const int32_t* poses,int count,uint8_t* placed,uint8_t* cleared,int32_t* stats) noexcept {
    return candidate_geometry_impl(nullptr,rows,h,hidden,shapes,poses,count,placed,cleared,stats);
}

static int replay_landing_impl(
    const uint8_t* board,const uint16_t* packed, int height, int width, const int32_t* shapes,
    const int32_t* kicks, const int32_t* counts,
    int x, int y, int r, int rotate_enabled,
    const uint8_t* sequence, int length, int32_t* result) noexcept {
    if((!board && !packed) || !shapes || !kicks || !counts || !sequence || !result ||
       height<4 || height>128 || width!=10 || r<0 || r>3 || length<1 || length>4096 ||
       x < -4 || x>=width+4 || y < -4 || y>=height+4) return -1;
    for(int i=0;i<32;++i) if(shapes[i]<0 || shapes[i]>3) return -1;
    for(int i=0;i<8;++i) if(counts[i]<1 || counts[i]>5) return -1;
    for(int i=0;i<80;++i) if(kicks[i]<-4 || kicks[i]>4) return -1;
    auto valid=[&](int px,int py,int pr){
        for(int k=0;k<4;++k) {
            int bx=px+shapes[pr*8+k*2],by=py+shapes[pr*8+k*2+1];
            if(bx<0||bx>=width||by<0||by>=height||(packed ? ((packed[by]>>bx)&1u) : board[by*width+bx])) return false;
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


EXPORT int tetris_replay_landing(const uint8_t* board,int h,int w,const int32_t* shapes,
    const int32_t* kicks,const int32_t* counts,int x,int y,int r,int rotate,
    const uint8_t* seq,int len,int32_t* result) noexcept {
    return replay_landing_impl(board,nullptr,h,w,shapes,kicks,counts,x,y,r,rotate,seq,len,result);
}
EXPORT int tetris_replay_rows(const uint16_t* rows,int h,int w,const int32_t* shapes,
    const int32_t* kicks,const int32_t* counts,int x,int y,int r,int rotate,
    const uint8_t* seq,int len,int32_t* result) noexcept {
    if(!rows||h<4||h>60)return -1;
    for(int y=0;y<h;++y)if(rows[y]>1023)return -1;
    return replay_landing_impl(nullptr,rows,h,w,shapes,kicks,counts,x,y,r,rotate,seq,len,result);
}

// Column-mask flood fill: a 64-bit word represents all vertical origins
// for one x, orientation and last-movement class. Cost layers count only
// horizontal/rotation commands; down transitions close at zero cost.
// Unlike historical FIFO BFS, the first visit minimizes that cost.
// Parent witnesses are recorded only for newly discovered bits.
static int enumerate_bitparallel_impl(
    const uint8_t* board, const uint16_t* packed, int height, int width, const int32_t* shapes,
    const int32_t* kicks, const int32_t* kick_counts,
    int start_x, int start_y, int start_rotation, int rotate_enabled, int max_depth,
    int soft_drop, int initial_rotate, int32_t* output, int output_capacity, uint8_t* paths, int path_capacity) noexcept {
    constexpr int X=13, Y=64, GROUPS=12;
    using Mask=uint64_t;
    using Grid=std::array<std::array<Mask,X>,GROUPS>;
    if ((!board && !packed) || !shapes || !kicks || !kick_counts || !output || !paths ||
        width!=10 || height<4 || height>60 || start_rotation<0 || start_rotation>3 ||
        start_x< -3 || start_x>=10 || start_y< -3 || start_y>=height ||
        max_depth<0 || max_depth>64 || output_capacity<1 || path_capacity<0) return -1;
    // A zero path capacity requests reachability metadata only.
    const bool keep_paths=path_capacity>0;
    for(int i=0;i<32;++i)if(shapes[i]<0||shapes[i]>3)return -1;
    for(int i=0;i<8;++i)if(kick_counts[i]<1||kick_counts[i]>5)return -1;
    for(int i=0;i<80;++i)if(kicks[i]<-4||kicks[i]>4)return -1;
    try {
        std::array<Mask,10> empty{};
        for(int x=0;x<10;++x)for(int y=0;y<height;++y)
            if(!(packed ? ((packed[y]>>x)&1u) : board[y*10+x]))empty[x]|=Mask(1)<<(y+3);
        std::array<std::array<Mask,X>,4> valid{};
        for(int r=0;r<4;++r)for(int x=0;x<X;++x){
            Mask m=~Mask(0);
            for(int k=0;k<4;++k){
                int bx=x-3+shapes[r*8+k*2],dy=shapes[r*8+k*2+1];
                if(bx<0||bx>=10){m=0;break;}
                m&=empty[bx]>>dy;
            }
            valid[r][x]=m;
        }
        auto shift=[](Mask bits,int d)->Mask{return d>=0?bits<<d:bits>>(-d);};
        auto id=[](int g,int x,int y){return (g*X+x)*Y+y;};
        auto each_bit=[](Mask bits,auto&& f){
            while(bits){
#if defined(__GNUC__) || defined(__clang__)
                int y=__builtin_ctzll(bits);
#else
                int y=0; Mask m=bits; while(!(m&1)){++y;m>>=1;}
#endif
                bits&=bits-1; f(y);
            }
        };
        const int sx=start_x+3,sy=start_y+3,sg=start_rotation*3+(soft_drop?0:(initial_rotate?2:1));
        if(!(valid[start_rotation][sx]&(Mask(1)<<sy)))return -1;
        Grid seen{},layer{};
        std::vector<int> parent(keep_paths?GROUPS*X*Y:0,-2);
        std::vector<uint8_t> command(keep_paths?GROUPS*X*Y:0,0);
        layer[sg][sx]=seen[sg][sx]=Mask(1)<<sy;
        if(keep_paths)parent[id(sg,sx,sy)]=-1;

        // Expand an entire column mask, retaining the original source of
        // every new bit for exact legal movement reconstruction.
        auto add=[&](Grid& dest,int g,int x,Mask bits,int from_g,int from_x,int dy,uint8_t key){
            Mask fresh=bits&~seen[g][x];
            if(!fresh)return false;
            seen[g][x]|=fresh;dest[g][x]|=fresh;
            if(keep_paths)each_bit(fresh,[&](int y){
                int i=id(g,x,y);
                parent[i]=id(from_g,from_x,y-dy);
                command[i]=key;
            });
            return true;
        };

        for(int cost=0;cost<=max_depth;++cost){
            bool any=false;
            for(auto& group:layer)for(Mask m:group)any|=(m!=0);
            if(!any)break;
            // Parallel prefix propagation through collision-free corridors.
            if(soft_drop){
                if(layer[sg][sx] && sg%3==0)
                    add(layer,sg+1,sx,(layer[sg][sx]<<1)&valid[sg/3][sx],sg,sx,1,'s');
                for(int g=0;g<GROUPS;++g)if(g%3!=0)for(int x=0;x<X;++x){
                    Mask m=layer[g][x];if(!m)continue;
                    Mask corridor=valid[g/3][x];
                    for(int d=1;d<64;d*=2){
                        m|=(m<<d)&corridor;
                        corridor&=corridor<<d;
                    }
                    add(layer,g,x,m,g,x,1,'s');
                }
            }
            if(cost==max_depth)break;
            Grid next{};
            for(int g=0;g<GROUPS;++g)for(int x=0;x<X;++x){
                Mask bits=layer[g][x];if(!bits)continue;
                int r=g/3,mg=r*3+1;
                if(x>0)add(next,mg,x-1,bits&valid[r][x-1],g,x,0,'a');
                if(x+1<X)add(next,mg,x+1,bits&valid[r][x+1],g,x,0,'d');
                if(!rotate_enabled)continue;
                for(int dir=0;dir<2;++dir){
                    int nr=(r+(dir?3:1))%4,kg=r*2+dir;
                    Mask remaining=bits;
                    for(int k=0;k<kick_counts[kg]&&remaining;++k){
                        int nx=x+kicks[kg*10+k*2],dy=-kicks[kg*10+k*2+1];
                        if(nx<0||nx>=X)continue;
                        Mask hit=shift(remaining,dy)&valid[nr][nx];
                        // Consume every source whose first kick succeeds,
                        // even when the destination was already visited.
                        remaining&=~shift(hit,-dy);
                        add(next,nr*3+2,nx,hit,g,x,dy,dir?'q':'e');
                    }
                }
            }
            layer=next;
        }
        int count=0,used=0;
        auto emit=[&](int x,int y,int r,int last,const std::vector<uint8_t>& seq){
            if(count>=output_capacity||seq.size()>static_cast<size_t>(path_capacity-used))return false;
            int32_t* out=output+count*6;
            out[0]=x-3;out[1]=y-3;out[2]=r;out[3]=last;out[4]=used;out[5]=static_cast<int>(seq.size());
            std::copy(seq.begin(),seq.end(),paths+used);
            used+=static_cast<int>(seq.size());++count;return true;
        };
        // Retain the reference generator's mandatory initial hard drop.
        int landing=sy;
        while(landing+1<Y&&(valid[start_rotation][sx]&(Mask(1)<<(landing+1))))++landing;
        std::vector<uint8_t> seq;
        if(keep_paths)seq.push_back(' ');
        const int initial_last=soft_drop?1:sg%3;
        if(!emit(sx,landing,start_rotation,initial_last,seq))return -2;
        Grid emitted{};
        emitted[start_rotation*3+initial_last][sx]|=Mask(1)<<landing;
        bool failed=false;
        for(int g=0;g<GROUPS;++g)for(int x=0;x<X;++x){
            Mask grounded=soft_drop?(seen[g][x]&~(valid[g/3][x]>>1)):seen[g][x];
            each_bit(grounded,[&](int y){
                if(failed)return;
                int dest=y;
                if(!soft_drop)while(dest+1<Y&&(valid[g/3][x]&(Mask(1)<<(dest+1))))++dest;
                if(emitted[g][x]&(Mask(1)<<dest))return;
                emitted[g][x]|=Mask(1)<<dest;
                seq.clear();
                if(keep_paths){
                    int p=id(g,x,y);
                    while(parent[p]>=0){seq.push_back(command[p]);p=parent[p];}
                    std::reverse(seq.begin(),seq.end());
                    while(!seq.empty()&&seq.back()=='s')seq.pop_back();
                    seq.push_back(' ');
                }
                if(!emit(x,dest,g/3,g%3,seq))failed=true;
            });
        }
        return failed?-2:count;
    }catch(...){return -3;}
}


// One legal grounded lock on a compact bitboard. Python owns attack rules.
EXPORT int tetris_enumerate_bitparallel(
    const uint8_t* board,int h,int w,const int32_t* shapes,const int32_t* kicks,const int32_t* counts,
    int x,int y,int r,int rotate,int depth,int soft,int initial,int32_t* out,int cap,uint8_t* paths,int pcap) noexcept {
    return enumerate_bitparallel_impl(board,nullptr,h,w,shapes,kicks,counts,x,y,r,rotate,depth,soft,initial,out,cap,paths,pcap);
}
EXPORT int tetris_enumerate_rows(
    const uint16_t* rows,int h,int w,const int32_t* shapes,const int32_t* kicks,const int32_t* counts,
    int x,int y,int r,int rotate,int depth,int soft,int initial,int32_t* out,int cap,uint8_t* paths,int pcap) noexcept {
    if(!rows || h<4 || h>60)return -1;
    for(int i=0;i<h;++i)if(rows[i]>1023)return -1;
    return enumerate_bitparallel_impl(nullptr,rows,h,w,shapes,kicks,counts,x,y,r,rotate,depth,soft,initial,out,cap,paths,pcap);
}

static int lock_geometry_impl(
    const uint8_t* board,const uint16_t* packed,int height,const int32_t* shape,int x,int y,
    int t_piece,int rotated,const int32_t* corners,uint8_t* output,uint16_t* out_rows,int32_t* stats) noexcept {
    if((!board&&!packed)||!shape||!corners||(!output&&!out_rows)||!stats||height<4||height>60||
       x< -3||x>=10||y< -3||y>=height)return -1;
    constexpr uint16_t full=1023;
    uint16_t rows[60]={},rest[60]={};
    if(packed){
        for(int j=0;j<height;++j){if(packed[j]>full)return -1;rows[j]=packed[j];}
    }else for(int j=0;j<height;++j)for(int k=0;k<10;++k){
        if(board[j*10+k]>1)return -1;
        if(board[j*10+k])rows[j]|=uint16_t(1u<<k);
    }
    uint16_t bitmap;
    std::array<uint16_t,4> masks{};
    if(!piece_bitmap(shape,bitmap)||!align_piece_rows(bitmap,x,masks))return -1;
    auto valid=[&](int yy){
        for(int dy=0;dy<4;++dy)if(masks[dy]){
            int by=yy+dy;
            if(by<0||by>=height||(rows[by]&masks[dy]))return false;
        }
        return true;
    };
    if(!valid(y)||valid(y+1))return -1;
    for(int dy=0;dy<4;++dy)if(masks[dy])rows[y+dy]|=masks[dy];
    int spin=0;
    if(t_piece&&rotated){
        int occupied=0,front=0;
        for(int k=0;k<4;++k){
            if(corners[k*2]<0||corners[k*2]>3||corners[k*2+1]<0||corners[k*2+1]>3)return -1;
            int bx=x+corners[k*2],by=y+corners[k*2+1];
            if(bx<0||bx>=10||by<0||by>=height||(rows[by]&(1u<<bx))){
                ++occupied;if(k<2)++front;
            }
        }
        if(occupied>=3)spin=front==2?2:1;
    }
    int dst=height-1;bool empty=true;
    for(int j=height-1;j>=0;--j)if(rows[j]!=full){
        rest[dst--]=rows[j];empty&=rows[j]==0;
    }
    if(out_rows)std::copy(rest,rest+height,out_rows);
    else for(int j=0;j<height;++j)for(int k=0;k<10;++k)
        output[j*10+k]=uint8_t((rest[j]>>k)&1u);
    stats[0]=dst+1;stats[1]=spin;stats[2]=empty;
    return 0;
}

EXPORT int tetris_lock_geometry(const uint8_t* board,int h,const int32_t* shape,int x,int y,
    int t,int rot,const int32_t* corners,uint8_t* output,int32_t* stats) noexcept {
    return lock_geometry_impl(board,nullptr,h,shape,x,y,t,rot,corners,output,nullptr,stats);
}
EXPORT int tetris_lock_rows(const uint16_t* rows,int h,const int32_t* shape,int x,int y,
    int t,int rot,const int32_t* corners,uint16_t* output,int32_t* stats) noexcept {
    return lock_geometry_impl(nullptr,rows,h,shape,x,y,t,rot,corners,nullptr,output,stats);
}
EXPORT int tetris_rows_health(const uint16_t* rows,int h,int hidden,int32_t* out) noexcept {
    if(!rows||!out||h<4||h>60||hidden<0||hidden>=h)return -1;
    int holes=0,buried=0,height=0,cover[10]={};
    for(int y=hidden;y<h;++y){
        if(rows[y]>1023)return -1;
        if(rows[y]&&height==0)height=h-y;
        for(int x=0;x<10;++x){
            if(rows[y]&(1u<<x))++cover[x];
            else if(cover[x]){++holes;buried+=cover[x];}
        }
    }
    out[0]=holes;out[1]=buried;out[2]=height;return 0;
}

// SplitMix64 with rejection sampling for unbiased garbage hole columns.
static uint64_t next_random(uint64_t& state){
    uint64_t z=(state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
static int hole_random(uint64_t& state){
    uint64_t x;
    do{x=next_random(state);}while(x<6);
    return static_cast<int>(x%10);
}
static int search_garbage_impl(
    uint8_t* board,uint16_t* packed,int height,int32_t* pending,const double* due,int count,
    int attack,int lines,int block,int cap,double clock,double messiness,
    uint64_t* rng,int32_t* stats) noexcept {
    if((!board&&!packed)||!pending||!due||!rng||!stats||height<4||height>60||
       count<0||attack<0||cap<0||cap>60||messiness<0.||messiness>1.)return -1;
    uint16_t rows[60]={};
    if(packed){
        for(int y=0;y<height;++y){if(packed[y]>1023)return -1;rows[y]=packed[y];}
    }else for(int y=0;y<height;++y)for(int x=0;x<10;++x){
        if(board[y*10+x]>1)return -1;
        if(board[y*10+x])rows[y]|=uint16_t(1u<<x);
    }
    for(int i=0;i<count;++i)if(pending[i]<0)return -1;
    int outgoing=attack,cancelled=0,received=0,overflow=0;
    for(int i=0;i<count;++i){
        int n=std::min(outgoing,pending[i]);
        outgoing-=n;pending[i]-=n;cancelled+=n;
    }
    if(!(lines&&block)){
        for(int i=0;i<count&&cap>0;++i){
            if(!pending[i]||due[i]>clock)continue;
            int n=std::min(cap,pending[i]);cap-=n;pending[i]-=n;
            int hole=hole_random(*rng);
            for(int j=0;j<n;++j){
                if(j && (next_random(*rng)>>11)*(1.0/9007199254740992.0)<messiness)
                    hole=hole_random(*rng);
                overflow|=rows[0]!=0;
                std::move(rows+1,rows+height,rows);
                rows[height-1]=uint16_t(1023u^(1u<<hole));
            }
            received+=n;
        }
    }
    if(packed)std::copy(rows,rows+height,packed);
    else for(int y=0;y<height;++y)for(int x=0;x<10;++x)board[y*10+x]=uint8_t((rows[y]>>x)&1u);
    stats[0]=outgoing;stats[1]=cancelled;stats[2]=received;stats[3]=overflow;
    return 0;
}
EXPORT int tetris_search_garbage(uint8_t* board,int h,int32_t* pending,const double* due,int count,
    int attack,int lines,int block,int cap,double clock,double messiness,uint64_t* rng,int32_t* stats) noexcept {
    return search_garbage_impl(board,nullptr,h,pending,due,count,attack,lines,block,cap,clock,messiness,rng,stats);
}
EXPORT int tetris_garbage_rows(uint16_t* rows,int h,int32_t* pending,const double* due,int count,
    int attack,int lines,int block,int cap,double clock,double messiness,uint64_t* rng,int32_t* stats) noexcept {
    return search_garbage_impl(nullptr,rows,h,pending,due,count,attack,lines,block,cap,clock,messiness,rng,stats);
}


// Compact native search statistics arena. IDs, not pointers, refer to
// entries so vector growth cannot invalidate a graph edge or node handle.
struct ArenaNode { int visits=0; int first=-1; };
struct ArenaEdge { int owner,action,next,visits; double reward,total; };
struct SearchArena {
    std::vector<ArenaNode> nodes;
    std::vector<ArenaEdge> edges;
};
EXPORT void* tetris_arena_create(int capacity) noexcept {
    if(capacity<1||capacity>1000000)return nullptr;
    SearchArena* p=new(std::nothrow) SearchArena();
    if(!p)return nullptr;
    try{p->nodes.reserve(capacity);p->edges.reserve(capacity);}
    catch(...){delete p;return nullptr;}
    return p;
}
EXPORT void tetris_arena_destroy(void* handle) noexcept {delete static_cast<SearchArena*>(handle);}
EXPORT int tetris_arena_node(void* handle) noexcept {
    auto* p=static_cast<SearchArena*>(handle);
    if(!p||p->nodes.size()>=1000000)return -1;
    try{p->nodes.emplace_back();return static_cast<int>(p->nodes.size()-1);}
    catch(...){return -1;}
}
EXPORT int tetris_arena_edge(void* handle,int owner,int action,double reward) noexcept {
    auto* p=static_cast<SearchArena*>(handle);
    if(!p||owner<0||static_cast<size_t>(owner)>=p->nodes.size()||action<0||
       p->edges.size()>=1000000||!std::isfinite(reward))return -1;
    auto& node=p->nodes[owner];
    for(int e=node.first;e>=0;e=p->edges[e].next)if(p->edges[e].action==action)return -1;
    try{
        p->edges.push_back({owner,action,node.first,0,reward,0.});
        node.first=static_cast<int>(p->edges.size()-1);return node.first;
    }catch(...){return -1;}
}
EXPORT int tetris_arena_select(void* handle,int id,const int32_t* order,const double* q,
    const double* prior,int count,double potential,double exploration,double k,double alpha) noexcept {
    auto* p=static_cast<SearchArena*>(handle);
    if(!p||id<0||static_cast<size_t>(id)>=p->nodes.size()||!order||!q||!prior||count<1)return -1;
    const auto& node=p->nodes[id];
    if(!node.visits)return order[0];
    const int allowed=static_cast<int>(std::min<double>(count,std::max(1.,std::ceil(k*std::pow(node.visits+1.,alpha)))));
    int best=-1;double best_score=0.;const double scale=std::sqrt(static_cast<double>(node.visits));
    for(int j=0;j<allowed;++j){
        const int a=order[j];if(a<0||a>=count)return -1;
        int n=0;double value=q[a]+potential;
        for(int e=node.first;e>=0;e=p->edges[e].next)if(p->edges[e].action==a){
            n=p->edges[e].visits;if(n)value=p->edges[e].total/n;break;
        }
        const double score=value+exploration*prior[a]*scale/(1+n);
        if(best<0||score>best_score){best=a;best_score=score;}
    }
    return best;
}
EXPORT int tetris_arena_backup(void* handle,const int32_t* path,int count,double value,double gamma,double* out) noexcept {
    auto* p=static_cast<SearchArena*>(handle);
    if(!p||!path||!out||count<0||!std::isfinite(value)||!std::isfinite(gamma))return -1;
    for(int i=0;i<count;++i)if(path[i]<0||static_cast<size_t>(path[i])>=p->edges.size())return -1;
    for(int i=count-1;i>=0;--i){
        auto& edge=p->edges[path[i]];
        value=edge.reward+gamma*value;
        ++edge.visits;edge.total+=value;++p->nodes[edge.owner].visits;
    }
    *out=value;return 0;
}
EXPORT int tetris_arena_edge_stats(void* handle,int edge,int32_t* visits,double* total) noexcept {
    auto* p=static_cast<SearchArena*>(handle);
    if(!p||edge<0||static_cast<size_t>(edge)>=p->edges.size()||!visits||!total)return -1;
    *visits=p->edges[edge].visits;*total=p->edges[edge].total;return 0;
}

#include "public_bag.hpp"
#include "full_search.hpp"

#include "az_search.hpp"
