// Exact integer-seeded CPython MT19937 shuffle for the public seven-bag.
// This never accepts live private bag order or live simulator RNG state.
namespace public_bag {
struct MT {
    uint32_t state[624];int index=624;
    explicit MT(uint64_t seed){
        state[0]=19650218u;
        for(int i=1;i<624;++i)state[i]=1812433253u*(state[i-1]^(state[i-1]>>30))+uint32_t(i);
        uint32_t key[2]={uint32_t(seed),uint32_t(seed>>32)};
        const int len=key[1]?2:1;
        int i=1,j=0;
        for(int k=624;k;--k){
            state[i]=(state[i]^((state[i-1]^(state[i-1]>>30))*1664525u))+key[j]+uint32_t(j);
            if(++i>=624){state[0]=state[623];i=1;}
            if(++j>=len)j=0;
        }
        for(int k=623;k;--k){
            state[i]=(state[i]^((state[i-1]^(state[i-1]>>30))*1566083941u))-uint32_t(i);
            if(++i>=624){state[0]=state[623];i=1;}
        }
        state[0]=0x80000000u;
    }
    uint32_t next(){
        if(index>=624){
            for(int i=0;i<624;++i){
                uint32_t y=(state[i]&0x80000000u)|(state[(i+1)%624]&0x7fffffffu);
                state[i]=state[(i+397)%624]^(y>>1)^((y&1u)?0x9908b0dfu:0u);
            }
            index=0;
        }
        uint32_t y=state[index++];
        y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;y^=y>>18;
        return y;
    }
    int below(int n){
        int bits=0;for(int v=n;v;v>>=1)++bits;
        uint32_t r;do{r=next()>>(32-bits);}while(r>=uint32_t(n));
        return static_cast<int>(r);
    }
};
}
EXPORT int tetris_public_bags(int mask,const uint64_t* seeds,int scenarios,int count,int32_t* out) noexcept {
    if(mask<0||mask>127||!seeds||!out||scenarios<1||count<1||count>10000)return -1;
    for(int s=0;s<scenarios;++s){
        public_bag::MT rng(seeds[s]);int pieces[7],n=0,used=0;
        for(int p=0;p<7;++p)if(mask&(1<<p))pieces[n++]=p;
        while(used<count){
            for(int i=n-1;i>0;--i)std::swap(pieces[i],pieces[rng.below(i+1)]);
            for(int i=0;i<n&&used<count;++i)out[s*count+used++]=pieces[i];
            n=7;for(int p=0;p<7;++p)pieces[p]=p;
        }
    }
    return 0;
}
