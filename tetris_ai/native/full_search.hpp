// Included by search.cpp: complete standard-board sampled MCTS core.
// Python supplies public sampled continuations, legal root witnesses and a
// batched FP32 evaluator. No Python calls occur during internal expansion.
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <list>
#include <deque>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace fullsearch {
using I=int32_t;
using Clock=std::chrono::steady_clock;
constexpr int H=22, W=10, Q=5, V=200, SC=64, A=5, BAG=39;
using Rows=std::array<uint16_t,H>;
struct Packet { I lines; double due; };
struct State {
    Rows rows{};
    std::array<I,Q> queue{};
    std::array<I,BAG> bag{};
    int bag_count=0,draw=0,piece=0,hold=-1,x=3,y=0,r=0,last=0;
    int used=0,dead=0,combo=-1,b2b=0,step=0;
    int lines=0,spin=0,attack=0,sent=0,cancelled=0,received=0;
    int generated_total=0,sent_total=0,cancelled_total=0,received_total=0,clear_total=0,score=0;
    double clock=0,rate=1,next_lock=0,opponent_height=0,opponent_pending=0,opponent_rate=0;
    uint64_t rng=0;
    std::vector<Packet> pending;
};
struct Action { I x,y,r,hold,last; };
struct Input {
    std::array<uint8_t,V> board{};
    std::array<float,SC> scalars{};
    std::array<float,A> action{};
};
struct Config {
    const I* shapes; const I* kicks; const I* counts; const I* corners;
    const I* attacks; const double* rule_vec;
    int version,scalar_count,max_depth,soft,root_dedup,internal_dedup,geometry,graph,qcache,persistent,coverage;
    int cap,block,garbage,garbage_total,depth,root_width,scenarios,simulations,batch,backup_mean;
    int reroot,reroot_eligible;
    double recovery,messiness,exploration,temperature,k,alpha,budget_ms;
};
struct Stats {
    double candidate_ms=0,inference_ms=0,simulation_ms=0,cache_ms=0;
    int evaluated_candidates=0,predictions=0,expanded=0,root_duplicates=0,pathless_candidates=0;
    int sample_hits=0,sample_misses=0,frontier_duplicates=0,graph_hits=0,graph_nodes=0,expansion_hits=0,expansion_misses=0;
    int geometry_cache_hits=0,geometry_cache_misses=0;
    int reroot_matches=0,reroot_nodes=0,reroot_inputs=0,reroot_q_hits=0,reroot_edges=0,reroot_visits=0;
    int retained_nodes=0,retained_bytes=0;
    int unique_boards=0,unique_public_states=0,unique_sampled_states=0,complete=0,root_count=0,baseline=0,selected=0;
};
struct Result { double value=0; I placements=0,generated=0,tsd=0,survived=0; };
using Evaluate=int(*)(void*,const uint8_t*,const float*,const float*,int,int,double*);
using Guard=int(*)(void*);
struct Stopped {};
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
template<class T> static void add(std::string& k,const T& v){
    k.append(reinterpret_cast<const char*>(&v),sizeof(v));
}
static std::string board_key(const Rows& rows){
    return std::string(reinterpret_cast<const char*>(rows.data()),sizeof(rows));
}
static std::string public_key(const State& s,const Config& c){
    std::string k=board_key(s.rows);
    for(auto v:s.queue)add(k,v);
    for(int v:{s.piece,s.hold,s.x,s.y,s.r,s.last,s.used,s.dead,s.combo,s.b2b})add(k,v);
    add(k,s.clock);add(k,s.rate);add(k,(c.reroot&&c.version<5)?0.:s.next_lock);
    add(k,s.opponent_height);add(k,s.opponent_pending);add(k,s.opponent_rate);
    const size_t n=s.pending.size();add(k,n);
    for(auto p:s.pending){add(k,p.lines);add(k,p.due);}
    // Include all context that can vary between placements/episodes.
    for(int v:{c.version,c.max_depth,c.soft,c.internal_dedup,c.cap,c.block,c.garbage,c.garbage_total})add(k,v);
    add(k,c.recovery);add(k,c.messiness);
    k.append(reinterpret_cast<const char*>(c.attacks),22*sizeof(I));
    k.append(reinterpret_cast<const char*>(c.rule_vec),26*sizeof(double));
    return k;
}
static std::string sampled_key(const State& s,const Config& c,int remaining){
    auto k=public_key(s,c);
    add(k,remaining);add(k,s.rng);
    const int left=s.bag_count-s.draw;add(k,left);
    for(int i=s.draw;i<s.bag_count;++i)add(k,s.bag[i]);
    for(int v:{s.step,s.lines,s.spin,s.attack,s.sent,s.cancelled,s.received,s.generated_total,
               s.sent_total,s.cancelled_total,s.received_total,s.clear_total,s.score})add(k,v);
    return k;
}
static std::string input_key(const Input& a,int sc){
    std::string k(reinterpret_cast<const char*>(a.board.data()),V);
    k.append(reinterpret_cast<const char*>(a.scalars.data()),sc*sizeof(float));
    k.append(reinterpret_cast<const char*>(a.action.data()),A*sizeof(float));
    return k;
}
// Bounded session caches; ordered eviction is deterministic.
template<class T> struct Lru {
    using Item=std::pair<T,typename std::list<std::string>::iterator>;
    size_t capacity;
    std::list<std::string> order;
    std::unordered_map<std::string,Item> map;
    explicit Lru(size_t n):capacity(n){}
    void clear(){map.clear();order.clear();}
    T* get(const std::string& k){
        auto it=map.find(k);if(it==map.end())return nullptr;
        order.splice(order.end(),order,it->second.second);return &it->second.first;
    }
    void put(const std::string& k,T v){
        if(auto* p=get(k)){*p=std::move(v);return;}
        order.push_back(k);map.emplace(k,Item{std::move(v),std::prev(order.end())});
        if(map.size()>capacity){map.erase(order.front());order.pop_front();}
    }
};
struct Expansion {
    std::vector<Action> actions;
    std::vector<Input> inputs;
    std::vector<std::string> witnesses;
    std::vector<double> q;
    double potential=0;
};
struct Geometry {
    std::vector<uint8_t> placed,cleared;
    std::vector<I> stats;
};
struct GeometryWork {
    Lru<std::shared_ptr<std::vector<Action>>> moves{512};
    Lru<std::shared_ptr<Geometry>> geometry{256};
};
struct Node;
struct Edge { Node* node=nullptr;double reward=0,total=0;int visits=0; };
struct Node {
    State s;
    int remaining=0,visits=0;
    std::shared_ptr<Expansion> expansion;
    std::vector<int> order;
    std::vector<double> prior;
    std::unordered_map<int,Edge> children;
    // Old exact-horizon statistics are a PUCT warm start, never fresh
    // rollout results. Keep them separate so evidence is not counted twice.
    std::unordered_map<int,std::pair<int,double>> warm;
    int warm_visits=0;
    Node(State state,int left):s(std::move(state)),remaining(left){}
};
struct Session {
    Lru<double> q{32768};
    Lru<std::shared_ptr<Expansion>> expansions{128};
    // Only the previous selected action's reachable successors survive.
    std::vector<std::unique_ptr<Node>> retained;
    std::vector<Node*> retained_roots;
    void drop_graph(){retained_roots.clear();retained.clear();}
};
static bool complete_expansion(const Node& n){
    return n.expansion&&n.expansion->inputs.size()==n.expansion->actions.size()&&
           n.expansion->q.size()==n.expansion->actions.size();
}
static bool same_action(const Action& a,const Action& b){
    return a.x==b.x&&a.y==b.y&&a.r==b.r&&a.hold==b.hold&&a.last==b.last;
}
static bool same_last(const State& a,const State& b){
    return a.lines==b.lines&&a.spin==b.spin&&a.attack==b.attack;
}
static bool same_draws(const State& a,const State& b,int count){
    if(count<0||a.bag_count-a.draw<count||b.bag_count-b.draw<count)return false;
    return std::equal(a.bag.begin()+a.draw,a.bag.begin()+a.draw+count,b.bag.begin()+b.draw);
}
// Both states must already have identical full public context. A new
// scenario keeps its own unknown tail/RNG; do not replace fresh samples.
static bool exact_horizon(const Node& old,const Node& now){
    return old.remaining==now.remaining&&same_last(old.s,now.s)&&
           same_draws(old.s,now.s,2*now.remaining+2)&&
           (now.s.pending.empty()||old.s.rng==now.s.rng);
}
static size_t retained_size(const Node& n){
    size_t bytes=sizeof(Node)+n.s.pending.capacity()*sizeof(Packet)
        +n.order.capacity()*sizeof(int)+n.prior.capacity()*sizeof(double)
        +n.children.size()*(sizeof(Edge)+sizeof(int)+48);
    if(n.expansion)bytes+=sizeof(Expansion)+n.expansion->actions.capacity()*sizeof(Action)
        +n.expansion->inputs.capacity()*sizeof(Input)+n.expansion->q.capacity()*sizeof(double)
        +n.expansion->witnesses.capacity()*sizeof(std::string);
    // Deliberately charge shared expansion allocations per node.
    return bytes;
}
// Copy a previously calculated deterministic transition only when its
// required draws and (if garbage arrived) RNG are identical. Absolute
// counters and the unseen continuation belong to the new scenario.
static bool reuse_transition(const Node& old,const Edge& edge,const State& now,const Config& c,State& out){
    if(!edge.node||old.s.dead||now.dead||edge.node->s.dead||!same_last(old.s,now))return false;
    const auto& after=edge.node->s;
    const int draws=after.draw-old.s.draw;
    if(draws<1||draws>2||!same_draws(old.s,now,draws))return false;
    if(after.received&&old.s.rng!=now.rng)return false;
    out=after;
    out.bag=now.bag;out.bag_count=now.bag_count;out.draw=now.draw+draws;
    out.rng=after.received?after.rng:now.rng;
    if(c.version<5)out.next_lock=now.next_lock;
    out.step=now.step+(after.step-old.s.step);
    out.generated_total=now.generated_total+(after.generated_total-old.s.generated_total);
    out.sent_total=now.sent_total+(after.sent_total-old.s.sent_total);
    out.cancelled_total=now.cancelled_total+(after.cancelled_total-old.s.cancelled_total);
    out.received_total=now.received_total+(after.received_total-old.s.received_total);
    out.clear_total=now.clear_total+(after.clear_total-old.s.clear_total);
    out.score=now.score+(after.score-old.s.score);
    return true;
}
static const I* shape(const Config& c,int piece,int rot=0){return c.shapes+32*piece+8*rot;}
static bool valid(const State& s,const Config& c,int piece,int x,int y,int r){
    auto p=shape(c,piece,r);
    for(int i=0;i<4;++i){
        const int bx=x+p[2*i],by=y+p[2*i+1];
        if(bx<0||bx>=W||by<0||by>=H||(s.rows[by]&(1u<<bx)))return false;
    }
    return true;
}
static void spawn(State& s,const Config& c){
    if(s.draw>=s.bag_count)throw std::runtime_error("sampled bag exhausted");
    s.piece=s.queue[0];std::move(s.queue.begin()+1,s.queue.end(),s.queue.begin());
    s.queue.back()=s.bag[s.draw++];s.x=3;s.y=0;s.r=0;s.last=0;++s.step;
    s.dead|=!valid(s,c,s.piece,s.x,s.y,s.r);
}
static void hold(State& s,const Config& c){
    if(s.used)return;
    if(s.hold==-1){s.hold=s.piece;spawn(s,c);}
    else{
        std::swap(s.piece,s.hold);s.x=3;s.y=0;s.r=0;
        s.dead|=!valid(s,c,s.piece,s.x,s.y,s.r);
    }
    s.used=1;
}
static int attack(const Config& c,int lines,int spin,int combo,int b2b,bool perfect){
    if(!lines)return 0;
    const int offset=spin==2?5:spin==1?9:0, count=spin==2?4:spin==1?3:5;
    return c.attacks[offset+std::min(lines,count-1)]
        +((lines==4||spin)&&b2b?c.attacks[20]:0)
        +c.attacks[12+std::min(7,std::max(0,combo))]+(perfect?c.attacks[21]:0);
}
static int spin_at(const Config& c,const uint8_t* placed,const Action& a,int piece){
    if(piece!=1||a.last!=2)return 0;
    const I* corners=c.corners+8*a.r;
    int n=0,f=0;
    for(int i=0;i<4;++i){
        int x=a.x+corners[2*i],y=a.y+corners[2*i+1];
        if(x<0||x>=W||y<0||y>=H||placed[y*W+x]){++n;if(i<2)++f;}
    }
    return n>=3?(f==2?2:1):0;
}
static std::string landing(const Config& c,const Action& a,int piece){
    std::array<int,4> cells{};
    const I* p=shape(c,piece,a.r);
    for(int i=0;i<4;++i)cells[i]=(a.y+p[2*i+1])*W+a.x+p[2*i];
    std::sort(cells.begin(),cells.end());
    std::string key;for(int v:cells)add(key,v);
    add(key,a.hold);add(key,piece);const bool spin=piece==1&&a.last==2;add(key,spin);
    return key;
}
static double potential(const State& s,const Config& c){
    if(c.version<4)return 0;
    I h[3];
    if(tetris_rows_health(s.rows.data(),H,2,h))throw std::runtime_error("health");
    const int high=std::max(0,h[2]-12);
    return c.recovery*-std::min(4.,.04*h[0]+.005*h[1]+.015*high*high);
}
static void context(const State& s,const Config& c,Input& out,double pot){
    auto& v=out.scalars;
    int total=0,due=0;double wait=s.pending.empty()?0:std::numeric_limits<double>::infinity();
    for(auto p:s.pending){total+=p.lines;if(p.due<=s.clock)due+=p.lines;wait=std::min(wait,std::max(0.,p.due-s.clock));}
    const double extra[]={s.combo/10.,s.b2b/10.,total/22.,due/22.,wait/5.,
        s.pending.size()/10.,s.opponent_height/20.,s.opponent_pending/22.,s.opponent_rate/2.,s.clock/300.,s.rate/2.};
    for(int i=0;i<11;++i)v[14+i]=static_cast<float>(extra[i]);
    for(int i=0;i<26;++i)v[25+i]=static_cast<float>(c.rule_vec[i]);
    if(c.version>=4)v[c.scalar_count-1]=static_cast<float>(pot);
}
static void projected(const State& s,const Config& c,Input& out,int lines,int spin,int atk){
    if(c.version!=5)return;
    int outgoing=atk,total=0,due[4]={};
    for(auto p:s.pending){
        const int n=std::min(outgoing,int(p.lines));outgoing-=n;p.lines-=n;total+=p.lines;
        for(int j=0;j<4;++j)if(p.due<=s.next_lock+j/s.rate)due[j]+=p.lines;
    }
    const int recv=lines&&c.block?0:std::min(c.cap,due[0]);
    const int combo=lines?s.combo+1:-1,b2b=lines?((lines==4||spin)?s.b2b+1:0):s.b2b;
    const double f[]={combo/10.,b2b/10.,double(spin==1),double(spin==2),(atk-outgoing)/22.,
        outgoing/22.,due[0]/22.,recv/22.,(total-recv)/22.,due[1]/22.,due[2]/22.,due[3]/22.};
    for(int j=0;j<12;++j)out.scalars[51+j]=static_cast<float>(f[j]);
}
static std::shared_ptr<Expansion> expand(const State& s,const Config& c,GeometryWork& work,Stats& counts,bool root_paths=false,bool include_hold=true){
    auto result=std::make_shared<Expansion>();
    result->potential=static_cast<float>(potential(s,c));
    if(s.dead)return result;
    for(int h=0;h<2;++h){
        if(h&&(s.used||!include_hold))break;
        State b=s;if(h)hold(b,c);
        if(b.dead||!valid(b,c,b.piece,b.x,b.y,b.r))continue;
        auto move_key=board_key(b.rows);
        for(int v:{b.piece,b.x,b.y,b.r,b.last,c.max_depth,c.soft,c.internal_dedup})add(move_key,v);
        std::shared_ptr<std::vector<Action>> ap;
        std::vector<std::string> local_paths;
        if(!root_paths)if(auto* cached=work.moves.get(move_key))ap=*cached;
        if(!ap){
            constexpr int cap=12*13*64;
            std::vector<I> metadata(cap*6);
            const int path_cap=root_paths?cap*(H+16+c.max_depth*5):0;
            std::vector<uint8_t> pathbuf(std::max(1,path_cap));
            const int count=tetris_enumerate_rows(b.rows.data(),H,W,shape(c,b.piece),c.kicks+80*b.piece,
                c.counts+8*b.piece,b.x,b.y,b.r,b.piece!=6,c.max_depth,c.soft,b.last==2,metadata.data(),cap,pathbuf.data(),path_cap);
            if(count<0)throw std::runtime_error("native reachability");
            std::unordered_set<std::string> unique;
            ap=std::make_shared<std::vector<Action>>();
            for(int i=0;i<count;++i){
                auto p=metadata.data()+6*i;Action a{p[0],p[1],p[2],0,p[3]};
                if(c.internal_dedup&&!unique.insert(landing(c,a,b.piece)).second)continue;
                ap->push_back(a);
                if(root_paths)local_paths.emplace_back(reinterpret_cast<const char*>(pathbuf.data()+p[4]),p[5]);
            }
            if(!root_paths)work.moves.put(move_key,ap);
        }
        const auto& actions=*ap;
        const int n=static_cast<int>(actions.size());if(!n)continue;
        using Pose=std::array<I,3>;
        std::vector<Pose> ordered;
        for(auto a:actions)ordered.push_back({a.x,a.y,a.r});
        auto poses=ordered;
        const bool reuse=c.geometry&&n<=512;
        if(reuse){std::sort(poses.begin(),poses.end());poses.erase(std::unique(poses.begin(),poses.end()),poses.end());}
        auto gkey=board_key(b.rows);add(gkey,b.piece);
        for(const auto& pose:poses)for(auto v:pose)add(gkey,v);
        std::shared_ptr<Geometry> geo;
        if(reuse)if(auto* old=work.geometry.get(gkey)){geo=*old;++counts.geometry_cache_hits;}
        if(!geo){
            geo=std::make_shared<Geometry>();const int m=static_cast<int>(poses.size());
            std::vector<I> flat;flat.reserve(m*3);for(auto p:poses)flat.insert(flat.end(),p.begin(),p.end());
            geo->placed.resize(m*H*W);geo->cleared.resize(m*H*W);geo->stats.resize(m*4);
            if(tetris_candidate_rows(b.rows.data(),H,2,shape(c,b.piece),flat.data(),m,
                geo->placed.data(),geo->cleared.data(),geo->stats.data()))throw std::runtime_error("native geometry");
            if(reuse){work.geometry.put(gkey,geo);++counts.geometry_cache_misses;}
        }
        const int draws=h&&s.hold==-1?2:1;
        for(int i=0;i<n;++i){
            auto a=actions[i];a.hold=h;Input in;
            const int j=reuse?static_cast<int>(std::lower_bound(poses.begin(),poses.end(),ordered[i])-poses.begin()):i;
            const auto* dst=geo->cleared.data()+j*H*W;
            std::copy(dst+2*W,dst+H*W,in.board.begin());
            auto& v=in.scalars;
            v[0]=static_cast<float>(s.queue[draws-1]);v[1]=static_cast<float>(h?s.piece:s.hold);
            for(int j=0;j<Q;++j)v[2+j]=static_cast<float>(j+draws<Q?s.queue[j+draws]:-1);
            const int lines=geo->stats[4*j],spin=lines?spin_at(c,geo->placed.data()+j*H*W,a,b.piece):0;
            const bool perfect=lines&&std::none_of(dst,dst+H*W,[](uint8_t x){return x!=0;});
            const int atk=attack(c,lines,spin,s.combo+1,s.b2b,perfect);
            v[7]=static_cast<float>(atk);
            for(int f=0;f<4;++f)v[8+f]=static_cast<float>(geo->stats[4*j+f]);
            v[12]=static_cast<float>(c.garbage);v[13]=static_cast<float>(c.garbage_total);
            in.action={float(a.x),float(a.y),float(a.r*90),float(b.piece),float(c.garbage)};
            context(s,c,in,result->potential);projected(s,c,in,lines,spin,atk);
            result->actions.push_back(a);result->inputs.push_back(std::move(in));
            if(root_paths)result->witnesses.push_back(std::move(local_paths[i]));
        }
    }
    return result;
}
// Match existing hold, witness replay, scoring and sampled garbage semantics.
static bool transition(State& s,const Config& c,Action a,const uint8_t* witness,int length){
    if(a.hold)hold(s,c);
    if(!s.dead){
        if(witness){
            I pose[4];
            if(tetris_replay_rows(s.rows.data(),H,W,shape(c,s.piece),c.kicks+80*s.piece,
                c.counts+8*s.piece,s.x,s.y,s.r,s.piece!=6,witness,length,pose))return false;
            a.x=pose[0];a.y=pose[1];a.r=pose[2];if(pose[3])s.last=pose[3];
        }else{s.last=a.last;}
        Rows out{};I st[3];
        if(tetris_lock_rows(s.rows.data(),H,shape(c,s.piece,a.r),a.x,a.y,s.piece==1,s.last==2,
            c.corners+8*a.r,out.data(),st))return false;
        s.rows=out;s.lines=st[0];s.spin=st[1];s.attack=attack(c,s.lines,s.spin,s.combo+1,s.b2b,s.lines&&st[2]);
        s.used=0;s.clear_total+=s.lines;s.score+=1+s.lines*s.lines*W;
        s.combo=s.lines?s.combo+1:-1;
        s.b2b=s.lines?((s.lines==4||s.spin)?s.b2b+1:0):s.b2b;
        s.generated_total+=s.attack;spawn(s,c);
    }
    s.clock+=1/s.rate;
    if(s.pending.empty()){
        s.sent=s.attack;s.cancelled=s.received=0;
    }else{
        std::vector<I> pending;std::vector<double> due;
        for(auto p:s.pending){pending.push_back(p.lines);due.push_back(p.due);}
        I st[4];
        if(tetris_garbage_rows(s.rows.data(),H,pending.data(),due.data(),static_cast<int>(pending.size()),
            s.attack,s.lines,c.block,c.cap,s.clock,c.messiness,&s.rng,st))throw std::runtime_error("native garbage");
        s.pending.clear();
        for(size_t i=0;i<pending.size();++i)if(pending[i])s.pending.push_back({pending[i],due[i]});
        s.sent=st[0];s.cancelled=st[1];s.received=st[2];s.dead|=st[3]!=0;
    }
    s.sent_total+=s.sent;s.cancelled_total+=s.cancelled;s.received_total+=s.received;
    s.dead|=!valid(s,c,s.piece,s.x,s.y,s.r);
    if(c.version==5)s.next_lock=s.clock+1/s.rate;
    return true;
}
struct Job {
    Node* node=nullptr;int root=0,scenario=0,placed=0,generated=0,tsd=0;
    bool started=false,done=false;std::vector<std::pair<Node*,int>> path;
    Result result;
};
struct Engine {
    const Config& c;Session& session;Stats& stats;Evaluate evaluate;Guard guard;void* user;
    Clock::time_point started=Clock::now();
    GeometryWork work;
    std::vector<std::unique_ptr<Node>> nodes;
    std::unordered_map<std::string,Node*> graph;
    std::unordered_set<std::string> boards,publics,sampled;
    std::unordered_map<std::string,std::vector<const Node*>> old_index;
    std::unordered_set<std::string> seeded_q;
    Engine(const Config& cfg,Session& mem,Stats& st,Evaluate ev,Guard gd,void* u):
        c(cfg),session(mem),stats(st),evaluate(ev),guard(gd),user(u){}
    void check(bool budget=true){
        if(guard&&guard(user))throw std::runtime_error("guard");
        if(budget&&c.budget_ms>0&&ms(started)>=c.budget_ms)throw Stopped{};
    }
    void begin_reroot(const State& observed){
        if(!c.reroot){session.drop_graph();return;}
        // No cross-game/all-position LRU in selective mode. Only retained
        // lookahead nodes may supply cross-placement neural evaluations.
        session.q.clear();session.expansions.clear();
        if(!c.reroot_eligible||!c.graph){session.drop_graph();return;}
        const auto t=Clock::now();
        const auto key=public_key(observed,c);
        std::deque<const Node*> worklist;
        for(const auto* root:session.retained_roots)
            if(root&&!root->s.dead&&public_key(root->s,c)==key&&same_last(root->s,observed)){
                ++stats.reroot_matches;worklist.push_back(root);
            }
        if(worklist.empty()){
            session.drop_graph();stats.cache_ms+=ms(t);return;
        }
        std::unordered_set<const Node*> seen;
        while(!worklist.empty()){
            auto* n=worklist.front();worklist.pop_front();
            if(!seen.insert(n).second)continue;
            old_index[public_key(n->s,c)].push_back(n);
            for(const auto& kv:n->children)if(kv.second.node)worklist.push_back(kv.second.node);
        }
        // The live root has executable witnesses and possibly redundant
        // actions; seed only exact observation keys, not action indices.
        if(auto it=old_index.find(key);it!=old_index.end())
            for(const auto* n:it->second)if(complete_expansion(*n))
                for(size_t i=0;i<n->expansion->inputs.size();++i){
                    auto k=input_key(n->expansion->inputs[i],c.scalar_count);
                    session.q.put(k,n->expansion->q[i]);seeded_q.insert(std::move(k));
                }
        stats.cache_ms+=ms(t);
    }
    void graft(Node& n){
        if(old_index.empty())return;
        const auto t=Clock::now();
        auto it=old_index.find(public_key(n.s,c));
        if(it==old_index.end()){stats.cache_ms+=ms(t);return;}
        for(const auto* old:it->second)if(complete_expansion(*old)){
            n.expansion=old->expansion;assign(n);
            ++stats.reroot_nodes;stats.reroot_inputs+=static_cast<int>(n.expansion->inputs.size());
            break;
        }
        // A shifted depth normally invalidates the old value backups.
        // Only identical remaining horizon AND relevant sampled future
        // allow old visits/returns to inform selection. Never pool scenarios.
        if(n.expansion)for(const auto* old:it->second)
            if(old->expansion==n.expansion&&exact_horizon(*old,n)){
                for(const auto& kv:old->children)if(kv.second.visits>0){
                    n.warm.emplace(kv.first,std::make_pair(kv.second.visits,kv.second.total));
                    n.warm_visits+=kv.second.visits;
                }
                stats.reroot_visits+=n.warm_visits;break;
            }
        stats.cache_ms+=ms(t);
    }
    bool old_transition(const Node& n,int index,const Action& a,State& out){
        if(old_index.empty())return false;
        auto it=old_index.find(public_key(n.s,c));
        if(it==old_index.end())return false;
        for(const auto* old:it->second){
            if(!complete_expansion(*old))continue;
            // Exact public state implies the same internal action order.
            // Still check the action tuple before using a stored edge.
            if(index<0||static_cast<size_t>(index)>=old->expansion->actions.size()||
               !same_action(a,old->expansion->actions[index]))continue;
            auto edge=old->children.find(index);
            if(edge!=old->children.end()&&reuse_transition(*old,edge->second,n.s,c,out)){
                ++stats.reroot_edges;return true;
            }
        }
        return false;
    }
    void retain(const std::vector<Node*>& trees,const std::vector<int>& roots,int selected){
        // No raw pointers escape except edges between nodes owned by the
        // retained graph. A strict node cap and approximate byte cap bound
        // memory, irrespective of episode length or position universe.
        const auto t=Clock::now();
        session.drop_graph();
        if(!c.reroot)return;
        if(!c.reroot_eligible||!c.graph||!stats.complete){session.q.clear();session.expansions.clear();return;}
        auto selected_it=std::find(roots.begin(),roots.end(),selected);
        if(selected_it==roots.end())return;
        const size_t offset=static_cast<size_t>(selected_it-roots.begin())*c.scenarios;
        std::deque<Node*> todo;
        std::vector<Node*> candidates;
        for(int j=0;j<c.scenarios;++j){
            auto it=trees[offset+j]->children.find(selected);
            if(it!=trees[offset+j]->children.end()&&it->second.node&&!it->second.node->s.dead){
                candidates.push_back(it->second.node);todo.push_back(it->second.node);
            }
        }
        constexpr size_t max_nodes=512,max_bytes=16u*1024u*1024u;
        std::unordered_set<Node*> kept;
        size_t bytes=0;
        while(!todo.empty()&&kept.size()<max_nodes){
            Node* n=todo.front();todo.pop_front();
            if(kept.count(n))continue;
            const size_t cost=retained_size(*n);
            if(cost>max_bytes-bytes)continue;
            kept.insert(n);bytes+=cost;
            std::vector<int> order;
            for(const auto& kv:n->children)if(kv.second.node)order.push_back(kv.first);
            std::sort(order.begin(),order.end());
            for(int a:order)todo.push_back(n->children.at(a).node);
        }
        for(auto* n:candidates)if(kept.count(n)&&
            std::find(session.retained_roots.begin(),session.retained_roots.end(),n)==session.retained_roots.end())
            session.retained_roots.push_back(n);
        for(auto& n:nodes)if(n&&kept.count(n.get())){
            for(auto it=n->children.begin();it!=n->children.end();){
                if(it->second.node&&!kept.count(it->second.node))it=n->children.erase(it);
                else ++it;
            }
            // Do not carry inherited priors forward recursively.
            n->warm.clear();n->warm_visits=0;
            session.retained.push_back(std::move(n));
        }
        // Intra-decision LRU data outside the selected reachable subgraph
        // is not retained between placements.
        session.q.clear();session.expansions.clear();
        stats.retained_nodes=static_cast<int>(session.retained.size());
        stats.retained_bytes=static_cast<int>(bytes);
        stats.cache_ms+=ms(t);
    }
    Node* make(State s,int remaining,bool root=false){
        if(!root&&(c.graph||c.coverage)){
            auto t=Clock::now();auto key=sampled_key(s,c,remaining);
            if(c.coverage){boards.insert(board_key(s.rows));publics.insert(public_key(s,c));sampled.insert(key);}
            if(c.graph){
                auto it=graph.find(key);
                if(it!=graph.end()){++stats.graph_hits;stats.cache_ms+=ms(t);return it->second;}
                nodes.push_back(std::make_unique<Node>(std::move(s),remaining));auto* n=nodes.back().get();
                if(graph.size()<8192){graph.emplace(std::move(key),n);++stats.graph_nodes;}
                stats.cache_ms+=ms(t);graft(*n);return n;
            }
            stats.cache_ms+=ms(t);
        }
        nodes.push_back(std::make_unique<Node>(std::move(s),remaining));return nodes.back().get();
    }
    void predict(const std::vector<const Input*>& inputs,std::vector<double>& out,int limit,bool budget=true){
        out.resize(inputs.size());if(inputs.empty())return;
        auto t=Clock::now();
        std::vector<const Input*> pending;
        std::vector<std::string> keys;
        std::vector<std::vector<size_t>> scatter;
        std::unordered_map<std::string,size_t> waiting;
        for(size_t i=0;i<inputs.size();++i){
            if(c.qcache){
                auto key=input_key(*inputs[i],c.scalar_count);
                if(auto* q=session.q.get(key)){
                    out[i]=*q;++stats.sample_hits;
                    if(seeded_q.count(key))++stats.reroot_q_hits;
                    continue;
                }
                auto it=waiting.find(key);
                if(it!=waiting.end()){scatter[it->second].push_back(i);++stats.frontier_duplicates;continue;}
                waiting.emplace(key,pending.size());keys.push_back(std::move(key));++stats.sample_misses;
            }
            pending.push_back(inputs[i]);scatter.push_back({i});
        }
        stats.cache_ms+=ms(t);
        const size_t batch=limit>0?size_t(limit):std::max<size_t>(1,pending.size());
        for(size_t begin=0;begin<pending.size();begin+=batch){
            check(budget);const size_t n=std::min(batch,pending.size()-begin);
            auto pack_start=Clock::now();
            std::vector<uint8_t> b(n*V);std::vector<float> s(n*c.scalar_count),a(n*A);
            std::vector<double> values(n);
            for(size_t j=0;j<n;++j){
                const Input& in=*pending[begin+j];
                std::copy(in.board.begin(),in.board.end(),b.begin()+j*V);
                std::copy_n(in.scalars.begin(),c.scalar_count,s.begin()+j*c.scalar_count);
                std::copy(in.action.begin(),in.action.end(),a.begin()+j*A);
            }
            stats.cache_ms+=ms(pack_start);
            auto infer=Clock::now();
            if(evaluate(user,b.data(),s.data(),a.data(),static_cast<int>(n),c.scalar_count,values.data()))
                throw std::runtime_error("inference callback");
            stats.inference_ms+=ms(infer);stats.evaluated_candidates+=static_cast<int>(n);++stats.predictions;
            t=Clock::now();
            for(size_t j=0;j<n;++j){
                const size_t p=begin+j;const double value=values[j];
                if(!std::isfinite(value))throw std::runtime_error("nonfinite Q");
                if(c.qcache)session.q.put(keys[p],value);
                for(auto i:scatter[p])out[i]=value;
            }
            stats.cache_ms+=ms(t);
        }
    }
    void assign(Node& n){
        auto& q=n.expansion->q;const int count=static_cast<int>(q.size());
        n.order.resize(count);n.prior.resize(count);
        if(!count)return;
        const double best=*std::max_element(q.begin(),q.end());double sum=0;
        for(int i=0;i<count;++i){n.order[i]=i;sum+=(n.prior[i]=std::exp(std::max(-60.,std::min(0.,(q[i]-best)/c.temperature))));}
        for(auto& p:n.prior)p/=sum;
        std::stable_sort(n.order.begin(),n.order.end(),[&](int a,int b){return q[a]>q[b];});
    }
    void prepare(const std::vector<Node*>& frontier){
        std::unordered_set<Node*> seen;
        std::unordered_map<std::string,std::shared_ptr<Expansion>> waiting;
        std::vector<std::pair<std::string,std::shared_ptr<Expansion>>> pending;
        std::vector<Node*> assignable;
        for(auto* n:frontier){
            if(n->expansion||!seen.insert(n).second)continue;
            check();auto t=Clock::now();std::string key;
            if(c.persistent){
                key=public_key(n->s,c);
                if(auto* old=session.expansions.get(key)){n->expansion=*old;++stats.expansion_hits;}
                else if(auto it=waiting.find(key);it!=waiting.end()){n->expansion=it->second;++stats.expansion_hits;}
                else ++stats.expansion_misses;
            }
            stats.cache_ms+=ms(t);assignable.push_back(n);
            if(n->expansion)continue;
            t=Clock::now();n->expansion=expand(n->s,c,work,stats);
            stats.candidate_ms+=ms(t);stats.pathless_candidates+=static_cast<int>(n->expansion->actions.size());
            if(c.persistent)waiting.emplace(key,n->expansion);
            pending.emplace_back(std::move(key),n->expansion);
        }
        if(c.batch>0){
            std::vector<const Input*> flat;
            for(auto& p:pending)for(auto& input:p.second->inputs)flat.push_back(&input);
            std::vector<double> q;predict(flat,q,c.batch);size_t offset=0;
            for(auto& p:pending){auto& e=*p.second;e.q.assign(q.begin()+offset,q.begin()+offset+e.inputs.size());offset+=e.inputs.size();}
        }else for(auto& p:pending){
            std::vector<const Input*> flat;for(auto& x:p.second->inputs)flat.push_back(&x);
            predict(flat,p.second->q,0);
        }
        for(auto& p:pending)if(c.persistent)session.expansions.put(p.first,p.second);
        for(auto* n:assignable)assign(*n);
    }
    Edge& child(Node& n,int i,const Action& a,const uint8_t* witness=nullptr,int len=0){
        if(auto it=n.children.find(i);it!=n.children.end())return it->second;
        auto t=Clock::now();State s=n.s;Edge edge;
        const bool reused=!witness&&old_transition(n,i,a,s);
        if(!reused&&!transition(s,c,a,witness,len))edge.reward=-10.;
        else{
            edge.reward=std::min(1.,.05*s.sent+.025*s.cancelled)-10.*s.dead;
            stats.simulation_ms+=ms(t);edge.node=make(std::move(s),n.remaining-1);t=Clock::now();
        }
        stats.simulation_ms+=ms(t);++stats.expanded;
        return n.children.emplace(i,edge).first->second;
    }
    int select(const Node& n) const{
        const int node_visits=n.visits+n.warm_visits;
        if(!node_visits)return n.order[0];
        const int allowed=static_cast<int>(std::min<double>(n.order.size(),std::max(1.,std::ceil(c.k*std::pow(node_visits+1.,c.alpha)))));
        int best=-1;double top=0;
        for(int j=0;j<allowed;++j){
            const int i=n.order[j];int visits=0;double total=0,q=n.expansion->q[i]+n.expansion->potential;
            if(auto it=n.children.find(i);it!=n.children.end()){visits=it->second.visits;total=it->second.total;}
            if(auto it=n.warm.find(i);it!=n.warm.end()){visits+=it->second.first;total+=it->second.second;}
            if(visits)q=total/visits;
            q+=c.exploration*n.prior[i]*std::sqrt(double(node_visits))/(1+visits);
            if(best<0||q>top){best=i;top=q;}
        }
        return best;
    }
    void finish(Job& job,double value){
        for(auto it=job.path.rbegin();it!=job.path.rend();++it){
            auto& e=it->first->children.at(it->second);
            value=e.reward+.99*value;++e.visits;e.total+=value;++it->first->visits;
        }
        job.result={value,job.placed,job.generated,job.tsd,
            int(job.node&&!job.node->s.dead&&job.placed==c.depth&&job.node->expansion&&!job.node->expansion->actions.empty())};
        job.done=true;
    }
    Node* advance(Job& job,const Action& root,const uint8_t* witness,int len){
        check();
        if(job.done)return nullptr;
        if(job.started){
            auto& ex=*job.node->expansion;
            if(job.placed>=c.depth||ex.actions.empty()){
                finish(job,ex.q.empty()?-10.:*std::max_element(ex.q.begin(),ex.q.end())+ex.potential);
                return nullptr;
            }
        }
        Node* parent=job.node;
        const int i=job.started?select(*parent):job.root;
        auto& edge=job.started?child(*parent,i,parent->expansion->actions[i]):child(*parent,i,root,witness,len);
        job.started=true;job.path.emplace_back(parent,i);job.node=edge.node;
        if(!job.node){finish(job,0.);return nullptr;}
        ++job.placed;job.generated+=job.node->s.sent+job.node->s.cancelled;
        job.tsd|=job.node->s.lines==2&&job.node->s.spin==2;
        if(job.node->s.dead){finish(job,0.);return nullptr;}
        return job.node;
    }
    void coverage_done(){
        stats.unique_boards=static_cast<int>(boards.size());stats.unique_public_states=static_cast<int>(publics.size());
        stats.unique_sampled_states=static_cast<int>(sampled.size());
    }
};
} // namespace fullsearch

EXPORT void* tetris_full_session_create() noexcept {
    try{return new fullsearch::Session();}catch(...){return nullptr;}
}
EXPORT void tetris_full_session_destroy(void* p) noexcept {delete static_cast<fullsearch::Session*>(p);}
// ABI uses flat primitive arrays. Initial occupancy is public; sampled bags
// are supplied explicitly, never obtained from the live simulator's RNG.
EXPORT int tetris_full_search(
    void* session,const fullsearch::Config* config,const uint16_t* rows,
    const int32_t* initial,const double* clocks,const int32_t* pending,const double* due,int packets,
    const int32_t* bags,int bag_count,const uint64_t* seeds,
    const int32_t* actions,const uint8_t* paths,const int32_t* offsets,int root_count,
    const uint8_t* root_boards,const float* root_scalars,const float* root_actions,
    fullsearch::Evaluate evaluate,fullsearch::Guard guard,void* user,
    fullsearch::Stats* stats,int32_t* root_indices,double* root_q,double* scores,fullsearch::Result* results) noexcept {
    using namespace fullsearch;
    try{
        if(!session||!config||!rows||!initial||!clocks||!bags||!seeds||!actions||!paths||!offsets||
           !root_boards||!root_scalars||!root_actions||!evaluate||!stats||!root_indices||!root_q||!scores||!results)return -1;
        const Config& c=*config;
        if(root_count<1||root_count>20000||c.depth<1||c.depth>14||c.root_width<1||c.scenarios<1||
           c.simulations<1||bag_count<2*c.depth+2||bag_count>BAG||packets<0||
           c.scalar_count!=(c.version==5?64:c.version==4?52:51)||c.version<3||c.version>5)return -1;
        *stats=Stats{};
        Engine e(c,*static_cast<Session*>(session),*stats,evaluate,guard,user);
        State s;std::copy_n(rows,H,s.rows.begin());
        s.piece=initial[0];s.hold=initial[1];s.x=initial[2];s.y=initial[3];s.r=initial[4];s.last=initial[5];
        s.used=initial[6];s.dead=initial[7];s.combo=initial[8];s.b2b=initial[9];
        std::copy_n(initial+10,Q,s.queue.begin());
        s.lines=initial[15];s.spin=initial[16];s.attack=initial[17];
        s.clock=clocks[0];s.rate=clocks[1];s.next_lock=clocks[2];
        for(int i=0;i<packets;++i)s.pending.push_back({pending[i],due[i]});
        if(s.piece<0||s.piece>6||s.hold< -1||s.hold>6||s.r<0||s.r>3||s.rate<=0)return -1;
        for(int x:s.queue)if(x<0||x>6)return -1;
        for(int i=0;i<c.scenarios*bag_count;++i)if(bags[i]<0||bags[i]>6)return -1;
        e.begin_reroot(s);
        std::vector<Action> ra;std::vector<Input> root_inputs(root_count);std::vector<const Input*> inputs;
        for(int i=0;i<root_count;++i){
            const I* a=actions+5*i;
            if(a[2]<0||a[2]>3||a[3]<0||a[3]>1||a[4]<0||a[4]>2||offsets[i+1]<=offsets[i])return -1;
            ra.push_back({a[0],a[1],a[2],a[3],a[4]});
            auto& in=root_inputs[i];
            std::copy_n(root_boards+i*V,V,in.board.begin());
            std::copy_n(root_scalars+i*c.scalar_count,c.scalar_count,in.scalars.begin());
            std::copy_n(root_actions+i*A,A,in.action.begin());
            inputs.push_back(&in);
        }
        std::vector<double> q;e.predict(inputs,q,0,false);std::copy(q.begin(),q.end(),root_q);
        std::vector<int> order(root_count);
        for(int i=0;i<root_count;++i)order[i]=i;
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return q[a]>q[b];});
        stats->baseline=stats->selected=order[0];
        std::unordered_set<std::string> unique;
        std::vector<int> roots;
        for(int i:order){
            const auto a=ra[i];const int piece=a.hold?(s.hold==-1?s.queue[0]:s.hold):s.piece;
            if(c.root_dedup&&!unique.insert(landing(c,a,piece)).second){++stats->root_duplicates;continue;}
            roots.push_back(i);if(static_cast<int>(roots.size())>=c.root_width)break;
        }
        stats->root_count=static_cast<int>(roots.size());std::copy(roots.begin(),roots.end(),root_indices);
        // Hidden cells were already removed by the public adapter.
        std::vector<fullsearch::Node*> trees;const size_t jobs_count=roots.size()*c.scenarios;
        for(int root:roots)for(int j=0;j<c.scenarios;++j){
            (void)root;State state=s;
            std::copy_n(bags+j*bag_count,bag_count,state.bag.begin());
            state.bag_count=bag_count;state.rng=seeds[j];
            trees.push_back(e.make(std::move(state),c.depth,true));
        }
        try{
            for(int round=0;round<c.simulations;++round){
                std::vector<Job> jobs(jobs_count);size_t n=0;
                for(int root:roots)for(int j=0;j<c.scenarios;++j){
                    jobs[n].node=trees[n];jobs[n].root=root;jobs[n].scenario=j;++n;
                }
                if(c.batch>0){
                    while(true){
                        bool active=false;std::vector<fullsearch::Node*> frontier;
                        for(auto& job:jobs)if(!job.done){
                            active=true;const int i=job.root;
                            if(auto* next=e.advance(job,ra[i],paths+offsets[i],offsets[i+1]-offsets[i]))frontier.push_back(next);
                        }
                        if(!active)break;e.prepare(frontier);
                    }
                }else for(auto& job:jobs)while(!job.done){
                    const int i=job.root;
                    if(auto* next=e.advance(job,ra[i],paths+offsets[i],offsets[i+1]-offsets[i]))e.prepare({next});
                }
                for(size_t i=0;i<jobs_count;++i)results[round*jobs_count+i]=jobs[i].result;
                ++stats->complete;
            }
        }catch(const Stopped&){}
        if(stats->complete){
            double best=-std::numeric_limits<double>::infinity();
            for(size_t i=0;i<roots.size();++i){
                double score=0;
                for(int j=0;j<c.scenarios;++j){
                    double value=c.backup_mean?0:-std::numeric_limits<double>::infinity();
                    for(int r=0;r<stats->complete;++r){
                        const double v=results[r*jobs_count+i*c.scenarios+j].value;
                        value=c.backup_mean?value+v:std::max(value,v);
                    }
                    score+=c.backup_mean?value/stats->complete:value;
                }
                scores[i]=score/c.scenarios;if(scores[i]>best){best=scores[i];stats->selected=roots[i];}
            }
        }
        e.coverage_done();e.retain(trees,roots,stats->selected);return 0;
    }catch(...){return -2;}
}

EXPORT int tetris_full_probe(
    const fullsearch::Config* config,const uint16_t* rows,const int32_t* initial,const double* clocks,
    const int32_t* pending,const double* due,int packets,const int32_t* bag,int bag_count,
    int32_t* actions,uint8_t* boards,float* scalars,float* features,int cap,
    int root_paths,int include_hold,uint8_t* paths,int path_cap,int32_t* offsets) noexcept {
    using namespace fullsearch;
    try{
        if(!config||!rows||!initial||!clocks||!bag||!actions||!boards||!scalars||!features||
            cap<1||bag_count<2||bag_count>BAG||packets<0)return -1;
        const Config& c=*config;
        if(c.version<3||c.version>5||c.scalar_count!=(c.version==5?64:c.version==4?52:51))return -1;
        State s;std::copy_n(rows,H,s.rows.begin());
        s.piece=initial[0];s.hold=initial[1];s.x=initial[2];s.y=initial[3];s.r=initial[4];s.last=initial[5];
        s.used=initial[6];s.dead=initial[7];s.combo=initial[8];s.b2b=initial[9];
        std::copy_n(initial+10,Q,s.queue.begin());
        s.lines=initial[15];s.spin=initial[16];s.attack=initial[17];
        s.clock=clocks[0];s.rate=clocks[1];s.next_lock=clocks[2];
        s.opponent_height=clocks[3];s.opponent_pending=clocks[4];s.opponent_rate=clocks[5];
        for(int i=0;i<packets;++i)s.pending.push_back({pending[i],due[i]});
        std::copy_n(bag,bag_count,s.bag.begin());s.bag_count=bag_count;
        if(s.piece<0||s.piece>6||s.hold< -1||s.hold>6||s.r<0||s.r>3||s.rate<=0)return -1;
        for(auto p:s.queue)if(p<0||p>6)return -1;
        for(int i=0;i<bag_count;++i)if(bag[i]<0||bag[i]>6)return -1;
        GeometryWork work;Stats stats;auto e=expand(s,c,work,stats,root_paths!=0,include_hold!=0);
        const int count=static_cast<int>(e->actions.size());if(count>cap)return -1;
        if(root_paths&&(!paths||!offsets||path_cap<0))return -1;
        int used=0;if(root_paths)offsets[0]=0;
        for(int i=0;i<count;++i){
            auto a=e->actions[i];I meta[]={a.x,a.y,a.r,a.hold,a.last};
            std::copy_n(meta,5,actions+5*i);
            auto& in=e->inputs[i];
            std::copy_n(in.board.begin(),V,boards+V*i);
            std::copy_n(in.scalars.begin(),c.scalar_count,scalars+c.scalar_count*i);
            std::copy_n(in.action.begin(),A,features+A*i);
            if(root_paths){
                const auto& seq=e->witnesses[i];if(seq.size()>static_cast<size_t>(path_cap-used))return -1;
                std::copy(seq.begin(),seq.end(),paths+used);used+=static_cast<int>(seq.size());offsets[i+1]=used;
            }
        }
        return count;
    }catch(...){return -2;}
}
