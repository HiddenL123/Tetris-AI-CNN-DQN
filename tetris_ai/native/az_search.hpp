// V2 PUCT: decision nodes contain PUBLIC states; every traversed action
// samples an explicit stochastic outcome, not a hidden determinized tail.
// Included after full_search.hpp. Shared native lock/garbage/reachability.
#include <random>
namespace azsearch {
using namespace fullsearch;
using Eval=int(*)(void*,int,const uint16_t*,const I*,const double*,const I*,const I*,const double*,
                  const I*,const I*,double*,double*);
struct Report {
    int completed=0,expanded=0,batches=0,graph_hits=0,chance_samples=0,
        chance_outcomes=0,reroot_match=0,reused=0,retained=0,selected=-1;
    double value=0;
};
struct Edge {
    int visits=0,virtuals=0;
    double total=0.;
    std::vector<std::string> outcomes;
};
struct Node {
    State s;int mask=0;
    bool ready=false,retained_eval=false;
    double value=0.;
    int visits=0,virtuals=0;
    std::vector<Action> actions;
    std::vector<double> prior;
    std::vector<Edge> edges;
    std::vector<int> order;
    Node(State v,int m):s(std::move(v)),mask(m){}
};
using Graph=std::unordered_map<std::string,std::unique_ptr<Node>>;
struct Session {Graph nodes;std::vector<std::string> roots;};
static std::string key(const State& s,int mask,const Config& c){
    auto k=public_key(s,c);
    for(int v:{mask,s.lines,s.spin,s.attack})add(k,v);
    return k;
}
static std::vector<Action> moves(const State& s,const Config& c){
    std::vector<Action> a;
    if(s.dead)return a;
    constexpr int cap=12*13*64;
    std::vector<I> metadata(cap*6);uint8_t dummy=0;
    for(int h=0;h<2;++h){
        if(h&&s.used)break;
        State b=s;b.bag_count=2;b.draw=0;b.bag[0]=b.bag[1]=0;
        if(h)hold(b,c);
        if(b.dead||!valid(b,c,b.piece,b.x,b.y,b.r))continue;
        int n=tetris_enumerate_rows(b.rows.data(),H,W,shape(c,b.piece),c.kicks+80*b.piece,
            c.counts+8*b.piece,b.x,b.y,b.r,b.piece!=6,c.max_depth,c.soft,
            !c.soft&&b.last==2,metadata.data(),cap,&dummy,0);
        if(n<0)throw std::runtime_error("V2 native legal moves");
        for(int i=0;i<n;++i){auto p=metadata.data()+6*i;a.push_back({p[0],p[1],p[2],h,p[3]});}
    }
    return a;
}
static int draw(int& mask,std::mt19937_64& rng){
    if(!mask)mask=127;
    int n=0;for(int i=0;i<7;++i)if(mask&(1<<i))++n;
    int j=std::uniform_int_distribution<int>(0,n-1)(rng);
    for(int i=0;i<7;++i)if(mask&(1<<i)){if(j--==0){mask^=1<<i;return i;}}
    throw std::runtime_error("V2 draw");
}
struct Job {
    Node* leaf=nullptr;double value=0.;
    struct Step {Node* n;int a;double reward;};
    std::vector<Step> path;
};
struct Search {
    const Config& c;Session& session;Report& report;Eval eval;void* user;
    std::mt19937_64 rng;
    Node* root=nullptr;
    std::vector<double> root_prior;
    std::vector<int> root_order;
    const uint8_t* paths;const I* offsets;
    int depth,simulations,batch;
    double cpuct,k,alpha;
    Search(const Config& config,Session& mem,Report& r,Eval e,void* u,uint64_t seed,
           const uint8_t* p,const I* o,int d,int sims,int b,double cp,double wk,double wa):
        c(config),session(mem),report(r),eval(e),user(u),rng(seed),paths(p),offsets(o),
        depth(d),simulations(sims),batch(b),cpuct(cp),k(wk),alpha(wa){}
    Node* intern(State s,int mask,const std::string& id){
        auto it=session.nodes.find(id);
        if(it!=session.nodes.end()){
            ++report.graph_hits;
            if(it->second->retained_eval){++report.reused;it->second->retained_eval=false;}
            return it->second.get();
        }
        auto p=std::make_unique<Node>(std::move(s),mask);auto* n=p.get();
        session.nodes.emplace(id,std::move(p));return n;
    }
    void evaluate(const std::vector<Node*>& requested){
        std::vector<Node*> nodes;std::unordered_set<Node*> seen;
        std::vector<uint16_t> rows;std::vector<I> meta,po{0},pl,ao{0},actions;
        std::vector<double> clocks,due;
        for(auto* n:requested){
            if(!n||n->ready||!seen.insert(n).second)continue;
            if(n->s.dead){n->value=0;n->ready=true;continue;}
            if(n!=root)n->actions=moves(n->s,c);
            if(n->actions.empty()){n->value=-10.;n->ready=true;continue;}
            nodes.push_back(n);auto& s=n->s;
            rows.insert(rows.end(),s.rows.begin(),s.rows.end());
            for(int v:{s.piece,s.hold,s.x,s.y,s.r,s.last,s.used,s.dead,s.combo,s.b2b})meta.push_back(v);
            meta.insert(meta.end(),s.queue.begin(),s.queue.end());
            for(int v:{s.lines,s.spin,s.attack,n->mask})meta.push_back(v);
            clocks.push_back(s.clock);clocks.push_back(s.rate);
            for(auto p:s.pending){pl.push_back(p.lines);due.push_back(p.due);}
            po.push_back(static_cast<I>(pl.size()));
            for(auto a:n->actions)for(int v:{a.x,a.y,a.r,a.hold,a.last})actions.push_back(v);
            ao.push_back(static_cast<I>(actions.size()/5));
        }
        if(nodes.empty())return;
        std::vector<double> priors(ao.back()),values(nodes.size());
        if(eval(user,static_cast<int>(nodes.size()),rows.data(),meta.data(),clocks.data(),
                po.data(),pl.data(),due.data(),ao.data(),actions.data(),priors.data(),values.data()))
            throw std::runtime_error("V2 policy callback");
        ++report.batches;report.expanded+=static_cast<int>(nodes.size());
        for(size_t i=0;i<nodes.size();++i){
            auto* n=nodes[i];n->value=values[i];
            if(!std::isfinite(n->value))throw std::runtime_error("V2 value");
            n->prior.assign(priors.begin()+ao[i],priors.begin()+ao[i+1]);
            double sum=0.;for(double p:n->prior){if(p<0||!std::isfinite(p))throw std::runtime_error("V2 prior");sum+=p;}
            if(!(sum>0)||!std::isfinite(sum))throw std::runtime_error("V2 prior sum");
            for(auto& p:n->prior)p/=sum;
            n->order.resize(n->prior.size());for(size_t j=0;j<n->order.size();++j)n->order[j]=static_cast<int>(j);
            std::stable_sort(n->order.begin(),n->order.end(),[&](int a,int b){return n->prior[a]>n->prior[b];});
            n->edges.resize(n->actions.size());n->ready=true;
        }
    }
    int select(Node* n){
        const auto& p=n==root?root_prior:n->prior;
        const auto& order=n==root?root_order:n->order;
        int allowed=std::min<int>(static_cast<int>(order.size()),std::max(1,int(std::ceil(k*std::pow(n->visits+n->virtuals+1.,alpha)))));
        double scale=std::sqrt(n->visits+n->virtuals+1.),best=-std::numeric_limits<double>::infinity();
        int result=order[0];
        for(int j=0;j<allowed;++j){
            int a=order[j];const auto& e=n->edges[a];
            // State value as first-play estimate, not action Q.
            double q=e.visits?e.total/e.visits:n->value;
            double u=q-.25*e.virtuals+cpuct*p[a]*scale/(1+e.visits+e.virtuals);
            if(u>best){best=u;result=a;}
        }
        return result;
    }
    Job traverse(){
        Job job;Node* n=root;
        for(int d=0;d<depth;++d){
            if(!n->ready||n->s.dead||n->actions.empty())break;
            int ai=select(n);auto& e=n->edges[ai];State s=n->s;
            int mask=n->mask;const auto a=n->actions[ai];
            const int draws=1+int(a.hold&&s.hold==-1);
            s.draw=0;s.bag_count=draws;
            for(int j=0;j<draws;++j)s.bag[j]=draw(mask,rng);
            s.rng=rng();
            // Actual root witnesses are replayed. Internal moves were
            // enumerated on the exact public state and use direct lock.
            const uint8_t* witness=n==root?paths+offsets[ai]:nullptr;
            const int len=n==root?offsets[ai+1]-offsets[ai]:0;
            if(!transition(s,c,a,witness,len))throw std::runtime_error("V2 native transition");
            // A failed hold spawn may consume fewer than requested draws.
            if(s.draw!=draws&&!s.dead)throw std::runtime_error("V2 draw accounting");
            if(s.draw!=draws){mask=n->mask;for(int j=0;j<s.draw;++j){if(!mask)mask=127;mask^=1<<s.bag[j];}}
            const double reward=std::min(1.,.05*s.sent+.025*s.cancelled)-10.*s.dead;
            auto id=key(s,mask,c);++report.chance_samples;
            if(std::find(e.outcomes.begin(),e.outcomes.end(),id)==e.outcomes.end()){
                e.outcomes.push_back(id);++report.chance_outcomes;
            }
            ++e.virtuals;++n->virtuals;job.path.push_back({n,ai,reward});
            n=intern(std::move(s),mask,id);
            if(n->s.dead){n->ready=true;n->value=0.;break;}
        }
        job.leaf=n;return job;
    }
    void backup(Job& job){
        double v=job.leaf->value;
        for(auto it=job.path.rbegin();it!=job.path.rend();++it){
            auto& e=it->n->edges[it->a];v=it->reward+.99*v;
            --e.virtuals;--it->n->virtuals;++e.visits;++it->n->visits;e.total+=v;
        }
    }
    void retain(int choice){
        // Keep only evaluations reachable through the played root action.
        // Fresh search visits (not stale counts or old root noise) next turn.
        std::deque<std::string> queue;
        for(auto& id:root->edges[choice].outcomes)queue.push_back(id);
        auto selected=root->edges[choice].outcomes;
        Graph keep;size_t bytes=0;
        while(!queue.empty()&&keep.size()<512){
            auto id=std::move(queue.front());queue.pop_front();
            auto it=session.nodes.find(id);if(it==session.nodes.end())continue;
            auto& n=*it->second;
            if(!n.ready)continue;
            size_t cost=sizeof(Node)+id.size()+n.actions.size()*sizeof(Action)+
                n.prior.size()*sizeof(double)+n.order.size()*sizeof(int)+n.edges.size()*sizeof(Edge)+
                n.s.pending.size()*sizeof(Packet);
            if(bytes+cost>16u*1024u*1024u)continue;
            bytes+=cost;
            for(auto& e:n.edges)for(auto& child:e.outcomes)queue.push_back(child);
            n.edges.clear();n.edges.resize(n.actions.size());n.visits=n.virtuals=0;n.retained_eval=true;
            keep.emplace(id,std::move(it->second));session.nodes.erase(it);
        }
        session.roots.clear();for(auto& id:selected)if(keep.count(id))session.roots.push_back(id);
        session.nodes=std::move(keep);report.retained=static_cast<int>(session.nodes.size());
    }
    void run(State s,int mask,const std::vector<Action>& actions,double noise,double noise_alpha,double temperature,I* visits,double* priors){
        auto id=key(s,mask,c);
        bool match=std::find(session.roots.begin(),session.roots.end(),id)!=session.roots.end();
        if(!match)session.nodes.clear();else{report.reroot_match=1;}
        root=intern(std::move(s),mask,id);
        if(root->ready){
            bool same=root->actions.size()==actions.size();
            if(same)for(size_t i=0;i<actions.size();++i)if(!same_action(root->actions[i],actions[i])){same=false;break;}
            if(!same){root->ready=false;root->edges.clear();root->prior.clear();root->order.clear();if(report.reused)--report.reused;}
        }
        root->actions=actions;evaluate({root});
        if(root->prior.empty())throw std::runtime_error("V2 root has no policy");
        root_prior=root->prior;
        if(noise>0){
            std::gamma_distribution<double> g(noise_alpha,1.);
            std::vector<double> n(root_prior.size());double sum=0.;for(auto& v:n){v=g(rng);sum+=v;}
            if(sum>0)for(size_t i=0;i<n.size();++i)root_prior[i]=(1-noise)*root_prior[i]+noise*n[i]/sum;
        }
        root_order=root->order;
        std::stable_sort(root_order.begin(),root_order.end(),[&](int a,int b){return root_prior[a]>root_prior[b];});
        while(report.completed<simulations){
            int count=std::min(batch,simulations-report.completed);
            std::vector<Job> jobs;std::vector<Node*> leaves;
            for(int j=0;j<count;++j){jobs.push_back(traverse());leaves.push_back(jobs.back().leaf);}
            evaluate(leaves);
            for(auto& j:jobs){if(j.path.empty())throw std::runtime_error("V2 empty rollout");backup(j);++report.completed;}
        }
        int best=0;double maxlog=-std::numeric_limits<double>::infinity(),total=0.;
        for(size_t i=0;i<actions.size();++i){
            visits[i]=root->edges[i].visits;priors[i]=root->prior[i];total+=root->edges[i].total;
            if(visits[i]>visits[best]||(visits[i]==visits[best]&&root->prior[i]>root->prior[best]))best=static_cast<int>(i);
            if(visits[i])maxlog=std::max(maxlog,std::log(double(visits[i])));
        }
        int choice=best;
        if(temperature>0){
            std::vector<double> w(actions.size());for(size_t i=0;i<w.size();++i)if(visits[i])w[i]=std::exp((std::log(double(visits[i]))-maxlog)/temperature);
            choice=std::discrete_distribution<int>(w.begin(),w.end())(rng);
        }
        report.selected=choice;report.value=total/report.completed;
        retain(choice);
    }
};
} // namespace azsearch

EXPORT void* tetris_az_session_create() noexcept {try{return new azsearch::Session();}catch(...){return nullptr;}}
EXPORT void tetris_az_session_destroy(void* p) noexcept {delete static_cast<azsearch::Session*>(p);}
EXPORT int tetris_az_search(void* handle,const fullsearch::Config* c,const uint16_t* rows,
    const int32_t* initial,const double* clocks,const int32_t* pending,const double* due,int packets,
    int mask,const int32_t* actions,const uint8_t* paths,const int32_t* offsets,int count,
    uint64_t seed,int depth,int sims,int batch,double cpuct,double k,double alpha,
    double noise,double noise_alpha,double temperature,azsearch::Eval eval,void* user,
    azsearch::Report* report,int32_t* visits,double* priors) noexcept {
    using namespace fullsearch;
    try {
        if(!handle||!c||!rows||!initial||!clocks||!actions||!paths||!offsets||!eval||!report||!visits||!priors||
            count<1||count>20000||packets<0||mask<0||mask>127||depth<1||depth>14||
            sims<1||sims>2048||batch<1||batch>128||c->version!=4||initial[7]||
            !std::isfinite(cpuct)||cpuct<0||!std::isfinite(k)||k<1||!std::isfinite(alpha)||alpha<0||alpha>1||
            !std::isfinite(noise)||noise<0||noise>1||!std::isfinite(noise_alpha)||noise_alpha<=0||
            !std::isfinite(temperature)||temperature<0||clocks[1]<=0)return -1;
        State s;std::copy_n(rows,H,s.rows.begin());
        s.piece=initial[0];s.hold=initial[1];s.x=initial[2];s.y=initial[3];s.r=initial[4];
        s.last=initial[5];s.used=initial[6];s.combo=initial[8];s.b2b=initial[9];
        std::copy_n(initial+10,Q,s.queue.begin());s.lines=initial[15];s.spin=initial[16];s.attack=initial[17];
        s.clock=clocks[0];s.rate=clocks[1];
        if(s.piece<0||s.piece>6||s.hold< -1||s.hold>6||s.r<0||s.r>3)return -1;
        for(int p:s.queue)if(p<0||p>6)return -1;
        for(int i=0;i<packets;++i)s.pending.push_back({pending[i],due[i]});
        std::vector<Action> a;for(int i=0;i<count;++i){
            auto p=actions+5*i;
            if(p[2]<0||p[2]>3||p[3]<0||p[3]>1||p[4]<0||p[4]>2||offsets[i+1]<=offsets[i])return -1;
            a.push_back({p[0],p[1],p[2],p[3],p[4]});
        }
        *report=azsearch::Report{};
        azsearch::Search search(*c,*static_cast<azsearch::Session*>(handle),*report,eval,user,seed,paths,offsets,
                                depth,sims,batch,cpuct,k,alpha);
        search.run(std::move(s),mask,a,noise,noise_alpha,temperature,visits,priors);
        return 0;
    }catch(...){if(handle){static_cast<azsearch::Session*>(handle)->nodes.clear();static_cast<azsearch::Session*>(handle)->roots.clear();}return -2;}
}
