/* AF16-only V7.1 event replay for the supplemental sweeps.
   No wall-clock pacing, packet model, topology changes or baseline-specific shortcuts.
   Times, including the Poisson inputs supplied by Python, are in ms. */
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
using namespace std;
static void check(bool v,const char *s) {if(!v) throw runtime_error(s);}
constexpr int LIMIT=32, L=36, OUT=64;
struct Price {double a,wire,gpu,hpp,host;};
struct Profile {
    double ingress,tail,close,gap,ready,kv;
    double pre[9],handoff[9];
    Price d[33];
    void load(istream& in) {
        in>>ingress>>tail>>close>>gap>>ready>>kv;
        for(int i=1;i<=8;i++) in>>pre[i]>>handoff[i];
        for(int i=1;i<=32;i++) {
            auto& t=d[i]; in>>t.a>>t.wire>>t.gpu>>t.hpp>>t.host;
        }
        check(bool(in)&&kv>0&&d[32].a>0&&pre[8]>0,"timing table");
    }
};
struct Trace {double lo,hi; vector<double> a;};
struct Task {int id,profile,tr,p,a,f,hpp;};
struct Job {
    int left=OUT, next=-1;
    double first=0,last=0, pre=0, kv=0, admit=0;
};
struct Prefill {deque<int> wait; bool busy=false; int step=0; double send=0;};
struct Attention {
    deque<int> wait; int ids[LIMIT], n=0;
    bool busy=false; double start=0, blocked=0, recv=0;
};
enum Kind {ARRIVAL,START_P,END_P,RESERVE,PULL,READY,START_A,FFN,COMMIT};
struct Event {
    double t; uint64_t order; Kind kind; int x,y,n;
    bool operator<(const Event& z)const{
        if(t!=z.t)return t>z.t;
        bool s=kind==START_P||kind==START_A;
        bool u=z.kind==START_P||z.kind==START_A;
        return (s!=u)?s>u:order>z.order;
    }
};
static const string header =
    "id,arrivals,completions,actual_qps,tokens,tps,output_ratio,wip_start,wip_1,wip_2,wip_end,"
    "growth,growth_ratio,ttft_ms,ttft_p95_ms,ttft_p99_ms,tpot_ms,tpot_p95_ms,tpot_p99_ms,"
    "e2e_ms,e2e_p95_ms,e2e_p99_ms,ttft_part1_ms,ttft_part2_ms,ttft_part3_ms,tps_user,c_mean,"
    "p_busy_fraction,a_busy_fraction,f_busy_fraction,kv_busy_fraction,avg_width,pre_to_finish_ms,"
    "pre_to_kvready_ms,ready_to_admit_ms,admit_to_first_ms,steps,ffn_layers,decode_tokens";
static double quant(const vector<double>& x,double p) {
    double k=(x.size()-1)*p;size_t i=size_t(k);
    return x[i]+(k-i)*(x[size_t(ceil(k))]-x[i]);
}
struct Replay {
    const Profile &v; const Trace &tr; const Task &task;
    int np,na,nf,count;
    const double lo,hi;
    vector<Job> jobs;
    Prefill p[6]; Attention a[6]; double ff[6]={};
    priority_queue<Event> queue;
    uint64_t ticket;
    int64_t emitted=0,tokens=0,steps=0,layers=0;
    double now=0,pbusy=0,abusy=0,fbusy=0,kvbusy=0;
    Replay(const Profile& prices,const Trace& trace,const Task& w):
        v(prices),tr(trace),task(w),np(w.p/2),na(w.a/2),nf(w.hpp?1:w.f/2),
        count(int(trace.a.size())),lo(tr.lo),hi(tr.hi),jobs(count),ticket(count) {
        check(w.p+w.a+w.f==16&&w.p%2==0&&w.a%2==0&&w.f%2==0&&np>=1&&na>=1&&nf>=1&&(!w.hpp||w.f==8),"layout");
    }
    double clip(double begin,double end)const {
        return max(0.,min(hi,end)-max(lo,begin));
    }
    void push(double t,Kind k,int x,int y=0,int n=0){
        check(t>=now,"event clock went backward");
        queue.push({t,++ticket,k,x,y,n});
    }
    void input(int i){
        if(i<count)queue.push({tr.a[i]+v.ingress,uint64_t(i+1),ARRIVAL,i,0,0});
    }
    void arrival(int i){
        input(i+1);
        auto& z=p[i%np]; z.wait.push_back(i);
        if(!z.busy){z.busy=true;push(now,START_P,i%np);}
    }
    void startp(int idx){
        auto& z=p[idx];
        if(z.wait.empty()){z.busy=false;return;}
        int b=min<int>(z.step++?8:1,z.wait.size());
        pbusy+=clip(now,now+v.pre[b]);push(now+v.pre[b],END_P,idx,0,b);
    }
    void endp(int idx,int n){
        auto& z=p[idx];
        int head[8],tail[8],cnt[8]={},groups=0;
        for(int i=0;i<n;i++){
            int id=z.wait.front(); z.wait.pop_front();jobs[id].pre=now;
            int h=0;
            while(h<groups && head[h]%na!=id%na)++h;
            if(h==groups)head[groups++]=id;
            else jobs[tail[h]].next=id;
            tail[h]=id;cnt[h]++;
        }
        for(int h=0;h<groups;h++)push(now+v.handoff[n],RESERVE,idx,head[h],cnt[h]);
        push(now,START_P,idx);
    }
    void reserve(int idx,int id,int n){
        auto& w=a[id%na];
        double t=max(now,max(p[idx].send,w.recv));
        p[idx].send=w.recv=t+v.kv*n;
        push(t,PULL,id%na,id,n);
    }
    void pull(int idx,int id,int n){
        double end=now+v.kv*n;
        a[idx].blocked=end;
        kvbusy+=clip(now,end);
        push(end+v.ready,READY,idx,id);
    }
    void ready(int idx,int id){
        auto& w=a[idx];
        for(;id>=0;id=jobs[id].next){ jobs[id].kv=now; w.wait.push_back(id); }
        if(!w.busy){w.busy=true;push(now,START_A,idx);}
    }
    void starta(int idx){
        auto& w=a[idx];
        if(!w.n && w.wait.empty()){w.busy=false;return;}
        if(now<w.blocked){push(w.blocked,START_A,idx);return;}
        while(w.n<LIMIT && !w.wait.empty()){
            int id=w.wait.front(); w.wait.pop_front();
            w.ids[w.n++]=id; jobs[id].admit=now;
        }
        w.start=now;++steps;
        auto& c=v.d[w.n];
        push(now+c.a+c.wire,FFN,idx,0,L);
    }
    void ffn(int idx,int left){
        auto& w=a[idx];const auto& c=v.d[w.n];
        while(true){
            int best=0;
            for(int i=1;i<nf;i++)if(ff[i]<ff[best])best=i;
            double begin=max(now,ff[best]);
            double finish=ff[best]=begin+(task.hpp?c.hpp:c.gpu);
            fbusy+=clip(begin,finish);
            ++layers;
            if(left==1){
                double end=w.start+max(finish+c.wire-w.start+v.gap,c.host);
                push(end,COMMIT,idx);return;
            }
            --left; double next=finish+2*c.wire+c.a;
            if(!queue.empty()&&queue.top().t<=next){push(next,FFN,idx,0,left);return;}
            ++ticket; now=next;
        }
    }
    void commit(int idx){
        auto& w=a[idx];
        if(now<w.blocked){push(w.blocked,COMMIT,idx);return;}
        abusy+=clip(w.start,now);
        double ts=now+v.tail;
        if(ts>=lo&&ts<hi)emitted+=w.n;
        tokens+=w.n;
        int remain=0;
        for(int k=0;k<w.n;k++){
            int id=w.ids[k];auto& j=jobs[id];
            if(j.left==OUT)j.first=ts;
            j.last=ts;
            if(--j.left)w.ids[remain++]=id;
        }
        w.n=remain;
        push(now,START_A,idx);
    }
    string metrics() {
        double b[]={lo,lo+(hi-lo)/3,hi-(hi-lo)/3,hi};
        long double live=0,ss[3]={},x[4]={};
        int wip[4]={},done=0,num[3]={};
        vector<double> tt,tp,e2;
        for(int i=0;i<count;i++){
            const auto& j=jobs[i];
            double at=tr.a[i],end=j.last+v.close;
            check(!j.left&&j.first>=j.admit&&j.admit>=j.kv&&j.kv>=j.pre&&j.pre>=at,"request timeline");
            for(int u=0;u<4;u++)wip[u]+=(at<b[u]&&b[u]<=end);
            done+=(lo<=end&&end<hi);
            live+=clip(at,end);
            if(at<lo||at>=hi)continue;
            tt.push_back(j.first-at);tp.push_back((j.last-j.first)/(OUT-1));e2.push_back(end-at);
            int k=(at>=b[1])+(at>=b[2]);
            ss[k]+=tt.back();num[k]++;
            x[0]+=j.pre-at;x[1]+=j.kv-j.pre;x[2]+=j.admit-j.kv;x[3]+=j.first-j.admit;
        }
        double seconds=(hi-lo)*.001, size=double(tt.size());
        int growth=wip[3]-wip[0];
        check(size>0&&done+growth==size&&tokens==int64_t(count)*OUT&&layers==L*steps,"replay accounting");
        ostringstream out;out<<setprecision(17)<<task.id;
        auto add=[&](auto n){out<<','<<n;};
        add(tt.size());add(done);add(size/seconds);add(emitted);add(emitted/seconds);add(emitted/(size*OUT));
        for(int h:wip)add(h);
        add(growth);add(growth/size);
        double mean=0;
        for(auto arr:{&tt,&tp,&e2}){
            double m=double(accumulate(arr->begin(),arr->end(),0.L))/size;
            if(arr==&tp)mean=m;
            sort(arr->begin(),arr->end());add(m);add(quant(*arr,.95));add(quant(*arr,.99));
        }
        for(int i=0;i<3;i++){
            if(num[i])add(double(ss[i])/num[i]);else add("");
        }
        add(1000/mean);add(double(live)/(hi-lo));
        add(pbusy/(np*(hi-lo)));add(abusy/(na*(hi-lo)));add(fbusy/(nf*(hi-lo)));add(kvbusy/(na*(hi-lo)));
        add(double(tokens)/steps);
        for(auto t:x)add(double(t)/size);
        add(steps);add(layers);add(tokens);
        return out.str();
    }
    string run(){
        input(0);
        while(!queue.empty()){
            auto s=queue.top();queue.pop();now=s.t;
            switch(s.kind){
                case ARRIVAL:arrival(s.x);break;
                case START_P:startp(s.x);break;
                case END_P:endp(s.x,s.n);break;
                case RESERVE:reserve(s.x,s.y,s.n);break;
                case PULL:pull(s.x,s.y,s.n);break;
                case READY:ready(s.x,s.y);break;
                case START_A:starta(s.x);break;
                case FFN:ffn(s.x,s.n);break;
                case COMMIT:commit(s.x);break;
            }
        }
        return metrics();
    }
};
int main(int argc,char**argv){
    try{
        if(argc!=4)throw invalid_argument("fast_replay inputs.txt runs.csv workers");
        ifstream in(argv[1]);
        int n=0;in>>n;check(in&&n>=1,"profiles");
        vector<Profile> profiles(n);for(auto& v:profiles)v.load(in);
        in>>n;check(in&&n>=1,"traces");
        vector<Trace> clocks(n);
        for(auto& s:clocks){
            string file;int len;in>>s.lo>>s.hi>>len>>file;
            check(in&&s.hi>s.lo&&len>0,"trace header");
            s.a.resize(len);
            ifstream f(file,ios::binary);
            f.read(reinterpret_cast<char*>(s.a.data()),len*8);
            check(bool(f)&&is_sorted(s.a.begin(),s.a.end()),"binary trace");
        }
        in>>n;check(in&&n>=1,"jobs");
        vector<Task> jobs(n);
        for(int i=0;i<n;i++){
            Task& t=jobs[i];in>>t.id>>t.profile>>t.tr>>t.p>>t.a>>t.f>>t.hpp;
            check(in&&t.id==i&&t.tr>=0&&t.tr<int(clocks.size())&&t.profile>=0&&t.profile<int(profiles.size()),"task");
        }
        vector<string> rows(n);atomic<int> seq{0};
        int workers=max(1,min(stoi(argv[3]),n));
        vector<thread> pool;vector<string> errors(workers);
        for(int w=0;w<workers;w++)pool.emplace_back([&,w](){
            try{
                while(true){
                    int k=seq.fetch_add(1);
                    if(k>=n)break;
                    const auto& j=jobs[k];
                    rows[k]=Replay(profiles[j.profile],clocks[j.tr],j).run();
                }
            }catch(const exception& e){errors[w]=e.what();seq=n;}
        });
        for(auto& w:pool)w.join();
        for(const auto& error:errors)check(error.empty(),error.c_str());
        ofstream out(argv[2]);out<<header<<'\n';for(const auto& r:rows)out<<r<<'\n';
        check(bool(out),"output write");
        return 0;
    }catch(const exception& e){cerr<<e.what()<<'\n';return 2;}
}
