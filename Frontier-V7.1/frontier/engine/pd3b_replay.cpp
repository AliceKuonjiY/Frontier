// Frontier Qwen2.5-3B pure PD. All times in ms. No TP traffic crosses P/D.
 // A receive owns one queue per replica; a four-card leaf shares one pair of NIC rails.
 // Explicit memory demand competes with scheduled Decode work even for asynchronous receives.
// ms time base throughout. Each input request is bound once to one P and one D.
// No per-layer P-D exchanges. Inference continues until every output token is accounted for.
#include <algorithm>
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
#include <thread>
#include <vector>
#include <array>
#include <mutex>
using namespace std;
void test(bool good,const char* msg){if(!good)throw runtime_error(msg);}
struct Profile{
    int np,nd,cap,group,balanced;
    double ingress,close,tail,receive,send,gate,post,pack,unpack,read_cost,fraction,control;
    array<double,129> extra{};
    array<double,9> p{},handoff{};array<double,129> d{};
    void load(istream& s){
        s>>np>>nd>>cap>>group>>balanced>>ingress>>close>>tail>>receive>>send>>gate>>post
         >>pack>>unpack>>read_cost>>fraction>>control;
        for(int j=1;j<=8;j++)s>>p[j]>>handoff[j];
        for(int j=1;j<=128;j++)s>>d[j]>>extra[j];
        test(bool(s)&&np>0&&nd>0&&np<=128&&nd<=256&&cap>0&&cap<=128&&post>=0&&gate>=0&&gate<=1&&
             send>0&&send<=receive&&pack>=0&&unpack>=0&&read_cost>=0&&fraction>=0&&fraction<1&&
             control>=0&&control<=receive&&(group==1||group==2||group==4||group==8),"profile bounds");
        for(int j=1;j<=128;j++)test(isfinite(d[j])&&d[j]>0&&extra[j]>=0,"bad Decode curve");
        for(int j=1;j<=8;j++)test(p[j]>0&&isfinite(p[j])&&handoff[j]>=0,"bad Prefill curve");
    }
};
struct Case{int id,prof,tr;double rate,warm,span,guard;};
struct Job{
    double arrival=0,ps=0,pfinish=0,submitted=0,ks=0,ke=0,ready=0,dstart=0,first=0,last=0;
    int emitted=0;
};
struct PWorker{deque<int> todo;bool on=false;double tx=0;int steps=0;};
struct DWorker{
    deque<int> todo;vector<int> active;
    double rx=0,body=0,fence=0,prev=0,start=0,compute=0,done=0;
    int count=0;bool on=false,running=false;};
enum Kind{ARRIVAL,PSTART,PEND,SUBMIT,RELEASE,ADMIT,DSTART,COMMIT};
struct Ev{
    double t;uint64_t seq;Kind type;int i,j,n;
    bool operator<(const Ev&o)const{return t>o.t||(t==o.t&&seq>o.seq);}
};
struct Ticket{uint64_t seq;int id;};
using PairQ=deque<Ticket>;
struct Replay{
    const Profile& g;const Case c;vector<Job> jobs;vector<PWorker> p;vector<DWorker>d;
    vector<PairQ> pending;vector<double> src_leaf,dst_leaf;
    double source_busy=0,stall=0,packed=0,unpacked=0,txsum=0;int peak_live=0;priority_queue<Ev> events;double now=0,lo,hi;
    uint64_t counter=0,seq=0;int waiting=0,maxpending=0;
    int64_t sent=0,received=0,output=0,alltokens=0,arr=0,nsteps=0,step_tokens=0,steps_cap=0;
    double pb=0,kb=0,db=0,before=0,after=0,compute=0;
    int64_t intervals=0;
    Replay(const Profile& cfg,const Case& c0,const vector<double>& units):g(cfg),c(c0),
        p(g.np),d(g.nd),pending(g.np*g.nd),src_leaf((g.np+1)/2),dst_leaf((g.nd*g.group+3)/4){
        lo=c.warm*1000;hi=lo+c.span*1000;double horizon=hi+c.guard*1000;
        test(c.rate>0&&c.span>0&&lo>=0&&c.guard>=0&&units.back()*1000/c.rate>=horizon,"trace short");
        for(double u:units){
            double at=u*1000/c.rate;if(at>=horizon)break;
            test(at>0&&(jobs.empty()||at>=jobs.back().arrival),"trace order");
            Job r;r.arrival=at;jobs.push_back(r);if(at>=lo&&at<hi)arr++;
        }
        test(arr>0,"empty cohort");counter=jobs.size();nextArrival(0);
    }
    double overlap(double a,double b)const{return max(0.,min(b,hi)-max(a,lo));}
    void post(double at,Kind k,int i=0,int j=0,int n=1){
        test(isfinite(at)&&at>=now,"noncausal event");
        uint64_t order=++counter;
        if(k==PSTART||k==DSTART)order|=1ULL<<63;
        events.push({at,order,k,i,j,n});
    }
    void nextArrival(int id){
        if(id<int(jobs.size()))events.push({jobs[id].arrival+g.ingress,uint64_t(id+1),ARRIVAL,id,0,0});
    }
    void arrival(int id){
        int pi=id%g.np;auto&w=p[pi];w.todo.push_back(id);
        if(!w.on){w.on=true;post(now,PSTART,pi);}
        nextArrival(id+1);
    }
    void pstart(int pi){
        auto&w=p[pi];if(w.todo.empty()){w.on=false;return;}
        int n=min<int>(w.todo.size(),w.steps++==0?1:8);
        for(int j=0;j<n;j++)jobs[w.todo[j]].ps=now;
        pb+=overlap(now,now+g.p[n]);post(now+g.p[n],PEND,pi,0,n);
    }
    // A pack is a real, serialised producer cost. A send also pays one source
    // memory read. Both reserve P capacity without charging the same wire twice.
    void pend(int pi,int n){
        auto&w=p[pi];
        const double cost=g.pack+g.read_cost;
        for(int t=0;t<n;t++){
            int id=w.todo.front();w.todo.pop_front();jobs[id].pfinish=now;
            post(now+g.handoff[n]+(t+1)*cost,SUBMIT,pi,id);
            packed+=g.pack;
        }
        pb+=overlap(now,now+n*cost);post(now+n*cost,PSTART,pi);
    }
    int leaf(int j)const{return j*g.group/4;}
    // Minimum current occupancy across D replicas, with round-robin ties.
    // The score is based on submitted work only and cannot see later arrivals.
    int choose(int id){
        int first=id%g.nd;if(!g.balanced)return first;
        int best=first;
        for(int off=1;off<g.nd;off++){
            int j=(first+off)%g.nd;
            if(d[j].count<d[best].count)best=j;
        }
        return best;
    }
    void match(){
        while(waiting){
            int pick=-1;uint64_t score=~uint64_t(0);
            for(int i=0;i<g.np;++i)if(p[i].tx<=now&&src_leaf[i/2]<=now){
                for(int j=0;j<g.nd;++j){
                    auto&v=pending[i*g.nd+j];
                    if(!v.empty()&&v.front().seq<score&&d[j].rx<=now&&dst_leaf[leaf(j)]<=now){
                        pick=i*g.nd+j;score=v.front().seq;
                    }
                }
            }
            if(pick<0)break;
            int pi=pick/g.nd,di=pick%g.nd;auto&v=pending[pick];int id=v.front().id;v.pop_front();--waiting;
            test(p[pi].tx<=now&&d[di].rx<=now&&jobs[id].submitted<=now&&src_leaf[pi/2]<=now&&
                 dst_leaf[leaf(di)]<=now,"unavailable endpoints");
            p[pi].tx=src_leaf[pi/2]=dst_leaf[leaf(di)]=now+g.send;
            double used=overlap(now,p[pi].tx);source_busy+=used;txsum+=g.send;
            auto&w=d[di];w.body=now+g.receive;w.rx=w.body+g.unpack;
            // Gate the final visibility section only. The legacy control gates
            // the entire interval. The DMA and explicit unpack always cost bytes.
            w.fence=max(now,w.body-max(g.control,g.gate*g.receive));
            if(w.running)retime(w);
            kb+=overlap(now,w.rx);++sent;unpacked+=g.unpack;
            auto&r=jobs[id];test(!r.ks,"duplicate hand-off");
            r.ks=now;r.ke=w.rx;
            post(w.rx+g.post,ADMIT,di,id);
            post(p[pi].tx,RELEASE);
            if(p[pi].tx<w.rx)post(w.rx,RELEASE);
        }
    }
    void submit(int pi,int id){
        auto&r=jobs[id];int di=choose(id);
        test(id%g.np==pi&&r.submitted==0&&now>=r.pfinish,"KV assignment");r.submitted=now;
        ++d[di].count;
        pending[pi*g.nd+di].push_back({++seq,id});++waiting;
        maxpending=max(maxpending,waiting);match();
    }
    void admit(int di,int id){
        auto&w=d[di];++received;jobs[id].ready=now;w.todo.push_back(id);
        peak_live=max(peak_live,int(w.todo.size()+w.active.size()));
        if(!w.on){w.on=true;post(now,DSTART,di);}
    }
    bool gated(const DWorker&w)const{return now>=w.fence&&now<w.rx;}
    // Within a receive, DMA consumes fraction f of the memory bandwidth.
    // Remaining decode work W needs W/(1-f) when it fits. Across the boundary,
    // add the precise lost work f*exposure and the exclusive unpack time.
    // Receive windows of a replica never overlap. Retiming is incremental.
    void retime(DWorker&w){
        if(now>=w.body||now>=w.done)return;
        double left=w.done-now,span=w.body-now;
        double end=left<=span*(1-g.fraction)?now+left/(1-g.fraction):w.rx+(left-span*(1-g.fraction));
        w.done=max(w.done,end);
    }
    void start(int di){
        auto&w=d[di];if(w.active.empty()&&w.todo.empty()){w.on=false;return;}
        if(gated(w)){post(w.rx,DSTART,di);return;}
        test(!w.running,"double Decode start");
        while(!w.todo.empty()&&int(w.active.size())<g.cap){
            int id=w.todo.front();w.todo.pop_front();w.active.push_back(id);jobs[id].dstart=now;
        }
        int n=int(w.active.size());int histories=0;
        for(int id:w.active)histories+=jobs[id].emitted;
        w.start=now;w.compute=g.d[n]+g.extra[n]*histories;
        w.done=now+w.compute;w.running=true;retime(w);
        if(lo<=now&&now<hi){nsteps++;step_tokens+=n;steps_cap+=n==g.cap;}
        db+=overlap(now,now+w.compute);post(w.done,COMMIT,di);
    }
    void commit(int di){
        auto&w=d[di];test(w.running,"unscheduled Decode commit");
        if(now<w.done){post(w.done,COMMIT,di);return;}
        if(gated(w)){post(w.rx,COMMIT,di);return;}
        w.running=false;
        int rem=0;double token=now+g.tail;
        if(lo<=token&&token<hi)output+=w.active.size();
        alltokens+=w.active.size();
        for(int id:w.active){
            auto&r=jobs[id];
            if(!r.emitted)r.first=token;
            else if(lo<=r.arrival&&r.arrival<hi){
                before+=w.start-w.prev;compute+=w.compute;
                stall+=w.done-w.start-w.compute;after+=now-w.done;intervals++;
            }
            r.last=token;
            if(++r.emitted<64)w.active[rem++]=id;
            else test(--w.count>=0,"negative live count");
        }
        w.active.resize(rem);w.prev=now;post(now,DSTART,di);
    }
    static double q95(vector<double>&v){
        sort(v.begin(),v.end());double i=(v.size()-1)*.95;size_t j=size_t(i);return v[j]+(v[size_t(ceil(i))]-v[j])*(i-j);
    }
    string stats(){
        vector<double> tf,tp,et,pk,kw;double wip[4]{},sum[3]{},count[3]{},sums[9]{},finish=0,first=0,tt=0,full=0,good=0;
        double splits[4]={lo,lo+(hi-lo)/3,hi-(hi-lo)/3,hi};
        double digest=0;
        for(auto&r:jobs){
            double end=r.last+g.close;
            test(r.emitted==64&&r.arrival<=r.ps&&r.ps<=r.pfinish&&r.pfinish<=r.submitted&&r.submitted<=r.ks&&r.ks<r.ke&&r.ke<=r.ready&&r.ready<=r.dstart&&r.dstart<=r.first&&r.first<r.last,"request chronology");
            for(int i=0;i<4;++i)wip[i]+=r.arrival<splits[i]&&end>=splits[i];
            finish+=end>=lo&&end<hi;
            digest+=r.first+r.last+r.ks+r.ke;
            if(r.arrival<lo||r.arrival>=hi)continue;
            double a=r.first-r.arrival,b=(r.last-r.first)/63,e=end-r.arrival;
            first+=a;tt+=b;full+=e;tf.push_back(a);tp.push_back(b);et.push_back(e);
            pk.push_back(r.ready-r.arrival);kw.push_back(r.ks-r.submitted);good+=a<=200&&b<=6;
            int k=(r.arrival>=splits[1])+(r.arrival>=splits[2]);sum[k]+=a;count[k]++;
            const double t[]={r.arrival,r.arrival+g.ingress,r.ps,r.pfinish,r.submitted,r.ks,r.ke,r.ready,r.dstart,r.first};
            for(int i=0;i<9;i++)sums[i]+=t[i+1]-t[i];
        }
        test(intervals==63*arr&&arr==int64_t(tf.size())&&arr==finish+wip[3]-wip[0],"window counts");
        double growth=(wip[3]-wip[0])/arr,ratio=output/(64.*arr);
        for(int i=0;i<3;i++)if(count[i])sum[i]/=count[i];
        bool trend=count[0]&&count[1]&&count[2]&&wip[0]<wip[1]&&wip[1]<wip[2]&&wip[2]<wip[3]&&sum[0]<sum[1]&&sum[1]<sum[2];
        bool stable=growth<=.02&&ratio>=.98&&!(trend&&growth>.005);
        double total=q95(tf),tps=output/c.span;
        first/=arr;tt/=arr;full/=arr;
        test(abs((before+compute+after+stall)/intervals-tt)<1.e-6&&abs(accumulate(sums,sums+9,0.)/arr-first)<1.e-5,"decomposition");
        test(abs(first+tt*63+g.close-full)<1e-5&&compute>0,"end-to-end closure");
        ostringstream o;o<<setprecision(15)<<c.id;
        auto put=[&](auto q){o<<','<<q;};
        put(jobs.size());put(arr);put(finish);put(output);put(tps);put(1000/tt);put(tt);put(first);put(full);
        put(total);put(q95(tp));put(q95(et));put(q95(pk));put(q95(kw));put(ratio);put(growth);put(stable);put(total<=200);put(good/arr);
        for(auto k:wip)put(k);
        for(auto k:sums)put(k/arr);
        put(compute/intervals);put(before/intervals);put(after/intervals);put(pb/(hi-lo)/g.np);put(kb/(hi-lo)/g.nd);put(db/(hi-lo)/g.nd);
        put(nsteps);put(step_tokens/double(max<int64_t>(1,nsteps)));put(steps_cap/double(max<int64_t>(1,nsteps)));
        put(stall/intervals);put(peak_live);put(packed/sent);put(unpacked/sent);put(txsum/sent);
        put(source_busy/(hi-lo)/min(src_leaf.size(),dst_leaf.size()));
        put(maxpending);put(sent);put(alltokens);put(digest);
        return o.str();
    }
    string run(){
        while(!events.empty()){
            Ev e=events.top();events.pop();now=e.t;
            switch(e.type){
                case ARRIVAL:arrival(e.i);break;case PSTART:pstart(e.i);break;case PEND:pend(e.i,e.n);break;
                case SUBMIT:submit(e.i,e.j);break;case RELEASE:match();break;
                case ADMIT:admit(e.i,e.j);break;
                case DSTART:start(e.i);break;case COMMIT:commit(e.i);break;
            }
        }
        test(!waiting&&sent==int64_t(jobs.size())&&received==sent&&alltokens==64*sent,"not one handoff/64 tokens per request");
        for(auto&w:d)test(w.count==0&&!w.on&&!w.running,"unfinished requests");
        return stats();
    }
};
int main(int argc,char**argv){
try{
    test(argc==4,"Usage: pd3b_replay plan.txt replay.csv threads");ifstream in(argv[1]);
    int ntr=0,npro=0,ncase=0;in>>ntr>>npro>>ncase;
    test(ntr>0&&npro>0&&ncase>0,"empty plan");vector<vector<double>> traces(ntr);
    for(auto&tr:traces){
        int size;string path;in>>size>>path;test(bool(in)&&size>0,"trace header");tr.resize(size);ifstream f(path,ios::binary);
        f.read(reinterpret_cast<char*>(tr.data()),8*size);test(f.gcount()==8*size&&f.peek()==EOF,"trace bytes");
    }
    vector<Profile> profiles(npro);for(auto&v:profiles)v.load(in);
    vector<Case> cases(ncase);
    for(auto&v:cases){in>>v.id>>v.prof>>v.tr>>v.rate>>v.warm>>v.span>>v.guard;
        test(bool(in)&&v.prof>=0&&v.prof<npro&&v.tr>=0&&v.tr<ntr,"invalid batch");}
    string extra;test(!(in>>extra),"extra data");
    vector<string> result(ncase);atomic<int> next{0};mutex mu;string err;
    auto worker=[&](){for(;;){
        int j=next++;if(j>=ncase)break;
        try{auto&c=cases[j];result[j]=Replay(profiles[c.prof],c,traces[c.tr]).run();}
        catch(exception&e){lock_guard<mutex>lock(mu);err=to_string(j)+": "+e.what();next=ncase;break;}
    }};
    vector<thread> threads;for(int i=0;i<max(1,min(ncase,stoi(argv[3])));i++)threads.emplace_back(worker);
    for(auto&t:threads)t.join();
    if(!err.empty())throw runtime_error(err);
    ofstream out(argv[2]);
    out<<"id,trace_n,arrivals,completions,tokens,tps,user,tpot,ttft,e2e,ttft95,tpot95,e2e95,ready95,kvq95,ratio,growth,stable,ttft_ok,slo_rate,w0,w1,w2,w3,entry,pqueue,pwork,handoff,kvqueue,service,post,admit,firststep,decode,preblock,postblock,p_busy,kv_busy,d_busy,steps,avg_batch,cap_rate,mem_stall,max_live,pack,unpack,tx_time,fabric_busy,max_pending,kv_count,all_tokens,digest\n";
    for(auto&s:result)out<<s<<'\n';
    test(bool(out),"result write failed");
    return 0;
}catch(exception&e){cerr<<e.what()<<endl;return 1;}
}

