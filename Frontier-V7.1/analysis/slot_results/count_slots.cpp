// Frontier, Qwen2.5-3B. One P -> D transfer, fixed output length, independent replicas.
// CUDA TP2 is the reference. HPP2 uses only the distributed private DM arrays.
// Clock units are ms. A virtual service clock per D replica stops while that
// replica owns a fan-out or unpack barrier. Visibility only gates starts and commits.
// Stage calendars live in
// this clock, not in wall time, so receives also delay in-flight microbatches.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
using namespace std;
constexpr double eps=1e-8;
void ensure(bool ok,const char* why){if(!ok)throw runtime_error(why);}
struct Stage{double base=0,extra=0;};
struct Curve{
 int sram,group,slots,nstage,width; // width = largest batch in this profile
 double send,receive,pack,unpack,read,stop,share;
 vector<vector<Stage>> t;
 void load(istream& in){
  in>>sram>>group>>slots>>nstage>>width>>send>>receive>>pack>>unpack>>read>>stop>>share;
  ensure(group>=2&&slots>0&&nstage>0&&nstage<=40&&width>=1&&width<=128&&
    receive>=send&&send>0&&stop>=0&&stop<receive&&share>=0&&share<1&&
    pack>=0&&read>=0&&unpack>=0,"profile limits");
  t.resize(width+1,vector<Stage>(nstage));
  for(int n=1;n<=width;++n)for(auto& a:t[n]){
   in>>a.base>>a.extra;ensure(a.base>0&&a.extra>=0&&isfinite(a.base+a.extra),"service");
  }
 }
};
struct Env{
 double ingress,tail,close,post; double p[9]{},gap[9]{};
 void load(istream& in){
  in>>ingress>>tail>>close>>post;
  for(int i=1;i<=8;++i){in>>p[i]>>gap[i];ensure(p[i]>0&&gap[i]>=0,"Prefill");}
 }
};
struct Case{
 int id,profile,trace,total,p,replicas,cap,lanes,least;
 double rate,warm,span,guard;
};
struct Job{
 double at=0,ps=0,pf=0,submit=0,ks=0,start=0,first=0;
 int age=0,owner=-1;
};
struct P{deque<int> todo;bool busy=false;int steps=0,held=0;};
struct Lane{vector<int> active;double target=0;bool on=false;};
struct D{
 int count=0,reserved=0;
 deque<int> todo;vector<Lane> lane; vector<double> free;
 double rx=0,begin=0,freeze=0,lost=0;
 // Convert wall-clock to accumulated useful service. No overlapping receive on a replica.
 double tick(double t,double f) const{
  if(t>=rx)return t-lost;
  return rx-lost
         -max(0.,freeze-t)*(1.-f);
 }
 double wall(double target,double f)const{
  double z=target+lost;
  if(z>=rx-eps)return max(z,rx);
  return freeze-(rx-z)/(1.-f);
 }
 void charging(double now,const Curve&c){
  ensure(rx<=now+eps,"double receive");
  begin=now;freeze=now+c.receive-c.stop;rx=now+c.receive+c.unpack;
  lost+=(freeze-begin)*c.share+rx-freeze;
 }
};
enum Kind{ARR,PSTART,PEND,SUBMIT,RELEASE,ADMIT,START,COMMIT};
struct Ev{
 double when;uint64_t order;Kind kind;int a,b;
 bool operator<(const Ev& o)const{return when>o.when||(when==o.when&&order>o.order);}
};
struct Ticket{int job;int64_t order;};
struct Kahan{
 double s=0,c=0;
 void add(double v){auto y=v-c,t=s+y;c=(t-s)-y;s=t;}
};
double percentile(vector<double>&x){
 ensure(!x.empty(),"no measured arrivals");auto n=x.size();double ix=.95*(n-1);size_t j=size_t(ix);
 nth_element(x.begin(),x.begin()+j,x.end());
 if(j+1==n||ix==j)return x[j];
 double y=*min_element(x.begin()+j+1,x.end());return x[j]+(ix-j)*(y-x[j]);
}
struct Sim{
 const Env&e;const Curve&g;const Case c;int np,nd;
 vector<P> p;vector<D>d;vector<Job> jobs;vector<double> src,dst;
 vector<deque<Ticket>> wait;vector<int> nonempty;
 priority_queue<Ev> events;
 double now=0,lo,hi,cut[4]{},pbusy=0,rbusy=0,fbusy=0;
 uint64_t seq=0;int64_t nc=0,served=0,tokens=0,window=0,arr=0,fin=0,wip[4]{},tx=0,steps=0,bat=0,capsteps=0;
 int live_max=0,hold_max=0,waiting=0,maxwait=0;
 double piece[3]{},count[3]{},sums[9]{},good=0;
 double step_base=0,pipe_wait=0;
 vector<double> tt,et,tp;Kahan ttft,tpot,e2e,checksum,heldsum,beforesum,decodesum,fullsum;
 vector<double> marked;
 void track_credit(int k){
  if(d[k].reserved==g.slots) fullsum.add(overlap(marked[k],now));
  marked[k]=now;
 }
 Sim(const Env&env,const Curve&cur,Case task,const vector<double>&u):e(env),g(cur),c(task),np(c.p/2),nd(c.replicas),
  p(np),d(nd),src((np+1)/2),dst(g.sram?nd:(nd+1)/2),wait(np*nd){
  ensure(c.p==np*2&&np>=1&&nd>=1&&c.total==c.p+nd*g.group&&c.cap>=1&&c.cap<=g.width&&
     c.lanes>=1&&c.lanes<=4&&c.rate>0&&c.span>0&&c.warm>=0&&c.guard>=0,"card budget");
  marked.assign(nd,0.0);lo=c.warm*1000;hi=lo+c.span*1000;
  for(int j=0;j<4;++j)cut[j]=lo+(hi-lo)*j/3;
  double end=hi+c.guard*1000;ensure(!u.empty()&&u.back()*1000/c.rate>=end,"short trace");
  size_t n=lower_bound(u.begin(),u.end(),end*c.rate/1000)-u.begin();
  jobs.reserve(n+2);
  for(auto x:u){double at=x*1000/c.rate;if(at>=end)break;
    jobs.emplace_back();jobs.back().at=at;if(lo<=at&&at<hi)++arr;}
  ensure(arr>0,"empty window");
  for(auto&w:d){w.lane.resize(c.lanes);w.free.resize(g.nstage);for(auto&l:w.lane)l.active.reserve(c.cap);}
  tt.reserve(arr);tp.reserve(arr);et.reserve(arr);seq=jobs.size();arrival_event(0);
 }
 double overlap(double a,double b)const{return max(0.,min(hi,b)-max(lo,a));}
 void push(double when,Kind kind,int a=0,int b=0){
  ensure(isfinite(when)&&when>=now-eps,"time reversed");uint64_t order=++seq;
  if(kind==PSTART||kind==START)order|=1ULL<<63;
  events.push({max(when,now),order,kind,a,b});
 }
 void arrival_event(int i){
  if(i<int(jobs.size()))events.push({jobs[i].at+e.ingress,uint64_t(i+1),ARR,i,0});
 }
 void arrival(int i){
  int a=i%np;auto&w=p[a];w.todo.push_back(i);
  if(!w.busy){w.busy=true;push(now,PSTART,a);}
  arrival_event(i+1);
 }
 void pstart(int a){
  auto&w=p[a];if(w.todo.empty()){w.busy=false;return;}
  int n=min<int>(int(w.todo.size()),w.steps++?8:1);
  for(int j=0;j<n;++j)jobs[w.todo[j]].ps=now;
  pbusy+=overlap(now,now+e.p[n]);push(now+e.p[n],PEND,a,n);
 }
 void pend(int a,int n){
  auto&w=p[a];double cost=g.pack+g.read;
  for(int j=1;j<=n;++j){
   int i=w.todo.front();w.todo.pop_front();jobs[i].pf=now;hold_max=max(hold_max,++w.held);
   push(now+e.gap[n]+j*cost,SUBMIT,a,i);
  }
  pbusy+=overlap(now,now+n*cost);push(now+n*cost,PSTART,a);
 }
 int choose(int i){
  int j=i%nd;if(!c.least)return j;
  int best=j;for(int k=1;k<nd;++k){if(++j==nd)j=0;if(d[j].count<d[best].count)best=j;}
  return best;
 }
 int leaf(int j)const{return g.sram?j:j/2;}
 void match(){
  for(;;){
   int loc=-1;int64_t key=numeric_limits<int64_t>::max();
   for(int h=0;h<int(nonempty.size());++h){
    int k=nonempty[h],a=k/nd,j=k%nd;auto& q=wait[k];auto&w=d[j];
    if(q.front().order<key&&w.reserved<g.slots&&w.rx<=now&&src[a/2]<=now&&dst[leaf(j)]<=now){
      loc=h;key=q.front().order;}
   }
   if(loc<0)break;
   int k=nonempty[loc],a=k/nd,j=k%nd;auto&q=wait[k];int i=q.front().job;q.pop_front();--waiting;
   if(q.empty()){nonempty[loc]=nonempty.back();nonempty.pop_back();}
   auto&w=d[j];auto&r=jobs[i];ensure(!r.ks&&r.owner==j&&r.submit<=now,"bad handoff");
   track_credit(j);++tx;r.ks=now;live_max=max(live_max,++w.reserved);
   ensure(w.reserved<=g.slots,"DM overflow");
   src[a/2]=dst[leaf(j)]=now+g.send;
   fbusy+=overlap(now,now+g.send);
   w.charging(now,g);rbusy+=overlap(now,w.rx);
   push(w.rx+e.post,ADMIT,j,i);push(now+g.send,RELEASE,a);
   if(w.rx>now+g.send)push(w.rx,RELEASE,-1);
  }
 }
 void submit(int a,int i){
  auto&r=jobs[i];int j=choose(i);++d[j].count;r.owner=j;
  ensure(i%np==a&&!r.submit,"duplicate submission");r.submit=now;
  int k=a*nd+j;auto&q=wait[k];if(q.empty())nonempty.push_back(k);
  q.push_back({i,++nc});maxwait=max(maxwait,++waiting);match();
 }
 void admit(int j,int i){
  auto&w=d[j];w.todo.push_back(i);
  for(int k=0;k<c.lanes;++k)if(!w.lane[k].on){
    w.lane[k].on=true;push(now,START,j,k);break;}
 }
 void start(int j,int k){
  auto&w=d[j];auto&l=w.lane[k];
  if(l.active.empty()&&w.todo.empty()){l.on=false;return;}
  if(now>=w.freeze-.010&&now<w.rx){push(w.rx,START,j,k);return;}
  while(!w.todo.empty()&&int(l.active.size())<c.cap){
   int i=w.todo.front();w.todo.pop_front();l.active.push_back(i);jobs[i].start=now;
  }
  int n=int(l.active.size()),hist=0;
  for(int i:l.active)hist+=jobs[i].age;
  double at=w.tick(now,g.share),t=at,sum=0;
  const auto&v=g.t[n];
  for(int h=0;h<g.nstage;++h){
   double work=v[h].base+v[h].extra*hist;
   t=max(t,w.free[h])+work;w.free[h]=t;sum+=work;
  }
  l.target=t;
  if(lo<=now&&now<hi){++steps;bat+=n;capsteps+=n==c.cap;
   step_base+=sum;pipe_wait+=t-at-sum;}
  push(max(now,w.wall(t,g.share)),COMMIT,j,k);
 }
 void finish(const Job&r){
  double last=now+e.tail,end=last+e.close,ready=r.ks+g.receive+g.unpack+e.post;
  ensure(r.age==64&&r.at<=r.ps&&r.ps<=r.pf&&r.pf<=r.submit&&r.submit<=r.ks&&
    ready<=r.start+eps&&r.start<=r.first&&r.first<last,"request chronology");
  heldsum.add(overlap(r.ks,now));beforesum.add(overlap(r.ks,r.start));
  decodesum.add(overlap(r.start,now));
  ++served;for(int j=0;j<4;++j)wip[j]+=r.at<cut[j]&&end>=cut[j];
  fin+=lo<=end&&end<hi;
  checksum.add(r.first+last+r.ks+ready);
  if(r.at<lo||r.at>=hi)return;
  double a=r.first-r.at,b=(last-r.first)/63,all=end-r.at;
  ttft.add(a);tpot.add(b);e2e.add(all);tt.push_back(a);tp.push_back(b);et.push_back(all);
  good+=a<=200&&b<=6;int j=(r.at>=cut[1])+(r.at>=cut[2]);piece[j]+=a;++count[j];
  const double m[]={r.at,r.at+e.ingress,r.ps,r.pf,r.submit,r.ks,ready-e.post,ready,r.start,r.first};
  for(int h=0;h<9;++h)sums[h]+=m[h+1]-m[h];
 }
 void commit(int j,int k){
  auto&w=d[j];auto&l=w.lane[k];
  if((now>=w.freeze-.010&&now<w.rx)||w.tick(now,g.share)+eps<l.target){
   push(max(w.rx>now&&now>=w.freeze-.010?w.rx:now,w.wall(l.target,g.share)),COMMIT,j,k);return;
  }
  int n=int(l.active.size());tokens+=n;ensure(n>0,"empty commit");
  if(lo<=now+e.tail&&now+e.tail<hi)window+=n;
  int rem=0;bool freed=false;
  for(int i:l.active){
   auto&r=jobs[i];if(!r.age)r.first=now+e.tail;
   if(++r.age<64)l.active[rem++]=i;
   else{track_credit(j);finish(r);--w.count;--w.reserved;freed=true;ensure(w.reserved>=0&&w.count>=w.reserved,"credit");}
  }
  l.active.resize(rem);if(freed&&waiting)match();
  if(!rem&&w.todo.empty())l.on=false;else push(now,START,j,k);
 }
 string run(){
  while(!events.empty()){
   auto z=events.top();events.pop();now=z.when;
   switch(z.kind){
    case ARR:arrival(z.a);break;case PSTART:pstart(z.a);break;case PEND:pend(z.a,z.b);break;
    case SUBMIT:submit(z.a,z.b);break;
    case RELEASE:if(z.a>=0)ensure(--p[z.a].held>=0,"P buffer");if(waiting)match();break;
    case ADMIT:admit(z.a,z.b);break;case START:start(z.a,z.b);break;case COMMIT:commit(z.a,z.b);break;
   }
  }
  ensure(tx==served&&served==int64_t(jobs.size())&&tokens==64*served&&!waiting,"conservation");
  ensure(arr==int64_t(tt.size())&&arr+wip[0]==fin+wip[3],"window counts");
  for(auto&w:d)ensure(!w.count&&!w.reserved&&w.todo.empty(),"D drained");
  for(auto&w:p)ensure(!w.held&&w.todo.empty(),"P drained");
  for(int j=0;j<3;++j)if(count[j])piece[j]/=count[j];
  bool trend=count[0]&&count[1]&&count[2]&&wip[0]<wip[1]&&wip[1]<wip[2]&&wip[2]<wip[3]&&piece[0]<piece[1]&&piece[1]<piece[2];
  double growth=double(wip[3]-wip[0])/arr,ratio=double(window)/(64*arr);
  double period=hi-lo,t95=percentile(tt),t0=ttft.s/arr,t1=tpot.s/arr,t2=e2e.s/arr;
  bool stable=growth<=.02&&ratio>=.98&&!(trend&&growth>.005);
  // P buffer budget per rank: 80% of 141 GB, model reserve 4 GiB. Up to two 9 MiB copies per pending prompt.
  bool memory=live_max<=g.slots&&double(hold_max)*2*9437184+4294967296.<=141e9*.80;
  ensure(abs(t0+63*t1+e.close-t2)<1e-6&&abs(accumulate(sums,sums+9,0.)/arr-t0)<1.e-5&&t1>0,"latency identities");
  ostringstream o;o<<setprecision(14)<<c.id;
  auto put=[&](auto x){o<<','<<x;};
  put(served);put(arr);put(fin);put(window);put(window/c.span);put(1000/t1);put(t1);put(t0);put(t2);
  put(t95);put(percentile(tp));put(percentile(et));put(growth);put(ratio);put(stable);put(memory);
  put(stable&&memory&&t95<=200);put(good/arr);
  for(auto z:wip)put(z);
  for(auto z:sums)put(z/arr);
  put(pbusy/period/np);put(rbusy/period/nd);put(fbusy/period/min(src.size(),dst.size()));
  put(live_max);put(hold_max);put(maxwait);put(steps);
  put(double(bat)/max<int64_t>(1,steps));put(double(capsteps)/max<int64_t>(1,steps));
  put(step_base/max<int64_t>(1,steps));put(pipe_wait/max<int64_t>(1,steps));put(tx);put(tokens);put(checksum.s);put(heldsum.s/period);put(beforesum.s/period);put(decodesum.s/period);put(fullsum.s/period/nd);
  return o.str();
 }
};
int main(int argc,char**argv){
 try{
  ensure(argc==4,"<plan> <metrics> <threads>");
  ifstream in(argv[1]);int nt,nc,n;in>>nt>>nc>>n;
  ensure(in&&nt>0&&nc>0&&n>0,"plan");Env env;env.load(in);
  vector<vector<double>> traces(nt);
  for(auto&v:traces){string file;size_t size=0;in>>size>>file;ensure(size&&in,"trace size");
   v.resize(size);ifstream f(file,ios::binary);f.read(reinterpret_cast<char*>(v.data()),8*size);
   ensure(f&&f.peek()==EOF&&v[0]>0&&is_sorted(v.begin(),v.end()),"arrival data");}
  vector<Curve> curves(nc);for(auto&g:curves)g.load(in);
  vector<Case> cases(n);
  for(auto&c:cases){
   in>>c.id>>c.profile>>c.trace>>c.total>>c.p>>c.replicas>>c.cap>>c.lanes>>c.least>>c.rate>>c.warm>>c.span>>c.guard;
   ensure(in&&c.id==int(&c-cases.data())&&c.profile>=0&&c.profile<nc&&c.trace>=0&&c.trace<nt,"case");
  }
  string rest;ensure(!(in>>rest),"extra input");
  ofstream out(argv[2]);
  out<<"id,trace_n,arrivals,completions,tokens,tps,user,tpot,ttft,e2e,ttft95,tpot95,e2e95,growth,ratio,stable,memory_ok,ok,slo_rate,w0,w1,w2,w3,entry,pqueue,pwork,handoff,kvqueue,service,post,admit,firststep,p_busy,rx_busy,fabric_busy,max_live,max_p_held,max_pending,steps,avg_batch,cap_rate,base_step,pipe_wait,transfers,all_tokens,digest,mean_slots,mean_before,mean_decode,full_fraction\n";
  vector<string> rows(n);atomic<int> index{0},done{0};string err;mutex mx;
  auto worker=[&](){
   while(true){int j=index++;if(j>=n)break;const auto&c=cases[j];
    try{
     rows[j]=Sim(env,curves[c.profile],c,traces[c.trace]).run();
     int k=++done;
     if(n>=100&&k%(n/10)==0){lock_guard<mutex>l(mx);cerr<<k<<"/"<<n<<' '<<flush;}
    }catch(exception&e){lock_guard<mutex>l(mx);err=to_string(j)+": "+e.what();index=n;break;}
   }
  };
  vector<thread> pool;
  for(int j=0;j<max(1,min(n,stoi(argv[3])));++j)pool.emplace_back(worker);
  for(auto&t:pool)t.join();
  if(!err.empty())throw runtime_error(err);
  for(auto&s:rows)out<<s<<'\n';
  ensure(out&&done==n,"output");
  if(n>=100)cerr<<"\n";
  return 0;
 }catch(exception&e){cerr<<e.what()<<"\n";return 1;}
}
