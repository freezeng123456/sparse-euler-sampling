// Exact Euler law in R^3 via conditional Gaussian contrasts.
// Adapted from outputs/HolderDrift/sparse.cpp. See PROOF.md for sparse dates.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
#include <stdexcept>
using namespace std;

struct V {
    double x,y,z;
    V operator+(V a) const {return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a) const {return {x-a.x,y-a.y,z-a.z};}
    V operator*(double k) const {return {x*k,y*k,z*k};}
    double dot(V a) const {return x*a.x+y*a.y+z*a.z;}
    double sq() const {return dot(*this);}
};
using Field=int (*)(double,double,double,double*);
struct Node {double q,rootq,a,v,A,B,sd,empty_sd;};
struct Knot {int64_t i; V val;};
struct Point {V val; bool known;};
struct Engine{
    int64_t n,blocks,span; int D;
    double L,H,alpha,dt;
    Field field;
    mt19937_64 rng;
    normal_distribution<double> norm;
    vector<Node> layer;
    vector<Knot> knots;
    vector<Point> grid;
    static constexpr int TICKS=2048;
    int64_t stride;
    bool save;
    // See tree.py for count names. Normals and uniforms count variates,
    // not the underlying number of random words.
    long long *count;
    V anchor;

    double uniform(){count[3]++;return generate_canonical<double,53>(rng);}
    double gauss(){count[2]++;return norm(rng);}
    V normal3(){return {gauss(),gauss(),gauss()};}
    V b(V x) {
        double out[3];
        count[4]++;
        if(field(x.x,x.y,x.z,out)) throw 1;
        V v={out[0],out[1],out[2]};
        if(!(v.sq()<=L*L)) throw 2;
        return v;
    }

    void prepare(){
        dt=1./n;
        for(blocks=16;;blocks*=2) {
            span=n/blocks;
            D=0;
            for(int64_t m=span;m>1;m/=2) D++;
            layer.assign(D+1,Node{});
            auto& leaf=layer[D];
            leaf.A=2*L*L*dt;
            leaf.sd=1.;
            double logZ=0.;
            for(int j=D-1;j>=0;j--){
                Node& r=layer[j];
                Node& nxt=layer[j+1];
                r.q=dt*(span>>(j+1));
                r.rootq=sqrt(r.q);
                double s=sqrt(6.),a=L*r.rootq;
                double w=H*pow(r.q,0.5*(1+alpha))*pow(alpha,alpha/2)
                            *pow((s+a)/sqrt(1+alpha),1+alpha);
                r.v=w*(1+alpha)/(2*s*(s+a));
                r.a=w-r.v*6;
                r.B=2*r.v+nxt.B;
                if (r.B>=.9) {logZ=1.e10;break;}
                r.sd=1/sqrt(1-r.B);
                r.empty_sd=1/sqrt(1+r.B);
                r.A=2*r.a+2*nxt.A+1.5*log1p(2*r.B/(1-r.B));
                logZ+=ldexp(r.a-1.5*log1p(-r.B),j);
            }
            if (logZ<1.e9) logZ-=1.5*log1p(-layer[0].B);
            // Keep the analytic normalizing constant at most e.
            if (logZ<=1.) break;
            if(blocks==n) throw 3;
        }
        count[5]=blocks;
    }

    // G conditional on at least one live test in this subtree.
    V draw_detail(const Node& r,double p2){
        const double base=r.A+r.B*p2;
        double deterministic=base-1.5*log1p(2*r.B*r.sd*r.sd);
        if(uniform()*(-expm1(-base)) < -expm1(-deterministic))
            return normal3()*r.sd;
        // Chi(5) instead of Chi(3) samples the radius-squared size bias.
        if (!(r.B>0)) throw 4;
        while(true){
            count[8]++;
            V u=normal3();
            double x=gauss(),y=gauss(),r2=u.sq()+x*x+y*y,t=r.B*r.sd*r.sd*r2;
            if(!(u.sq()>0 && t>0 && isfinite(t))) throw 7;
            if(uniform()*t < -expm1(-t)) return u*(r.sd*sqrt(r2/u.sq()));
            count[9]++;
        }
    }

    static double pass(double cap,double gap){
        // (exp(-gap)-exp(-cap))/(1-exp(-cap)), 0<=gap<=cap.
        if(!(cap>0 && gap>=0 && gap<=cap)) throw 5;
        return exp(-gap)*(-expm1(gap-cap))/(-expm1(-cap));
    }

    bool visit(int j,int64_t l,int64_t m,V left,V P){
        count[1]++;
        Node& r=layer[j];
        if(j==D){
            count[7]++;
            V delta=b(left)-anchor;
            if(uniform()<pass(r.A,.5*dt*delta.sq())) return true;
            count[12]++;
            return false;
        }
        const Node& ch=layer[j+1];
        V G=draw_detail(r,P.sq());
        V U=(P+G)*(1/sqrt(2.)), W=(P-G)*(1/sqrt(2.));
        V mid=left+anchor*r.q+U*r.rootq;
        // Only the coarsest contrasts can be ancestors of a target date.
        if(save && m/2>=stride) knots.push_back({l+m/2,mid});
        const double cap=r.a+r.v*(P.sq()+G.sq());
        double t[3]={2*cap,ch.A+ch.B*U.sq(),ch.A+ch.B*W.sq()};
        bool live=false, flags[3]={false,false,false};
        for(int k=0;k<3;k++){
            double den=1.;
            if(!live){
                double rem=t[k];
                for(int a=k+1;a<3;a++) rem+=t[a];
                den=-expm1(-rem);
            }
            flags[k]=uniform()*den < -expm1(-t[k]);
            live|=flags[k];
        }
        if(!live) throw 6;
        if(flags[0]){
            count[6]++;
            V b0=l ? b(left) : anchor;
            double score=r.rootq*(b(mid)-b0).dot(W);
            if(uniform()>=pass(2*cap,cap-score)){count[11]++;return false;}
        }
        if(flags[1]&&!visit(j+1,l,m/2,left,U))return false;
        if(flags[2]&&!visit(j+1,l+m/2,m/2,mid,W))return false;
        return true;
    }

    // Fill just the ancestors of a requested, as yet unknown, tick.
    // Emptiness tilts each missing contrast by its squared norm.
    void complete(int t){
        if(grid[t].known) return;
        int width=int(span/stride);
        int lo=(t/width)*width, hi=lo+width;
        if(t==lo || hi>TICKS || !grid[lo].known || !grid[hi].known) throw 8;
        for(int j=0; hi-lo>1; ++j){
            int mid=(lo+hi)/2;
            if(!grid[mid].known){
                double sd=sqrt(.5*layer[j].q)*layer[j].empty_sd;
                grid[mid]={(grid[lo].val+grid[hi].val)*.5+normal3()*sd,true};
                count[13]++;
            }
            if(mid==t) return;
            if(mid<t) lo=mid; else hi=mid;
        }
        throw 8;
    }

    void run(V* path,const int64_t* steps,int ndates){
        prepare();
        stride=n/TICKS;
        int next=0;
        V start={0,0,0};
        for(int64_t i=0;i<blocks;i++){
            const int64_t right=(i+1)*span;
            // 'steps' ends at n. Aligned schedules need no reconstruction.
            save=steps[next]<right;
            long long attempts_before=count[0];
            anchor=b(start);
            const Node& r=layer[0];
            while(true){
                count[0]++;
                V P=normal3()*r.sd;
                V end=start+anchor*(span*dt)+P*sqrt(span*dt);
                knots.clear();
                bool live=uniform() < -expm1(-r.A-r.B*P.sq());
                if(!live) count[10]++;
                if(live && !visit(0,0,span,start,P)) continue;
                count[14]=max(count[14],count[0]-attempts_before);
                if(save){
                    if(grid.empty()) grid.resize(TICKS+1);
                    grid[i*span/stride]={start,true};
                    for(auto& v:knots){
                        grid[(i*span+v.i)/stride]={v.val,true};
                    }
                    grid[right/stride]={end,true};
                    while(steps[next]<right) ++next;
                }
                if(steps[next]==right) path[next++]=end;
                start=end;
                break;
            }
        }
        if(next!=ndates) throw 8;
        // Defer every additional normal until after the proposal RNG stream.
        if(!grid.empty()){
            for(int k=0;k<ndates;++k) if(steps[k]%span){
                int t=int(steps[k]/stride);
                complete(t);
                path[k]=grid[t].val;
            }
        }
        count[15]=sizeof(Engine)+layer.capacity()*sizeof(Node)
                  +knots.capacity()*sizeof(Knot)+grid.capacity()*sizeof(Point);
    }
};

extern "C" int sample_tree(Field field,double L,double H,double alpha,int64_t n,
                            uint64_t seed,V* path,const int64_t* steps,
                            int ndates,long long* count){
    try{
        Engine sampler;
        sampler.rng.seed(seed);
        sampler.n=n;sampler.L=L;sampler.H=H;sampler.alpha=alpha;
        sampler.count=count;sampler.field=field;
        sampler.run(path,steps,ndates);
    } catch(int status){return status;}catch(...){return 9;}
    return 0;
}
