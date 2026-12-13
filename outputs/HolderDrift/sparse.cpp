// Exact Euler law in R^3 via conditional Gaussian contrasts.
// Real-arithmetic derivation in TREE.md. This implementation uses doubles.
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
struct Engine{
    int64_t n,blocks,span; int D;
    double L,H,alpha,dt;
    Field field;
    mt19937_64 rng;
    normal_distribution<double> norm;
    vector<Node> layer;
    vector<Knot> knots;
    // proposals, active nodes visited, scalar normals, uniforms, evaluations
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
            V u=normal3();
            double x=gauss(),y=gauss(),r2=u.sq()+x*x+y*y,t=r.B*r.sd*r.sd*r2;
            if(uniform()*t < -expm1(-t)) return u*(r.sd*sqrt(r2/u.sq()));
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
            V delta=b(left)-anchor;
            return uniform()<pass(r.A,.5*dt*delta.sq());
        }
        const Node& ch=layer[j+1];
        V G=draw_detail(r,P.sq());
        V U=(P+G)*(1/sqrt(2.)), W=(P-G)*(1/sqrt(2.));
        V mid=left+anchor*r.q+U*r.rootq;
        knots.push_back({l+m/2,mid});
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
            V b0=l ? b(left) : anchor;
            double score=r.rootq*(b(mid)-b0).dot(W);
            if(uniform()>=pass(2*cap,cap-score)) return false;
        }
        if(flags[1]&&!visit(j+1,l,m/2,left,U))return false;
        if(flags[2]&&!visit(j+1,l+m/2,m/2,mid,W))return false;
        return true;
    }

    void run(V* path,unsigned char* known){
        prepare();
        V start={0,0,0};
        for(int64_t i=0;i<blocks;i++){
            anchor=b(start);
            const Node& r=layer[0];
            while(true){
                count[0]++;
                V P=normal3()*r.sd;
                V end=start+anchor*(span*dt)+P*sqrt(span*dt);
                knots.clear();
                bool live=uniform() < -expm1(-r.A-r.B*P.sq());
                if(live && !visit(0,0,span,start,P)) continue;
                if(known){
                    for(auto& v:knots){
                        int64_t ix=i*span+v.i-1;
                        path[ix]=v.val;known[ix]=1;
                    }
                    path[(i+1)*span-1]=end;
                } else if((i+1)%(blocks/16)==0) path[(i+1)/(blocks/16)-1]=end;
                start=end;
                break;
            }
        }
        if(known){
            // Each unrecorded midpoint belongs to an empty subtree.
            for(int j=0;j<D;j++){
                int64_t half=span>>(j+1);
                double sd=sqrt(.5*layer[j].q)*layer[j].empty_sd;
                V left={0,0,0};
                for(int64_t i=half-1;i<n;i+=2*half){
                    V right=path[i+half];
                    if(!known[i]) path[i]=(left+right)*.5+path[i]*sd;
                    left=right;
                }
            }
        }
    }
};

extern "C" int sample_tree(Field field,double L,double H,double alpha,int64_t n,
                            uint64_t seed,V* path,unsigned char* known,long long* count){
    try{
        Engine sampler;
        sampler.rng.seed(seed);
        sampler.n=n;sampler.L=L;sampler.H=H;sampler.alpha=alpha;
        sampler.count=count;sampler.field=field;
        sampler.run(path,known);
    } catch(int status){return status;}catch(...){return 9;}
    return 0;
}
