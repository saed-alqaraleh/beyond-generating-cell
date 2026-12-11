#include <cstdint>
#include <vector>
#include <cstdlib>
#include <cassert>
#include <fstream>
using namespace std;
struct RNG{uint64_t x; uint64_t next(){uint64_t z=(x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);} uint32_t pick(uint32_t n){uint64_t t=(uint64_t(0)-n)%n,z;do{z=next();}while(z<t);return z%n;}};
template<class T>void readv(ifstream& f,vector<T>& a,size_t n){a.resize(n);f.read((char*)a.data(),n*sizeof(T));assert(f);}
template<class T>void writev(ofstream& f,const vector<T>& a){f.write((const char*)a.data(),a.size()*sizeof(T));assert(f);}
int main(int argc,char**argv){assert(argc==6);ifstream f(argv[1],ios::binary);int32_t n,c,e,g;f.read((char*)&n,4);f.read((char*)&c,4);f.read((char*)&e,4);f.read((char*)&g,4);vector<uint8_t> adj,grp;vector<int32_t> src,rows,cols,starts;readv(f,adj,size_t(n)*c);readv(f,grp,size_t(n)*c);readv(f,src,n);readv(f,rows,e);readv(f,cols,e);readv(f,starts,g+1);vector<int32_t> offsets,neighbors;readv(f,offsets,e+1);readv(f,neighbors,offsets.back());int burn=atoi(argv[3]),thin=atoi(argv[4]),draws=250;RNG rng{strtoull(argv[5],nullptr,10)};ofstream out(argv[2],ios::binary);vector<uint64_t> acc(g*2),prop(g*2);auto step=[&](int k,int mult,int phase){int l=starts[k],m=starts[k+1]-l;if(m<2)return;int steps=mult*m;prop[phase*g+k]+=steps;for(int i=0;i<steps;++i){int a=l+rng.pick(m),b; if(offsets[a+1]>offsets[a] && rng.pick(10)<9) b=neighbors[offsets[a]+rng.pick(offsets[a+1]-offsets[a])];else b=l+rng.pick(m);int r=rows[a],s=rows[b],u=cols[a],v=cols[b];if(r==s||u==v||v==src[r]||u==src[s])continue;size_t x=size_t(r)*c,y=size_t(s)*c;if(grp[x+v]!=k||grp[y+u]!=k||adj[x+v]||adj[y+u])continue;adj[x+u]=adj[y+v]=0;adj[x+v]=adj[y+u]=1;cols[a]=v;cols[b]=u;++acc[phase*g+k];}};for(int k=0;k<g;k++)step(k,burn,0);for(int d=0;d<draws;d++){for(int k=0;k<g;k++)step(k,thin,1);writev(out,cols);}writev(out,acc);writev(out,prop);}
