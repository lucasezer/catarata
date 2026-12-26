// Catarata: motor do Cascade 3 com pesos no formato casc1. Le comandos na entrada padrao e responde na saida padrao.
//   G <gerar> <n> ids...   gera (escolha do mais provavel) | N <n> ids...  perda media do texto | D <arquivo> <n> ids...  despeja as camadas do ultimo token | Q  sai
#include "nucleo.cuh"
#include "leitura.cuh"
#include "medida.cuh"
#include <functional>
#include <vector>
#include <string>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <cmath>
#ifndef DB
#define DB 8
#endif
#ifndef DR
#define DR 4
#endif
#define CK(x) do{ cudaError_t e_=(x); if(e_!=cudaSuccess){ printf("ERRO CUDA linha %d: %s\n",__LINE__,cudaGetErrorString(e_)); fflush(stdout); exit(1);} }while(0)
#define MORRE(...) do{ printf("ERRO "); printf(__VA_ARGS__); printf("\n"); fflush(stdout); exit(1);}while(0)
static const char* ORD="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
struct Est { int pos, token, np, id; float M, z; double perda; };
struct Par { float inv_t, top_p, min_p; int top_k; uint32_t semente; int corte; };   // corte: ultima faixa aceita no sorteio
constexpr int NBIN=1024;                                                              // faixas de 1/32 de distancia (em logit/temperatura) ate o mais provavel
inline uint32_t mx(uint32_t x){ x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16; return x; }
size_t total=0; template<class T> T* al(size_t n){ T* p; CK(cudaMalloc((void**)&p,n*sizeof(T))); total+=n*sizeof(T); return p; }
// ---------- fim do token: maior logit, perda e proximo token (forcado enquanto houver texto dado)
__global__ __launch_bounds__(256) void k_melhor(const float2* b,Est* e){ __shared__ float2 s[8]; int i=threadIdx.x; float m=-1e30f; int id=0; for(int k=0;k<4;k++){ float2 t=b[i*4+k]; int ti=__float_as_int(t.y); if(t.x>m||(t.x==m&&ti<id)){m=t.x;id=ti;} }
  for(int o=16;o;o>>=1){ float om=__shfl_xor_sync(0xffffffffu,m,o); int oi=__shfl_xor_sync(0xffffffffu,id,o); if(om>m||(om==m&&oi<id)){m=om;id=oi;} }
  if(!(i&31)) s[i>>5]=make_float2(m,__int_as_float(id)); __syncthreads();
  if(!i){ for(int k=0;k<8;k++){ int ti=__float_as_int(s[k].y); if(s[k].x>m||(s[k].x==m&&ti<id)){m=s[k].x;id=ti;} } e->id=id; e->M=m; e->z=0; } }
__global__ __launch_bounds__(256) void k_soma(const float* lg,Est* e){ int i=blockIdx.x*256+threadIdx.x; float M=e->M,s=0; for(int k=0;k<4;k++) s+=expf(lg[i*4+k]-M); s=wsum(s); if(!(threadIdx.x&31)) atomicAdd(&e->z,s); }
constexpr int INVALIDO=-1;   // no lugar do token: a passada nao deu numeros validos. Quantizar NaN da zero, entao o sinal e logit 0 (ou nao finito) nos dois tokens de fim
GI bool ruim(float v){ return v==0.f||!isfinite(v); }
__global__ void k_anda(const float* lg,Est* e,int* seq,int perda){ int p=e->pos+1; if(p<e->np){ if(perda) e->perda+=double(logf(e->z)+e->M-lg[seq[p]]); e->token=seq[p]; } else { seq[p]=ruim(lg[2])&&ruim(lg[11])?INVALIDO:e->id; e->token=e->id; } e->pos=p; }
// ---------- sorteio na placa: histograma da distancia ate o mais provavel -> corte do top-p -> ruido de Gumbel e maior soma
GI uint32_t mist(uint32_t a,uint32_t b,uint32_t c){ uint32_t x=a*0x9e3779b1u^b*0x85ebca77u^c*0xc2b2ae3du; for(int r=0;r<3;r++){ x^=x>>16; x*=0x7feb352du; x^=x>>15; x+=a^(b<<7)^(c<<13); x*=0x846ca68bu; } return x^(x>>16); }
__global__ __launch_bounds__(256) void k_faixas(const float* lg,const Est* e,const Par* p,float2* hist){ int i=blockIdx.x*256+threadIdx.x; float M=e->M,it=p->inv_t; for(int k=0;k<4;k++){ float d=(M-lg[i*4+k])*it; if(d<32.f){ int b=int(d*(NBIN/32.f)); b=b>=NBIN?NBIN-1:b; atomicAdd(&hist[b].x,expf(-d)); atomicAdd(&hist[b].y,1.f); } } }
__global__ __launch_bounds__(256) void k_corte(float2* hist,Par* p){ __shared__ float2 h[NBIN]; int i=threadIdx.x; for(int j=i;j<NBIN;j+=256){ h[j]=hist[j]; hist[j]=make_float2(0,0); } __syncthreads(); if(i) return;
  float t=0; for(int j=0;j<NBIN;j++) t+=h[j].x; float alvo=p->top_p*t,s=0,c=0; int lim=p->min_p>0?int(-logf(p->min_p)*(NBIN/32.f)):NBIN-1,j=0; for(;j<NBIN-1;j++){ s+=h[j].x; c+=h[j].y; if(s>=alvo||(p->top_k>0&&c>=p->top_k)||j>=lim) break; } p->corte=j; }
__global__ __launch_bounds__(256) void k_gumbel(const float* lg,const Est* e,const Par* p,float2* b){ int i=blockIdx.x*256+threadIdx.x; float M=e->M,it=p->inv_t,m=-1e30f; int id=0,corte=p->corte; uint32_t sm=p->semente,pos=e->pos;
  for(int k=0;k<4;k++){ float d=(M-lg[i*4+k])*it; if(d<32.f&&int(d*(NBIN/32.f))<=corte){ float u=(float(mist(sm,pos,i*4+k)>>8)+.5f)*(1.f/16777216.f),g=-logf(-logf(u))-d; if(g>m){ m=g; id=i*4+k; } } }
  for(int o=16;o;o>>=1){ float om=__shfl_xor_sync(0xffffffffu,m,o); int oi=__shfl_xor_sync(0xffffffffu,id,o); if(om>m||(om==m&&oi<id)){m=om;id=oi;} } if(!(threadIdx.x&31)) b[i>>5]=make_float2(m,__int_as_float(id)); }
__global__ void k_emb2(const uint16_t* E,const Est* e,float* R){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<H) R[i]=__uint_as_float(uint32_t(E[uint64_t(e->token)*H+i])<<16); }
// ---------- leitura dos arquivos
struct Arq { FILE* f=nullptr; std::string h; uint64_t base=0; };
char* palco; constexpr size_t PALCO=64u<<20;
Arq abre(const std::string& p){ Arq a; a.f=fopen(p.c_str(),"rb"); if(!a.f) MORRE("nao abri %s",p.c_str()); uint64_t n; if(fread(&n,8,1,a.f)!=1||n>(64u<<20)) MORRE("cabecalho ruim em %s",p.c_str()); std::string h(n,0); if(fread(h.data(),1,n,a.f)!=n) MORRE("cabecalho curto"); a.base=8+n; for(char c:h) if(!isspace((unsigned char)c)) a.h+=c; return a; }
void* le(Arq& a,const std::string& nome,const char* tipo,size_t bytes){
  size_t i=a.h.find("\""+nome+"\":{"); if(i==std::string::npos) MORRE("falta o tensor %s",nome.c_str()); std::string o=a.h.substr(i,a.h.find('}',i)-i);
  if(o.find(std::string("\"dtype\":\"")+tipo+"\"")==std::string::npos) MORRE("%s nao e %s",nome.c_str(),tipo); unsigned long long x,y; size_t j=o.find("\"data_offsets\":["); if(j==std::string::npos||sscanf(o.c_str()+j,"\"data_offsets\":[%llu,%llu",&x,&y)!=2) MORRE("posicao ruim %s",nome.c_str());
  if(y-x!=bytes) MORRE("%s tem %llu bytes, esperava %zu",nome.c_str(),y-x,bytes); if(_fseeki64(a.f,a.base+x,SEEK_SET)) MORRE("busca"); char* d=al<char>(bytes);
  for(size_t k=0;k<bytes;k+=PALCO){ size_t n=bytes-k<PALCO?bytes-k:PALCO; if(fread(palco,1,n,a.f)!=n) MORRE("arquivo curto em %s",nome.c_str()); CK(cudaMemcpy(d+k,palco,n,cudaMemcpyHostToDevice)); } return d; }
W lem(Arq& a,const std::string& n,int bits,size_t N,size_t K){ W w; w.q=le(a,n+".q",bits==4?"U8":"I8",N*K*bits/8); w.s=(__half*)le(a,n+".s","F16",N*K/64*2); return w; }
float* lef(Arq& a,const std::string& n,size_t c){ return (float*)le(a,n,"F32",c*4); }
// ---------- modelo
struct Cam { char t; float* wn; W in,out; float4* cw; float *cb,*dtb,*alog,*D,*gn; float4 *hist,*S; __half* rt; float* bias; W eu,ed,su,sd; W qkv,o; int8_t* K; __half* sK; };
struct Buf { float *R,*p,*xbc,*dt,*dec,*y,*lg,*u,*d,*q,*pm,*pl,*po,*lv; X8 a,b,c,e; __half* xn; Rota* r; float2* mx; Est* ct; int* seq; Par* par; float2* hist; } B;
X8 ax(int s){ X8 a; a.x=al<int4>(s); a.s=al<float>(s); a.c=al<int>(s); return a; }
std::vector<Cam> L; W head; uint16_t* emb; float* fn; int64_t CAP; cudaStream_t st;
template<bool XN> void norma(char ant,float* wn,X8 a){
  if(ant==0) k_norm<0,XN><<<1,192,0,st>>>(B.R,B.d,B.r,wn,a,B.xn); else if(ant=='E') k_norm<2,XN><<<1,192,0,st>>>(B.R,B.d,B.r,wn,a,B.xn); else k_norm<1,XN><<<1,192,0,st>>>(B.R,B.d,B.r,wn,a,B.xn); }
void f_norm(int i){ char an=i?L[i-1].t:0; if(L[i].t=='E') norma<true>(an,L[i].wn,B.a); else norma<false>(an,L[i].wn,B.a); }
void f_corpo(int i){ Cam& c=L[i]; const Ctrl* ct=(const Ctrl*)B.ct;   // os kernels de atencao so leem pos, primeiro campo dos dois
  if(c.t=='M'){ k_gemv<DB,MP,H><<<MP/4,128,0,st>>>(c.in,B.a,B.p); k_mpre<<<25,256,0,st>>>(B.p,c.hist,c.hist,c.cw,c.cb,c.dtb,c.alog,B.xbc,B.dt,B.dec);
    k_ssm<<<512,256,0,st>>>(c.S,c.S,B.xbc,B.dt,B.dec,c.D,B.y); k_gate<<<1,256,0,st>>>(B.p,B.y,c.gn,B.b); k_gemv<DB,H,MI><<<H/4,128,0,st>>>(c.out,B.b,B.d); }
  else if(c.t=='E'){ k_router<<<32,128,0,st>>>(c.rt,B.xn,B.lg); k_top6<<<1,32,0,st>>>(B.lg,c.bias,B.r); k_up7<DR><<<(TOP*UE+US)/4,128,0,st>>>(c.eu,c.su,B.a,B.r,B.u);
    k_relu<<<4,232,0,st>>>(B.u,B.c); k_down7<DR><<<7*H/4,128,0,st>>>(c.ed,c.sd,B.c,B.r,B.d); }
  else { k_gemv<DR,QKV,H><<<QKV/4,128,0,st>>>(c.qkv,B.a,B.q); k_kv<<<1,16,0,st>>>(B.q,c.K,c.sK,CAP,ct); k_att<<<dim3(ATB,2),128,0,st>>>(B.q,c.K,c.sK,CAP,ct,B.pm,B.pl,B.po);
    k_attred<<<8,32,0,st>>>(B.pm,B.pl,B.po,B.e); k_gemv<DR,H,MI><<<H/4,128,0,st>>>(c.o,B.e,B.d); }
  CK(cudaGetLastError()); }
void f_ini(){ k_emb2<<<11,256,0,st>>>(emb,B.ct,B.R); }
void f_fim(int modo){ bool perda=modo==1; norma<false>(L.back().t,fn,B.a); k_gemv<DB,VOC,H><<<VOC/4,128,0,st>>>(head,B.a,B.lv); k_max1<<<128,256,0,st>>>(B.lv,B.mx); k_melhor<<<1,256,0,st>>>(B.mx,B.ct); if(perda) k_soma<<<128,256,0,st>>>(B.lv,B.ct);
  if(modo==2){ k_faixas<<<128,256,0,st>>>(B.lv,B.ct,B.par,B.hist); k_corte<<<1,256,0,st>>>(B.hist,B.par); k_gumbel<<<128,256,0,st>>>(B.lv,B.ct,B.par,B.mx); k_melhor<<<1,256,0,st>>>(B.mx,B.ct); } k_anda<<<1,1,0,st>>>(B.lv,B.ct,B.seq,perda); CK(cudaGetLastError()); }
void zera(const std::vector<int>& ids){ for(auto& c:L) if(c.t=='M'){ CK(cudaMemset(c.hist,0,MC*16)); CK(cudaMemset(c.S,0,size_t(MI)*128*4)); }
  Est e{}; e.np=(int)ids.size(); e.token=ids[0]; CK(cudaMemcpy(B.ct,&e,sizeof e,cudaMemcpyHostToDevice)); CK(cudaMemcpy(B.seq,ids.data(),ids.size()*4,cudaMemcpyHostToDevice)); }
// ---------- leitura em blocos
struct Lote { float *R,*P,*xbc,*dt,*dec,*y,*lg,*pw,*U,*sU,*DP,*Us,*sUs,*D; __half *X,*XU,*XUs; int *id,*pos,*inv,*cnt,*ini,*lista,*ids; Job* jobs; } T;
void lote(){ T.R=al<float>(TL*H);T.P=al<float>(TL*MP);T.xbc=al<float>(TL*MC);T.dt=al<float>(TL*NH);T.dec=al<float>(TL*NH);T.y=al<float>(TL*MI);T.lg=al<float>(TL*NEXP);T.pw=al<float>(NPAR);T.U=al<float>(size_t(NPAR)*UE);T.sU=al<float>(NPAR);T.DP=al<float>(size_t(NPAR)*H);T.Us=al<float>(TL*US);T.sUs=al<float>(TL);T.D=al<float>(TL*H);
  T.X=al<__half>(TL*MI);T.XU=al<__half>(size_t(NPAR)*UE);T.XUs=al<__half>(TL*US);T.id=al<int>(NPAR);T.pos=al<int>(NPAR);T.inv=al<int>(NPAR);T.cnt=al<int>(NEXP);T.ini=al<int>(NEXP);T.lista=al<int>(NPAR);T.ids=al<int>(TL);T.jobs=al<Job>(NJOB); CK(cudaMemset(T.cnt,0,NEXP*4)); }
void b_norm(int i,int n){ char an=i?L[i-1].t:0; float* wn=i<52?L[i].wn:fn; if(!an) k_normL<0><<<n,192,0,st>>>(T.R,T.D,T.DP,T.inv,T.pw,wn,T.X); else if(an=='E') k_normL<2><<<n,192,0,st>>>(T.R,T.D,T.DP,T.inv,T.pw,wn,T.X); else k_normL<1><<<n,192,0,st>>>(T.R,T.D,T.DP,T.inv,T.pw,wn,T.X); CK(cudaGetLastError()); }
template<int BITS> void densa(W w,int N,int K,const __half* X,const float* sx,float* Y,int n){ k_gemm<BITS,2,0><<<dim3((n+63)/64,(N+127)/128),256,0,st>>>(w,N,K,X,sx,Y,n,nullptr,nullptr); }
std::function<void(int,const __half*,const float*,int,int)> gancho;   // (qual, X, escala, K, n): 0 entrada, 1 saida, 2 especialista sobe, 3 especialista desce, 4 comum sobe, 5 comum desce
#define GANCHO(...) if(gancho) gancho(__VA_ARGS__)
template<int BD=DB,int BR=DR,int BE=4> void b_corpo(int i,int n,int p0){ Cam& c=L[i];
  if(c.t=='M'){ GANCHO(0,T.X,nullptr,H,n); densa<BD>(c.in,MP,H,T.X,nullptr,T.P,n); k_mpreL<<<(n*MC+255)/256,256,0,st>>>(T.P,c.hist,c.cw,c.cb,T.xbc,n); k_dtL<<<(n*NH+255)/256,256,0,st>>>(T.P,c.dtb,c.alog,T.dt,T.dec,n);
    k_ssmL<<<512,256,0,st>>>(c.S,T.xbc,T.dt,T.dec,c.D,T.y,n); k_histL<<<24,256,0,st>>>(T.P,c.hist,n); k_gateL<<<n,256,0,st>>>(T.P,T.y,c.gn,T.X); GANCHO(1,T.X,nullptr,MI,n); densa<BD>(c.out,H,MI,T.X,nullptr,T.D,n); }
  else if(c.t=='E'){ W r; r.q=c.rt; r.s=nullptr; densa<16>(r,NEXP,H,T.X,nullptr,T.lg,n); k_topL<<<(n+7)/8,256,0,st>>>(T.lg,c.bias,T.id,T.pw,T.cnt,T.pos,n); k_jobs<<<1,128,0,st>>>(T.cnt,T.ini,T.jobs); k_lista<<<(n*TOP+255)/256,256,0,st>>>(T.id,T.pos,T.ini,T.inv,T.lista,n);
    GANCHO(2,T.X,nullptr,H,n); GANCHO(4,T.X,nullptr,H,n); k_gemm<BE,TWE,1><<<dim3((UE+127)/128,NJOB),128*TWE,0,st>>>(c.eu,UE,H,T.X,nullptr,T.U,0,T.jobs,T.lista); densa<BR>(c.su,US,H,T.X,nullptr,T.Us,n); k_reluL<UE><<<n*TOP,256,0,st>>>(T.U,T.XU,T.sU,n*TOP); k_reluL<US><<<n,256,0,st>>>(T.Us,T.XUs,T.sUs,n);
    GANCHO(3,T.XU,T.sU,UE,n); GANCHO(5,T.XUs,T.sUs,US,n); k_gemm<BE,TWE,2><<<dim3(H/128,NJOB),128*TWE,0,st>>>(c.ed,H,UE,T.XU,T.sU,T.DP,0,T.jobs,T.lista); densa<BR>(c.sd,H,US,T.XUs,T.sUs,T.D,n); }
  else { GANCHO(0,T.X,nullptr,H,n); densa<BR>(c.qkv,QKV,H,T.X,nullptr,T.P,n); k_kvL<<<(n+7)/8,128,0,st>>>(T.P,c.K,c.sK,CAP,p0,n); k_attL<<<dim3((n+63)/64,32),128,0,st>>>(T.P,c.K,c.sK,CAP,p0,n,T.X); GANCHO(1,T.X,nullptr,MI,n); densa<BR>(c.o,H,MI,T.X,nullptr,T.D,n); }
  CK(cudaGetLastError()); }
void b_ini(const int* ids,int n){ CK(cudaMemcpyAsync(T.ids,ids,n*4,cudaMemcpyHostToDevice,st)); k_embL<<<(n*H+255)/256,256,0,st>>>(emb,T.ids,T.R,n); }
void leitura(const std::vector<int>& ids,int ate){ for(int p=0;p<ate;p+=TL){ int n=ate-p<TL?ate-p:TL; b_ini(ids.data()+p,n); for(int i=0;i<52;i++){ b_norm(i,n); b_corpo(i,n,p); } }
  Est e{}; e.np=(int)ids.size(); e.pos=ate; e.token=ids[ate]; CK(cudaMemcpyAsync(B.ct,&e,sizeof e,cudaMemcpyHostToDevice,st)); CK(cudaStreamSynchronize(st)); }
template<class T_> std::vector<T_> traz(const T_* p,size_t n){ std::vector<T_> v(n); CK(cudaMemcpy(v.data(),p,n*sizeof(T_),cudaMemcpyDeviceToHost)); return v; }
double dif(const std::vector<float>& a,const std::vector<float>& b){ double x=0,y=0; for(size_t i=0;i<a.size();i++){ x+=double(a[i]-b[i])*(a[i]-b[i]); y+=double(a[i])*a[i]; } return sqrt(x/(y+1e-30)); }
// ---------- modelo original, camada por camada
struct Ten { FILE* f; uint64_t o,n; std::string d; }; std::map<std::string,Ten> TO;
void indexa(const std::string& dir){ for(int k=1;k<100;k++){ std::string p; FILE* f=nullptr; for(int tot=1;tot<100&&!f;tot++){ char n[80]; sprintf(n,"/model-%05d-of-%05d.safetensors",k,tot); f=fopen((dir+n).c_str(),"rb"); p=dir+n; } if(!f) break; fclose(f); Arq a=abre(p); const std::string& h=a.h; size_t i=0;
    while((i=h.find("\"dtype\":\"",i))!=std::string::npos){ size_t q=h.rfind("\":{",i),r=h.rfind('"',q-1),e=h.find('"',i+9),j=h.find("\"data_offsets\":[",i); unsigned long long x,y; if(sscanf(h.c_str()+j,"\"data_offsets\":[%llu,%llu",&x,&y)!=2) MORRE("indice"); TO[h.substr(r+1,q-r-1)]={a.f,a.base+x,y-x,h.substr(i+9,e-i-9)}; i=j; } } if(TO.empty()) MORRE("sem pesos originais"); }
uint16_t* tmpb; std::vector<void*> soltar;
void sobe(const std::string& n,size_t c,void* dst,bool meio){ auto it=TO.find(n); if(it==TO.end()) MORRE("falta %s",n.c_str()); Ten& t=it->second; if(t.d=="F32"&&!meio&&t.n==c*4){ if(_fseeki64(t.f,t.o,SEEK_SET)||fread(palco,1,t.n,t.f)!=t.n) MORRE("ler"); CK(cudaMemcpy(dst,palco,t.n,cudaMemcpyHostToDevice)); return; }
  if(t.d!="BF16"||t.n!=c*2) MORRE("%s: %s %llu",n.c_str(),t.d.c_str(),(unsigned long long)t.n); if(_fseeki64(t.f,t.o,SEEK_SET)) MORRE("busca"); for(size_t k=0;k<c;k+=PALCO/2){ size_t m=c-k<PALCO/2?c-k:PALCO/2; if(fread(palco,2,m,t.f)!=m) MORRE("ler"); CK(cudaMemcpy(tmpb,palco,m*2,cudaMemcpyHostToDevice)); if(meio) k_bf2h<<<4096,256,0,st>>>(tmpb,(__half*)dst+k,m); else k_bf2f<<<4096,256,0,st>>>(tmpb,(float*)dst+k,m); CK(cudaStreamSynchronize(st)); } }
float* of(const std::string& n,size_t c){ float* p=al<float>(c); soltar.push_back(p); sobe(n,c,p,false); return p; }
W oh(std::vector<std::string> ns,size_t N,size_t K){ __half* p=al<__half>(ns.size()*N*K); soltar.push_back(p); for(size_t i=0;i<ns.size();i++) sobe(ns[i],N*K,p+i*N*K,true); W w; w.q=p; w.s=nullptr; return w; }
void original(const std::string& dir,const std::string& sai,const std::vector<int>& ids){ indexa(dir); tmpb=al<uint16_t>(PALCO/2); int N=(int)ids.size(); float* Rt=al<float>(size_t(N)*H); __half* eb=(__half*)0; (void)eb; { float* E=of("backbone.embeddings.weight",size_t(VOC)*H); std::vector<float> l(H); for(int t=0;t<N;t++) CK(cudaMemcpyAsync(Rt+size_t(t)*H,E+size_t(ids[t])*H,H*4,cudaMemcpyDeviceToDevice,st)); CK(cudaStreamSynchronize(st)); }
  FILE* fi=fopen((sai+"/importancia.bin").c_str(),"wb"); if(!fi) MORRE("nao gravei"); L.assign(52,Cam{}); float* R0=T.R; int8_t* K=al<int8_t>(CAP*512); __half* sK=al<__half>(CAP*16); float4 *hi=al<float4>(MC),*S=al<float4>(MI*32); float* acc[6]; int kk[6]={H,MI,H,UE,H,US}; for(int q=0;q<6;q++) acc[q]=al<float>(size_t(kk[q])*(q==2||q==3?NEXP:1)); int* cont=al<int>(1); (void)cont;
  gancho=[&](int q,const __half* X,const float* sx,int k,int n){ if(q==2||q==3) k_impE<<<dim3((k+255)/256,n*TOP),256,0,st>>>(X,sx,T.id,T.inv,T.pw,k,n,acc[q],q==3); else k_impD<<<(k+255)/256,256,0,st>>>(X,sx,k,n,acc[q]); CK(cudaGetLastError()); };
  for(int i=0;i<52;i++){ for(void* p:soltar) CK(cudaFree(p)); soltar.clear(); Cam& c=L[i]; c.t=ORD[i]; char l[64]; sprintf(l,"backbone.layers.%d.",i); std::string b=l,m=b+"mixer."; c.wn=of(b+"norm.weight",H); for(int q=0;q<6;q++) CK(cudaMemset(acc[q],0,size_t(kk[q])*(q==2||q==3?NEXP:1)*4));
    if(c.t=='M'){ c.in=oh({m+"in_proj.weight"},MP,H); c.out=oh({m+"out_proj.weight"},H,MI); c.cw=(float4*)of(m+"conv1d.weight",MC*4); c.cb=of(m+"conv1d.bias",MC); c.dtb=of(m+"dt_bias",NH); c.alog=of(m+"A_log",NH); c.D=of(m+"D",NH); c.gn=of(m+"norm.weight",MI); c.hist=hi; c.S=S; CK(cudaMemset(hi,0,MC*16)); CK(cudaMemset(S,0,size_t(MI)*512)); }
    else if(c.t=='E'){ c.rt=(__half*)oh({m+"gate.weight"},NEXP,H).q; c.bias=of(m+"gate.e_score_correction_bias",NEXP); std::vector<std::string> u,d; for(int e=0;e<NEXP;e++){ u.push_back(m+"experts."+std::to_string(e)+".up_proj.weight"); d.push_back(m+"experts."+std::to_string(e)+".down_proj.weight"); } c.eu=oh(u,UE,H); c.ed=oh(d,H,UE); c.su=oh({m+"shared_experts.up_proj.weight"},US,H); c.sd=oh({m+"shared_experts.down_proj.weight"},H,US); }
    else { __half* q=al<__half>(size_t(QKV)*H); soltar.push_back(q); sobe(m+"q_proj.weight",size_t(MI)*H,q,true); sobe(m+"k_proj.weight",size_t(256)*H,q+size_t(MI)*H,true); sobe(m+"v_proj.weight",size_t(256)*H,q+size_t(MI+256)*H,true); c.qkv.q=q; c.qkv.s=nullptr; c.o=oh({m+"o_proj.weight"},H,MI); c.K=K; c.sK=sK; }
    for(int p=0;p<N;p+=TL){ int n=N-p<TL?N-p:TL; T.R=Rt+size_t(p)*H; k_normL<0><<<n,192,0,st>>>(T.R,T.D,T.DP,T.inv,T.pw,c.wn,T.X); b_corpo<16,16,16>(i,n,p); if(c.t=='E') k_normL<2><<<n,192,0,st>>>(T.R,T.D,T.DP,T.inv,T.pw,c.wn,T.X); else k_normL<1><<<n,192,0,st>>>(T.R,T.D,T.DP,T.inv,T.pw,c.wn,T.X); CK(cudaGetLastError()); } CK(cudaStreamSynchronize(st));
    for(int q=0;q<6;q++){ bool usa=c.t=='E'?q>=2:q<2; if(usa){ auto v=traz(acc[q],size_t(kk[q])*(q==2||q==3?NEXP:1)); fwrite(v.data(),4,v.size(),fi); } } printf("%c",c.t); fflush(stdout); }
  fclose(fi); gancho=nullptr; for(void* p:soltar) CK(cudaFree(p)); soltar.clear(); fn=of("backbone.norm_f.weight",H); FILE* f=fopen((sai+"/final.bin").c_str(),"wb"); for(int p=0;p<N;p+=TL){ int n=N-p<TL?N-p:TL; k_normL<0><<<n,192,0,st>>>(Rt+size_t(p)*H,T.D,T.DP,T.inv,T.pw,fn,T.X); CK(cudaStreamSynchronize(st)); auto v=traz((uint16_t*)T.X,size_t(n)*H); fwrite(v.data(),2,v.size(),f); } fclose(f);
  W h=oh({"lm_head.weight"},VOC,H); f=fopen((sai+"/cabeca.bin").c_str(),"wb"); auto v=traz((const uint16_t*)h.q,size_t(VOC)*H); fwrite(v.data(),2,v.size(),f); fclose(f); T.R=R0; printf("\nORIGINAL PRONTO %d tokens\n",N); }
void mede_kl(const std::string& dir,const std::vector<int>& ids,const std::string& sai){ int N=(int)ids.size(); constexpr int BL=128; float *lq=al<float>(size_t(BL)*VOC),*lo=al<float>(size_t(BL)*VOC); Med* md=al<Med>(BL); int* alvo=al<int>(BL); __half *xo=al<__half>(size_t(BL)*H),*ho=al<__half>(size_t(VOC)*H); W hw; hw.q=ho; hw.s=nullptr;
  FILE* f=fopen((dir+"/cabeca.bin").c_str(),"rb"); if(!f) MORRE("sem cabeca.bin"); for(size_t k=0;k<size_t(VOC)*H*2;k+=PALCO){ size_t n=size_t(VOC)*H*2-k<PALCO?size_t(VOC)*H*2-k:PALCO; if(fread(palco,1,n,f)!=n) MORRE("curto"); CK(cudaMemcpy((char*)ho+k,palco,n,cudaMemcpyHostToDevice)); } fclose(f); f=fopen((dir+"/final.bin").c_str(),"rb"); if(!f) MORRE("sem final.bin"); std::vector<Med> tudo;
  for(int p=0;p<N;p+=TL){ int n=N-p<TL?N-p:TL; b_ini(ids.data()+p,n); for(int i=0;i<52;i++){ b_norm(i,n); b_corpo(i,n,p); } b_norm(52,n);
    for(int a=0;a<n;a+=BL){ int m=n-a<BL?n-a:BL; if(fread(palco,2,size_t(m)*H,f)!=size_t(m)*H) MORRE("final.bin curto"); CK(cudaMemcpy(xo,palco,size_t(m)*H*2,cudaMemcpyHostToDevice)); std::vector<int> av(m); for(int j=0;j<m;j++) av[j]=ids[p+a+j+1<N?p+a+j+1:0]; CK(cudaMemcpy(alvo,av.data(),m*4,cudaMemcpyHostToDevice));
      densa<DB>(head,VOC,H,T.X+size_t(a)*H,nullptr,lq,m); densa<16>(hw,VOC,H,xo,nullptr,lo,m); k_med<<<m,256,0,st>>>(lq,lo,alvo,md,m); CK(cudaStreamSynchronize(st)); auto v=traz(md,m); tudo.insert(tudo.end(),v.begin(),v.end()); } } fclose(f);
  double a=0,b=0,c=0,g=0; for(int i=0;i<N-1;i++){ a+=tudo[i].perda; b+=tudo[i].perdaO; c+=tudo[i].kl; g+=tudo[i].igual; } f=fopen(sai.c_str(),"wb"); if(f){ fwrite(tudo.data(),sizeof(Med),N-1,f); fclose(f); } printf("MEDIDA perda %.4f original %.4f distancia %.5f mesma escolha %.2f%% em %d\n",a/(N-1),b/(N-1),c/(N-1),100*g/(N-1),N-1); }
std::vector<int> leids(){ int n; if(scanf("%d",&n)!=1||n<1||n>=CAP) MORRE("quantidade de tokens invalida"); std::vector<int> v(n); for(int& x:v) if(scanf("%d",&x)!=1||x<0||x>=VOC) MORRE("token invalido"); return v; }
double agora(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
cudaGraphExec_t GG,GN,GS;
void carrega(const std::string& dir,const std::string& var){ Arq g=abre(dir+"/denso-"+var+".safetensors");
  for(int i=0;i<52;i++){ Cam c{}; c.t=ORD[i]; char l[8]; sprintf(l,"%02d.",i); std::string p=l; c.wn=lef(g,p+"norm",H);
    if(c.t=='M'){ c.in=lem(g,p+"in",DB,MP,H); c.out=lem(g,p+"out",DB,H,MI); c.cw=(float4*)lef(g,p+"cw",MC*4); c.cb=lef(g,p+"cb",MC); c.dtb=lef(g,p+"dtb",NH); c.alog=lef(g,p+"alog",NH); c.D=lef(g,p+"D",NH); c.gn=lef(g,p+"gn",MI); c.hist=al<float4>(MC); c.S=al<float4>(MI*32); }
    else if(c.t=='E'){ c.rt=(__half*)le(g,p+"rt","F16",size_t(NEXP)*H*2); c.bias=lef(g,p+"bias",NEXP); c.su=lem(g,p+"su",DR,US,H); c.sd=lem(g,p+"sd",DR,H,US); char n[40]; sprintf(n,"/especialistas-%02d.safetensors",i); Arq x=abre(dir+n); c.eu=lem(x,"eu",4,size_t(NEXP)*UE,H); c.ed=lem(x,"ed",4,size_t(NEXP)*H,UE); fclose(x.f); }
    else { c.qkv=lem(g,p+"qkv",DR,QKV,H); c.o=lem(g,p+"o",DR,H,MI); c.K=al<int8_t>(CAP*512); c.sK=al<__half>(CAP*16); CK(cudaMemset(c.K,0,CAP*512)); CK(cudaMemset(c.sK,0,CAP*32)); } L.push_back(c); }
  emb=(uint16_t*)le(g,"emb","BF16",size_t(VOC)*H*2); fn=lef(g,"fn",H); head=lem(g,"head",DB,VOC,H); fclose(g.f);
  B.R=al<float>(H);B.p=al<float>(MP);B.xbc=al<float>(MC);B.dt=al<float>(NH);B.dec=al<float>(NH);B.y=al<float>(MI);B.lg=al<float>(NEXP);B.u=al<float>(6*UE+US);B.d=al<float>(7*H);B.q=al<float>(QKV);B.pm=al<float>(ATB*32);B.pl=al<float>(ATB*32);B.po=al<float>(ATB*32*128);B.lv=al<float>(VOC);B.a=ax(H/16);B.b=ax(256);B.c=ax(928);B.e=ax(256);B.xn=al<__half>(H);B.r=al<Rota>(1);B.mx=al<float2>(1024);B.ct=al<Est>(1);B.seq=al<int>(CAP+64); lote();
  auto cap=[&](int modo){ cudaGraph_t gr; cudaGraphExec_t e; CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal)); f_ini(); for(int i=0;i<52;i++){ f_norm(i); f_corpo(i); } f_fim(modo); CK(cudaStreamEndCapture(st,&gr)); CK(cudaGraphInstantiateWithFlags(&e,gr,0)); return e; };
  B.par=al<Par>(1); B.hist=al<float2>(NBIN); CK(cudaMemset(B.hist,0,NBIN*8)); GG=cap(0); GN=cap(1); GS=cap(2); }
#ifndef BIBLIOTECA
int main(int ac,char** av){ if(ac<4) MORRE("uso: motor <pasta> <variante> <contexto> [placa]"); if(ac>4){ _putenv("CUDA_DEVICE_ORDER=PCI_BUS_ID"); _putenv((std::string("CUDA_VISIBLE_DEVICES=")+av[4]).c_str()); }
  double t0=agora(); std::string dir=av[1]; CAP=atoll(av[3])/16*16; CK(cudaStreamCreate(&st)); CK(cudaHostAlloc((void**)&palco,PALCO,0)); if(std::string(av[2])=="original"){ lote(); char sai[512]; if(scanf("%511s",sai)!=1) MORRE("saida"); auto ids=leids(); original(dir,sai,ids); return 0; } carrega(dir,av[2]);
  printf("PRONTO %.1f s, %.2f GiB, contexto %lld\n",agora()-t0,total/1073741824.,(long long)CAP); fflush(stdout);
  auto roda=[&](cudaGraphExec_t g,int n){ for(int i=0;i<n;i++){ CK(cudaGraphLaunch(g,st)); if((i&63)==63) CK(cudaStreamSynchronize(st)); } CK(cudaStreamSynchronize(st)); };
  char cmd[8]; while(scanf("%7s",cmd)==1&&cmd[0]!='Q'){
    if(cmd[0]=='G'){ int n; if(scanf("%d",&n)!=1) MORRE("G"); auto ids=leids(); int np=(int)ids.size(); if(np+n>=CAP) MORRE("nao cabe no contexto"); zera(ids); double a=agora(); if(np>1) leitura(ids,np-1); double b=agora(); std::vector<int> s(n); int f=0; bool fim=false;
      while(f<n&&!fim){ int k=n-f<16?n-f:16; roda(GG,k); CK(cudaMemcpy(s.data()+f,B.seq+np+f,k*4,cudaMemcpyDeviceToHost)); for(int j=0;j<k&&!fim;j++){ f++; if(s[f-1]==11) fim=true; } } double c=agora();
      printf("GEROU %d leitura %.3f s escrita %.1f tok/s ids",f,b-a,((f+15)/16*16<n?(f+15)/16*16:n)/(c-b)); for(int j=0;j<f;j++) printf(" %d",s[j]); printf("\n"); }
    else if(cmd[0]=='N'){ auto ids=leids(); zera(ids); roda(GN,(int)ids.size()-1); Est e; CK(cudaMemcpy(&e,B.ct,sizeof e,cudaMemcpyDeviceToHost)); printf("PERDA %.6f em %d\n",e.perda/(ids.size()-1),(int)ids.size()-1); }
    else if(cmd[0]=='D'){ char arq[512]; if(scanf("%511s",arq)!=1) MORRE("D"); auto ids=leids(); zera(ids); roda(GG,(int)ids.size()-1); FILE* f=fopen(arq,"wb"); if(!f) MORRE("nao gravei"); std::vector<float> v(VOC); auto poe=[&](const void* p,size_t b){ CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(v.data(),p,b,cudaMemcpyDeviceToHost)); fwrite(v.data(),1,b,f); };
      f_ini(); for(int i=0;i<52;i++){ f_norm(i); poe(B.R,H*4); f_corpo(i); if(L[i].t=='E') poe(B.r,sizeof(Rota)); } f_fim(false); poe(B.R,H*4); poe(B.lv,size_t(VOC)*4); fclose(f); printf("DESPEJADO\n"); }
    else if(cmd[0]=='K'){ char d[512],o[512]; if(scanf("%511s %511s",d,o)!=2) MORRE("K"); auto ids=leids(); zera(ids); mede_kl(d,ids,o); }
    else if(cmd[0]=='P'){ char arq[512]; if(scanf("%511s",arq)!=1) MORRE("P"); auto ids=leids(); int n=(int)ids.size(); if(n>TL) MORRE("P aceita ate %d",TL); zera(ids); FILE* f=fopen(arq,"wb"); if(!f) MORRE("nao gravei"); b_ini(ids.data(),n); auto poe=[&]{ CK(cudaStreamSynchronize(st)); auto v=traz(T.R,size_t(n)*H); fwrite(v.data(),4,v.size(),f); }; for(int i=0;i<52;i++){ b_norm(i,n); poe(); b_corpo(i,n,0); } b_norm(52,n); poe(); fclose(f); printf("DESPEJADO\n"); }
    else if(cmd[0]=='V'){ auto ids=leids(); int n=(int)ids.size(); zera(ids); roda(GG,n); auto l1=traz(B.lv,VOC); std::vector<std::vector<float>> s1,h1; std::vector<std::vector<int8_t>> k1; for(auto& c:L){ if(c.t=='M'){ s1.push_back(traz((float*)c.S,size_t(MI)*128)); h1.push_back(traz((float*)c.hist,MC*4)); } if(c.t=='*') k1.push_back(traz(c.K,size_t(n)*128)); }
      zera(ids); leitura(ids,n-1); roda(GG,1); auto l2=traz(B.lv,VOC); printf("VERIFICA logits %.4f estados",dif(l1,l2)); int m=0,k=0; for(auto& c:L){ if(c.t=='M'){ printf(" %.3f/%.3f",dif(s1[m],traz((float*)c.S,size_t(MI)*128)),dif(h1[m],traz((float*)c.hist,MC*4))); m++; } if(c.t=='*'){ auto z=traz(c.K,size_t(n)*128); double x=0,y=0; for(size_t i=0;i<z.size();i++){ x+=(z[i]-k1[k][i])*(z[i]-k1[k][i]); y+=k1[k][i]*k1[k][i]; } printf(" KV%.3f",sqrt(x/y)); k++; } } printf("\n"); }
    else if(cmd[0]=='T'){ int n; if(scanf("%d",&n)!=1||n<2||n>=CAP) MORRE("T"); std::vector<int> ids(n); for(int i=0;i<n;i++) ids[i]=1000+int(mx(i)%100000u); zera(ids); double a=agora(); leitura(ids,n-1); double b=agora(); printf("LEITURA %d tokens em %.3f s = %.0f tok/s\n",n-1,b-a,(n-1)/(b-a));
      if(n<=TL+1){ for(int i=0;i<52;i++){ if(i!=0&&i!=1&&i!=3&&i!=5) continue; auto md=[&](const char* nm,auto fn_){ CK(cudaStreamSynchronize(st)); double x=agora(); for(int r=0;r<20;r++) fn_(); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st)); printf("  %s %.0f us;",nm,(agora()-x)/20*1e6); }; int q=n-1; b_norm(i,q); Cam& c=L[i]; md("norma",[&]{ b_norm(i,q); }); md("corpo",[&]{ b_corpo(i,q,0); });
        if(c.t=='M'){ md("entra",[&]{ densa<DB>(c.in,MP,H,T.X,nullptr,T.P,q); }); md("conv",[&]{ k_mpreL<<<(q*MC+255)/256,256,0,st>>>(T.P,c.hist,c.cw,c.cb,T.xbc,q); }); md("ssm",[&]{ k_ssmL<<<512,256,0,st>>>(c.S,T.xbc,T.dt,T.dec,c.D,T.y,q); }); md("porta",[&]{ k_gateL<<<q,256,0,st>>>(T.P,T.y,c.gn,T.X); }); md("sai",[&]{ densa<DB>(c.out,H,MI,T.X,nullptr,T.D,q); }); }
        if(c.t=='E'){ md("sobe",[&]{ k_gemm<4,TWE,1><<<dim3((UE+127)/128,NJOB),128*TWE,0,st>>>(c.eu,UE,H,T.X,nullptr,T.U,0,T.jobs,T.lista); }); md("comum",[&]{ densa<DR>(c.su,US,H,T.X,nullptr,T.Us,q); }); md("relu",[&]{ k_reluL<UE><<<q*TOP,256,0,st>>>(T.U,T.XU,T.sU,q*TOP); }); md("desce",[&]{ k_gemm<4,TWE,2><<<dim3(H/128,NJOB),128*TWE,0,st>>>(c.ed,H,UE,T.XU,T.sU,T.DP,0,T.jobs,T.lista); }); }
        printf("\n"); } } }
    else MORRE("comando %s",cmd); fflush(stdout); }
  return 0; }
#else
#include "biblioteca.cuh"
#endif
