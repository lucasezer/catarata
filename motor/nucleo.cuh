// Kernels de geracao (1 token) do Catarata para RTX 3090 (sm_86). Codigo proprio.
// Pesos: 4 bits (grupo 64, escala fp16) ou 8 bits; ativacoes int8 com escala por 16 (X8), contas por DP4A.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
constexpr int H=2688, NEXP=128, TOP=6, UE=1856, US=3712, MI=4096, MC=6144, MP=10304, NH=64, ND=128, QKV=4608, VOC=131072;
constexpr int ATB=82;                 // blocos por cabeca KV na atencao
struct W { const void* q; const __half* s; };           // pesos de uma matriz (ou de 128 empilhadas)
struct X8 { int4* x; float* s; int* c; };               // ativacao int8: 16 valores, escala, -8*soma
struct Rota { int id[TOP]; float w[TOP]; };
struct Ctrl { int pos, token, passo, pad; int saida[4096]; };
#define GI __device__ __forceinline__
GI float wsum(float v){ for(int o=16;o;o>>=1) v+=__shfl_down_sync(0xffffffffu,v,o); return v; }
GI float silu(float x){ return x/(1.f+expf(-x)); }
GI void pack16(const float* v,int seg,X8 a){           // 16 floats -> int8 com escala propria
  float m=0; for(int i=0;i<16;i++) m=fmaxf(m,fabsf(v[i]));
  float s=m>0?m/127.f:1.f, r=1.f/s; int sum=0; uint32_t p[4]={0,0,0,0};
  for(int i=0;i<16;i++){ int q=__float2int_rn(v[i]*r); q=q>127?127:q<-127?-127:q; sum+=q; p[i>>2]|=(uint32_t(q)&255u)<<(8*(i&3)); }
  a.x[seg]=make_int4(p[0],p[1],p[2],p[3]); a.s[seg]=s; a.c[seg]=-8*sum; }
GI int dot16(uint2 w,int4 x,int c){ const uint32_t m=0x0f0f0f0fu;
  c=__dp4a(int(w.x&m),x.x,c); c=__dp4a(int((w.x>>4)&m),x.y,c); c=__dp4a(int(w.y&m),x.z,c); return __dp4a(int((w.y>>4)&m),x.w,c); }
GI int dot16(int4 w,int4 x,int){ int c=__dp4a(w.x,x.x,0); c=__dp4a(w.y,x.y,c); c=__dp4a(w.z,x.z,c); return __dp4a(w.w,x.w,c); }
template<int BITS> struct WT; template<> struct WT<4>{using T=uint2;}; template<> struct WT<8>{using T=int4;};
template<int BITS,int K> GI float linha(W w,uint64_t row,X8 a,int xb,int lane){   // produto de uma linha por um warp
  constexpr int S=K/16; using T=typename WT<BITS>::T;
  const T* q=(const T*)w.q+row*S; const __half* s=w.s+row*(K/64); float acc=0;
#pragma unroll
  for(int b=0;b<S;b+=32){ int j=b+lane; if(j<S){ int v=dot16(q[j],a.x[xb+j],a.c[xb+j]); acc=fmaf(float(v),__half2float(s[j>>2])*a.s[xb+j],acc); } }
  return wsum(acc); }
template<int BITS,int N,int K> __global__ __launch_bounds__(128) void k_gemv(W w,X8 a,float* out){
  int lane=threadIdx.x&31,row=blockIdx.x*4+(threadIdx.x>>5); if(row>=N) return;
  float r=linha<BITS,K>(w,row,a,0,lane); if(!lane) out[row]=r; }
// residual += saida da camada anterior; RMSNorm; empacota. MODO 0 nada, 1 um vetor, 2 seis especialistas + comum
template<int MODO,bool XN> __global__ __launch_bounds__(192) void k_norm(float* R,const float* D,const Rota* rt,const float* wn,X8 a,__half* xn){
  __shared__ float ss[6]; int seg=threadIdx.x; float v[16]; float s2=0;
  if(seg<H/16){ float w[TOP]; if(MODO==2) for(int j=0;j<TOP;j++) w[j]=rt->w[j];
#pragma unroll
    for(int q=0;q<4;q++){ int o=seg*16+q*4; float4 r=*(float4*)(R+o);
      if(MODO==1){ float4 d=*(const float4*)(D+o); r.x+=d.x;r.y+=d.y;r.z+=d.z;r.w+=d.w; }
      if(MODO==2){
#pragma unroll
        for(int j=0;j<TOP+1;j++){ float4 d=*(const float4*)(D+j*H+o); float c=j<TOP?w[j]:1.f; r.x+=c*d.x;r.y+=c*d.y;r.z+=c*d.z;r.w+=c*d.w; } }
      if(MODO) *(float4*)(R+o)=r; v[q*4]=r.x;v[q*4+1]=r.y;v[q*4+2]=r.z;v[q*4+3]=r.w; }
#pragma unroll
    for(int i=0;i<16;i++) s2+=v[i]*v[i]; }
  s2=wsum(s2); if(!(threadIdx.x&31)) ss[threadIdx.x>>5]=s2; __syncthreads();
  if(seg>=H/16) return;
  float t=0; for(int i=0;i<6;i++) t+=ss[i]; float inv=rsqrtf(t/H+1e-5f);
#pragma unroll
  for(int i=0;i<16;i++){ v[i]*=inv*wn[seg*16+i]; if(XN) xn[seg*16+i]=__float2half_rn(v[i]); }
  pack16(v,seg,a); }
// ---------- Mamba
__global__ __launch_bounds__(256) void k_mpre(const float* p,const float4* hi,float4* ho,const float4* cw,const float* cb,const float* dtb,const float* alog,float* xbc,float* dt,float* dec){
  int c=blockIdx.x*256+threadIdx.x;
  if(c<MC){ float n=p[MI+c]; float4 h=hi[c],w=cw[c]; ho[c]=make_float4(h.y,h.z,n,0.f);
    xbc[c]=silu(h.x*w.x+h.y*w.y+h.z*w.z+n*w.w+cb[c]); }
  else if(c<MC+NH){ int i=c-MC; float z=p[MI+MC+i]+dtb[i],d=fmaxf(z,0.f)+log1pf(expf(-fabsf(z))); dt[i]=d; dec[i]=expf(-d*expf(alog[i])); } }
__global__ __launch_bounds__(256) void k_ssm(const float4* Si,float4* So,const float* xbc,const float* dt,const float* dec,const float* D,float* y){
  int lane=threadIdx.x&31,ch=blockIdx.x*8+(threadIdx.x>>5),h=ch>>6,g=h>>3; float x=xbc[ch],e=dec[h],dx=dt[h]*x;
  float4 B=*(const float4*)(xbc+MI+g*ND+lane*4),C=*(const float4*)(xbc+MI+1024+g*ND+lane*4); int i=ch*32+lane; float4 s=Si[i];
  s.x=fmaf(e,s.x,dx*B.x); s.y=fmaf(e,s.y,dx*B.y); s.z=fmaf(e,s.z,dx*B.z); s.w=fmaf(e,s.w,dx*B.w); So[i]=s;
  float r=wsum(s.x*C.x+s.y*C.y+s.z*C.z+s.w*C.w); if(!lane) y[ch]=r+D[h]*x; }
__global__ __launch_bounds__(256) void k_gate(const float* p,const float* y,const float* wn,X8 a){   // 8 grupos de 512, um warp cada
  int seg=threadIdx.x; float v[16],s2=0;
#pragma unroll
  for(int i=0;i<16;i++){ v[i]=y[seg*16+i]*silu(p[seg*16+i]); s2+=v[i]*v[i]; }
  s2=wsum(s2); s2=__shfl_sync(0xffffffffu,s2,0); float inv=rsqrtf(s2/512.f+1e-5f);
#pragma unroll
  for(int i=0;i<16;i++) v[i]*=inv*wn[seg*16+i];
  pack16(v,seg,a); }
// ---------- especialistas
__global__ __launch_bounds__(128) void k_router(const __half* w,const __half* x,float* lg){
  int lane=threadIdx.x&31,row=blockIdx.x*4+(threadIdx.x>>5); float s=0;
#pragma unroll 7
  for(int j=lane*4;j<H;j+=128){ uint2 a=*(const uint2*)(w+row*H+j),b=*(const uint2*)(x+j); __half2 a0=*(__half2*)&a.x,a1=*(__half2*)&a.y,b0=*(__half2*)&b.x,b1=*(__half2*)&b.y;
    float2 f=__half22float2(a0),g=__half22float2(b0); s=fmaf(f.x,g.x,s); s=fmaf(f.y,g.y,s); f=__half22float2(a1); g=__half22float2(b1); s=fmaf(f.x,g.x,s); s=fmaf(f.y,g.y,s); }
  s=wsum(s); if(!lane) lg[row]=s; }
__global__ __launch_bounds__(32) void k_top6(const float* lg,const float* bias,Rota* rt){
  int l=threadIdx.x; float s[4],c[4]; for(int i=0;i<4;i++){ s[i]=1.f/(1.f+expf(-lg[l*4+i])); c[i]=s[i]+bias[l*4+i]; }
  float ws[TOP],tot=0; int id[TOP];
  for(int k=0;k<TOP;k++){ int b=0; for(int i=1;i<4;i++) if(c[i]>c[b]) b=i; float bc=c[b],bs=s[b]; int bi=l*4+b;
    for(int o=16;o;o>>=1){ float oc=__shfl_xor_sync(0xffffffffu,bc,o),os=__shfl_xor_sync(0xffffffffu,bs,o); int oi=__shfl_xor_sync(0xffffffffu,bi,o); if(oc>bc||(oc==bc&&oi<bi)){ bc=oc;bs=os;bi=oi; } }
    if(bi>>2==l) c[bi&3]=-1e30f; id[k]=bi; ws[k]=bs; tot+=bs; }
  if(!l) for(int k=0;k<TOP;k++){ rt->id[k]=id[k]; rt->w[k]=ws[k]/(tot+1e-20f)*2.5f; } }
template<int BS> __global__ __launch_bounds__(128) void k_up7(W e,W s,X8 a,const Rota* rt,float* u){   // 6 especialistas + comum num lancamento
  int lane=threadIdx.x&31,row=blockIdx.x*4+(threadIdx.x>>5); float r;
  if(row<TOP*UE){ int sl=row/UE; r=linha<4,H>(e,uint64_t(rt->id[sl])*UE+(row-sl*UE),a,0,lane); } else r=linha<BS,H>(s,row-TOP*UE,a,0,lane);
  if(!lane) u[row]=r; }
__global__ __launch_bounds__(232) void k_relu(const float* u,X8 a){ int seg=blockIdx.x*232+threadIdx.x; float v[16];
#pragma unroll
  for(int i=0;i<16;i++){ float t=fmaxf(u[seg*16+i],0.f); v[i]=t*t; } pack16(v,seg,a); }
template<int BS> __global__ __launch_bounds__(128) void k_down7(W e,W s,X8 a,const Rota* rt,float* d){
  int lane=threadIdx.x&31,b=blockIdx.x,sl=b/(H/4),row=(b-sl*(H/4))*4+(threadIdx.x>>5); float r;
  if(sl<TOP) r=linha<4,UE>(e,uint64_t(rt->id[sl])*H+row,a,sl*(UE/16),lane); else r=linha<BS,US>(s,row,a,TOP*(UE/16),lane);
  if(!lane) d[sl*H+row]=r; }
// ---------- atencao: KV int8, escala fp16 por 32; K[h][pos][128]
__global__ __launch_bounds__(16) void k_kv(const float* qkv,int8_t* K,__half* sK,int64_t cap,const Ctrl* ct){   // V fica em K + 2*cap*128
  int t=threadIdx.x,v=t>>3,h=(t>>2)&1,g=t&3; const float* f=qkv+MI+(v*2+h)*128+g*32; float m=0; for(int i=0;i<32;i++) m=fmaxf(m,fabsf(f[i]));
  __half hs=__float2half_ru(m>0?m/127.f:1.f); float r=1.f/__half2float(hs); int64_t p=(int64_t(v*2+h)*cap+ct->pos);
  for(int i=0;i<32;i++){ int q=__float2int_rn(f[i]*r); K[p*128+g*32+i]=int8_t(q>127?127:q<-127?-127:q); } sK[p*4+g]=hs; }
GI void mma(float* c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1)); }
GI uint32_t h2(float a,float b){ __half2 h=__floats2half2_rn(a,b); return *(uint32_t*)&h; }
GI float b8(uint32_t w,int i){ return float(int8_t(w>>(8*i))); }
__global__ __launch_bounds__(128) void k_att(const float* q,const int8_t* K,const __half* sK,int64_t cap,const Ctrl* ct,float* pm,float* pl,float* po){
  __shared__ float so[4][16][128]; __shared__ float sm[4][16],sl[4][16];
  int lane=threadIdx.x&31,wp=threadIdx.x>>5,h=blockIdx.y,r0=lane>>2,l4=lane&3; int n=ct->pos+1;
  const int8_t* V=K+2*cap*128; const __half* sV=sK+2*cap*4; K+=h*cap*128; V+=h*cap*128; sK+=h*cap*4; sV+=h*cap*4;
  uint32_t A[8][4]; constexpr float iv=0.08838834764831845f;
#pragma unroll
  for(int c=0;c<8;c++) for(int r=0;r<2;r++){ const float* f=q+(h*16+r0+8*r)*128+32*l4+4*c; A[c][r]=h2(f[0]*iv,f[1]*iv); A[c][r+2]=h2(f[2]*iv,f[3]*iv); }
  float O[16][4]; for(int t=0;t<16;t++) for(int i=0;i<4;i++) O[t][i]=0; float m[2]={-1e30f,-1e30f},l[2]={0,0};
  for(int t=blockIdx.x*4+wp;t*16<n;t+=ATB*4){ int64_t p0=int64_t(t)*16; float S[2][4];
#pragma unroll
    for(int u=0;u<2;u++){ int64_t p=p0+8*u+r0; for(int i=0;i<4;i++) S[u][i]=0;
      int4 k0=*(const int4*)(K+p*128+32*l4),k1=*(const int4*)(K+p*128+32*l4+16); float sc=__half2float(sK[p*4+l4]); uint32_t kw[8]={uint32_t(k0.x),uint32_t(k0.y),uint32_t(k0.z),uint32_t(k0.w),uint32_t(k1.x),uint32_t(k1.y),uint32_t(k1.z),uint32_t(k1.w)};
#pragma unroll
      for(int c=0;c<8;c++) mma(S[u],A[c][0],A[c][1],A[c][2],A[c][3],h2(b8(kw[c],0)*sc,b8(kw[c],1)*sc),h2(b8(kw[c],2)*sc,b8(kw[c],3)*sc)); }
    if(p0+16>n) for(int u=0;u<2;u++) for(int i=0;i<4;i++) if(p0+8*u+2*l4+(i&1)>=n) S[u][i]=-1e30f;
    float al[2],ps[2];
#pragma unroll
    for(int r=0;r<2;r++){ float x=fmaxf(fmaxf(S[0][2*r],S[0][2*r+1]),fmaxf(S[1][2*r],S[1][2*r+1])); x=fmaxf(x,__shfl_xor_sync(0xffffffffu,x,1)); x=fmaxf(x,__shfl_xor_sync(0xffffffffu,x,2));
      float nm=fmaxf(m[r],x); al[r]=expf(m[r]-nm); m[r]=nm; ps[r]=0; for(int u=0;u<2;u++) for(int i=0;i<2;i++){ S[u][2*r+i]=expf(S[u][2*r+i]-nm); ps[r]+=S[u][2*r+i]; }
      ps[r]+=__shfl_xor_sync(0xffffffffu,ps[r],1); ps[r]+=__shfl_xor_sync(0xffffffffu,ps[r],2); l[r]=l[r]*al[r]+ps[r]; }
    uint32_t a0=h2(S[0][0],S[0][1]),a1=h2(S[0][2],S[0][3]),a2=h2(S[1][0],S[1][1]),a3=h2(S[1][2],S[1][3]);
    int4 v[4]; float sv[4];
#pragma unroll
    for(int i=0;i<4;i++){ int64_t p=p0+2*l4+(i&1)+8*(i>>1); v[i]=*(const int4*)(V+p*128+16*r0); sv[i]=__half2float(sV[p*4+(r0>>1)]); }
#pragma unroll
    for(int c=0;c<16;c++){ uint32_t w[4];
#pragma unroll
      for(int i=0;i<4;i++) w[i]=uint32_t((c>>2)==0?v[i].x:(c>>2)==1?v[i].y:(c>>2)==2?v[i].z:v[i].w);
      O[c][0]*=al[0];O[c][1]*=al[0];O[c][2]*=al[1];O[c][3]*=al[1];
      mma(O[c],a0,a1,a2,a3,h2(b8(w[0],c&3)*sv[0],b8(w[1],c&3)*sv[1]),h2(b8(w[2],c&3)*sv[2],b8(w[3],c&3)*sv[3])); } }
  if(!l4){ sm[wp][r0]=m[0]; sm[wp][r0+8]=m[1]; sl[wp][r0]=l[0]; sl[wp][r0+8]=l[1]; }
#pragma unroll
  for(int c=0;c<16;c++) for(int i=0;i<4;i++) so[wp][r0+8*(i>>1)][16*(2*l4+(i&1))+c]=O[c][i];
  __syncthreads();
  int row=threadIdx.x>>3,s8=threadIdx.x&7; float M=-1e30f; for(int w=0;w<4;w++) M=fmaxf(M,sm[w][row]); float f[4],L=0; for(int w=0;w<4;w++){ f[w]=expf(sm[w][row]-M); L+=f[w]*sl[w][row]; }
  int b=h*ATB+blockIdx.x; if(!s8){ pm[b*16+row]=M; pl[b*16+row]=L; }
#pragma unroll
  for(int i=0;i<16;i+=4){ float4 z=make_float4(0,0,0,0); for(int w=0;w<4;w++){ float4 y=*(float4*)&so[w][row][s8*16+i]; z.x+=f[w]*y.x;z.y+=f[w]*y.y;z.z+=f[w]*y.z;z.w+=f[w]*y.w; } *(float4*)(po+(b*16+row)*128+s8*16+i)=z; } }
__global__ __launch_bounds__(32) void k_attred(const float* pm,const float* pl,const float* po,X8 a){   // junta os blocos e empacota 4096
  int seg=blockIdx.x*32+threadIdx.x,qh=seg>>3,h=qh>>4,row=qh&15,s8=seg&7; float M=-1e30f,L=0,v[16]; for(int i=0;i<16;i++) v[i]=0;
  for(int b=0;b<ATB;b++) M=fmaxf(M,pm[(h*ATB+b)*16+row]);
  for(int b=0;b<ATB;b++){ int j=(h*ATB+b)*16+row; float f=expf(pm[j]-M); L+=f*pl[j]; const float4* o=(const float4*)(po+j*128+s8*16);
#pragma unroll
    for(int i=0;i<4;i++){ float4 y=o[i]; v[4*i]+=f*y.x;v[4*i+1]+=f*y.y;v[4*i+2]+=f*y.z;v[4*i+3]+=f*y.w; } }
  for(int i=0;i<16;i++) v[i]/=L; pack16(v,seg,a); }
// ---------- entrada e saida
__global__ void k_embed(const uint16_t* E,const Ctrl* ct,float* R){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<H) R[i]=__uint_as_float(uint32_t(E[uint64_t(ct->token)*H+i])<<16); }
__global__ __launch_bounds__(256) void k_max1(const float* lg,float2* b){ int i=blockIdx.x*256+threadIdx.x; float m=-1e30f; int id=0; for(int k=0;k<4;k++) if(lg[i*4+k]>m){m=lg[i*4+k];id=i*4+k;}
  for(int o=16;o;o>>=1){ float om=__shfl_xor_sync(0xffffffffu,m,o); int oi=__shfl_xor_sync(0xffffffffu,id,o); if(om>m||(om==m&&oi<id)){m=om;id=oi;} }
  if(!(threadIdx.x&31)) b[i>>5]=make_float2(m,__int_as_float(id)); }
__global__ __launch_bounds__(256) void k_max2(const float2* b,Ctrl* ct){ __shared__ float2 s[8]; int i=threadIdx.x; float m=-1e30f; int id=0; for(int k=0;k<4;k++){ float2 t=b[i*4+k]; int ti=__float_as_int(t.y); if(t.x>m||(t.x==m&&ti<id)){m=t.x;id=ti;} }
  for(int o=16;o;o>>=1){ float om=__shfl_xor_sync(0xffffffffu,m,o); int oi=__shfl_xor_sync(0xffffffffu,id,o); if(om>m||(om==m&&oi<id)){m=om;id=oi;} }
  if(!(i&31)) s[i>>5]=make_float2(m,__int_as_float(id)); __syncthreads();
  if(!i){ for(int k=0;k<8;k++){ int ti=__float_as_int(s[k].y); if(s[k].x>m||(s[k].x==m&&ti<id)){m=s[k].x;id=ti;} } ct->token=id; ct->saida[ct->passo&4095]=id; ct->passo++; ct->pos++; } }
