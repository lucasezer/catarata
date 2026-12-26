// Leitura do prompt em blocos de ate TL tokens. Codigo proprio. Matrizes por nucleos tensoriais em FP16 (pesos abertos na hora), soma em FP32.
#pragma once
#include "nucleo.cuh"
#ifndef TAMLOTE
#define TAMLOTE 1024
#endif
#ifndef SEMCONTA
#define SEMCONTA 0
#endif
#ifndef TWE
#define TWE 2
#endif
constexpr int TL=TAMLOTE, NPAR=TL*TOP, JT=32*TWE, NJOB=NEXP+NPAR/JT;
struct Job { int e, ini, n; };
GI __half fh(float v){ return __float2half_rn(v); }
// inteiro pequeno -> FP16 sem conversao: 0x6400 e 1024 em FP16 e ali cada unidade e um bit; soma-se o codigo nos bits e tira-se o deslocamento
GI __half2 u2h(uint32_t b){ __half2 r; *(uint32_t*)&r=b; return r; }
GI __half2 abre4(uint32_t x,__half2 s){ return __hmul2(__hadd2(u2h((x&0xfu)|((x&0xf00u)<<8)|0x64006400u),u2h(0xe408e408u)),s); }          // bytes 0 e 1, metade baixa; -1032
GI __half2 abre8(uint32_t x,__half2 s){ x^=0x8080u; return __hmul2(__hadd2(u2h((x&0xffu)|((x&0xff00u)<<8)|0x64006400u),u2h(0xe480e480u)),s); }   // bytes 0 e 1 com sinal; -1152
// ---------- matriz x bloco de tokens. BITS 4/8 = casc1, 16 = FP16 puro. TW*32 tokens por bloco. ESP: 0 densa, 1 especialista lendo do token, 2 especialista lendo do par
template<int BITS,int TW,int ESP> __global__ __launch_bounds__(128*TW) void k_gemm(W w,int N,int K,const __half* X,const float* sx,float* Y,int n,const Job* jobs,const int* lista){
  __shared__ __align__(16) __half WT[128][64]; __shared__ __align__(16) __half XT[TW*32][64];
  int tid=threadIdx.x,lane=tid&31,wp=tid>>5,wr=wp&3,wt=wp>>2,r0=lane>>2,g4=lane&3,rb=(ESP?blockIdx.x:blockIdx.y)*128,t0=(ESP?blockIdx.y:blockIdx.x)*TW*32,nt=n-t0;   // denso: blocos vizinhos leem os mesmos pesos (cache)
  uint64_t base=0;
  if(ESP){ Job j=jobs[blockIdx.y]; if(!j.n) return; t0=j.ini; nt=j.n; base=uint64_t(j.e)*N; } nt=nt>TW*32?TW*32:nt; if(nt<=0) return;
  int row=tid&127,part=tid>>7,tok=tid>>2,seg=tid&3; uint64_t gr=base+rb+row; bool rv=rb+row<N,tv=tok<nt; const __half* xp=X; if(tv) xp=X+size_t(ESP==1?lista[t0+tok]:t0+tok)*K+seg*16;
  float acc[2][4][4]; for(int a=0;a<2;a++) for(int b=0;b<4;b++) for(int i=0;i<4;i++) acc[a][b][i]=0; int nb=(nt-wt*32+7)>>3; nb=nb<0?0:nb>4?4:nb;
  // o proximo pedaco e pedido a memoria antes das contas do atual: a espera fica escondida atras das contas
  constexpr int NW=(BITS==16?8:BITS==8?4:2)/TW; uint4 pw[NW],px[2]; const char* wb=(const char*)w.q+gr*(size_t(K)*BITS/8)+part*(BITS*8/TW); const uint4 z=make_uint4(0,0,0,0); __half ps; if(BITS!=16) ps=rv?w.s[gr*(K/64)]:fh(0.f);
#define PEDE(kg_) { const uint4* q_=(const uint4*)(wb+size_t(kg_)*BITS*8); for(int i_=0;i_<NW;i_++) pw[i_]=rv?q_[i_]:z; px[0]=tv?*(const uint4*)(xp+(kg_)*64):z; px[1]=tv?*(const uint4*)(xp+(kg_)*64+8):z; if(BITS!=16) ps=rv?w.s[gr*(K/64)+(kg_)]:fh(0.f); }
  PEDE(0)
  for(int kg=0;kg<K/64;kg++){
    if(BITS==16){ for(int i=0;i<NW;i++) *(uint4*)&WT[row][part*(64/TW)+i*8]=pw[i]; }
    else { __half2 s=__halves2half2(ps,ps);
#pragma unroll
      for(int i=0;i<NW;i++){ uint32_t r[4]={pw[i].x,pw[i].y,pw[i].z,pw[i].w}; constexpr int PW=128/BITS; uint32_t d[PW/2];   // 32 pesos (4 bits) ou 16 (8 bits) por carga
#pragma unroll
        for(int j=0;j<PW/2;j++){ __half2 h=BITS==4?abre4(r[j>>2]>>(((j&1)<<4)+((j&2)<<1)),s):abre8(r[j>>1]>>((j&1)<<4),s); d[j]=*(uint32_t*)&h; }
#pragma unroll
        for(int j=0;j<PW/8;j++) *(uint4*)&WT[row][part*(64/TW)+i*PW+j*8]=make_uint4(d[4*j],d[4*j+1],d[4*j+2],d[4*j+3]); } }
    *(uint4*)&XT[tok][seg*16]=px[0]; *(uint4*)&XT[tok][seg*16+8]=px[1]; if(kg+1<K/64) PEDE(kg+1)
    __syncthreads();
#pragma unroll
    for(int s=0;s<4;s++){ int kc=16*s+4*g4; uint2 A[2][2];
#pragma unroll
      for(int a=0;a<2;a++){ A[a][0]=*(uint2*)&WT[wr*32+a*16+r0][kc]; A[a][1]=*(uint2*)&WT[wr*32+a*16+r0+8][kc]; }
#pragma unroll
      for(int b=0;b<4;b++) if(b<nb){ uint2 B=*(uint2*)&XT[wt*32+b*8+r0][kc]; if(!SEMCONTA) mma(acc[0][b],A[0][0].x,A[0][1].x,A[0][0].y,A[0][1].y,B.x,B.y); if(!SEMCONTA) mma(acc[1][b],A[1][0].x,A[1][1].x,A[1][0].y,A[1][1].y,B.x,B.y); } }
    __syncthreads(); }
#pragma unroll
  for(int b=0;b<4;b++)
#pragma unroll
    for(int c=0;c<2;c++){ int t=wt*32+b*8+2*g4+c; if(t<nt){ float m=sx?sx[t0+t]:1.f; float* y=Y+size_t(t0+t)*N; for(int a=0;a<2;a++) for(int d=0;d<2;d++){ int r=rb+wr*32+a*16+r0+8*d; if(r<N) y[r]=acc[a][b][2*d+c]*m; } } } }
// ---------- residual e normas, um token por bloco de threads
__global__ void k_embL(const uint16_t* E,const int* ids,float* R,int n){ size_t i=size_t(blockIdx.x)*256+threadIdx.x; if(i<size_t(n)*H) R[i]=__uint_as_float(uint32_t(E[size_t(ids[i/H])*H+i%H])<<16); }
template<int MODO> __global__ __launch_bounds__(192) void k_normL(float* R_,const float* D_,const float* DP,const int* inv,const float* pw,const float* wn,__half* X_){
  __shared__ float ss[6]; int seg=threadIdx.x,t=blockIdx.x; float *R=R_+size_t(t)*H,v[16],s2=0; const float* D=D_+size_t(t)*H; __half* X=X_+size_t(t)*H;
  if(seg<H/16){
#pragma unroll
    for(int q=0;q<4;q++){ int o=seg*16+q*4; float4 r=*(float4*)(R+o); if(MODO){ float4 d=*(const float4*)(D+o); r.x+=d.x;r.y+=d.y;r.z+=d.z;r.w+=d.w; }
      if(MODO==2) for(int j=0;j<TOP;j++){ float c=pw[t*TOP+j]; float4 d=*(const float4*)(DP+size_t(inv[t*TOP+j])*H+o); r.x+=c*d.x;r.y+=c*d.y;r.z+=c*d.z;r.w+=c*d.w; }
      if(MODO) *(float4*)(R+o)=r; v[q*4]=r.x;v[q*4+1]=r.y;v[q*4+2]=r.z;v[q*4+3]=r.w; }
    for(int i=0;i<16;i++) s2+=v[i]*v[i]; }
  s2=wsum(s2); if(!(seg&31)) ss[seg>>5]=s2; __syncthreads(); if(seg>=H/16) return; float a=0; for(int i=0;i<6;i++) a+=ss[i]; float iv=rsqrtf(a/H+1e-5f);
#pragma unroll
  for(int i=0;i<16;i+=2) *(__half2*)(X+seg*16+i)=__floats2half2_rn(v[i]*iv*wn[seg*16+i],v[i+1]*iv*wn[seg*16+i+1]); }
template<int K> __global__ __launch_bounds__(256) void k_reluL(const float* U,__half* X,float* sx,int n){   // relu ao quadrado, dividido pelo maior do vetor para caber em FP16
  __shared__ float mm[8]; int t=blockIdx.x,seg=threadIdx.x; if(t>=n) return; float v[16],m=0; const float* u=U+size_t(t)*K; if(seg<K/16) for(int i=0;i<16;i++){ float a=fmaxf(u[seg*16+i],0.f); v[i]=a*a; m=fmaxf(m,v[i]); }
  for(int o=16;o;o>>=1) m=fmaxf(m,__shfl_down_sync(0xffffffffu,m,o)); if(!(seg&31)) mm[seg>>5]=m; __syncthreads(); m=0; for(int i=0;i<8;i++) m=fmaxf(m,mm[i]); if(!(m>0)) m=1; if(!seg) sx[t]=m; float r=1.f/m;
  if(seg<K/16) for(int i=0;i<16;i+=2) *(__half2*)(X+size_t(t)*K+seg*16+i)=__floats2half2_rn(v[i]*r,v[i+1]*r); }
// ---------- escolha dos especialistas e agrupamento por especialista
__global__ __launch_bounds__(256) void k_topL(const float* lg_,const float* bias,int* id_,float* pw,int* cnt,int* pos,int n){
  int l=threadIdx.x&31,t=blockIdx.x*8+(threadIdx.x>>5); if(t>=n) return; const float* lg=lg_+t*NEXP; float s[4],c[4]; for(int i=0;i<4;i++){ s[i]=1.f/(1.f+expf(-lg[l*4+i])); c[i]=s[i]+bias[l*4+i]; }
  float ws[TOP],tot=0; int id[TOP];
  for(int k=0;k<TOP;k++){ int b=0; for(int i=1;i<4;i++) if(c[i]>c[b]) b=i; float bc=c[b],bs=s[b]; int bi=l*4+b;
    for(int o=16;o;o>>=1){ float oc=__shfl_xor_sync(0xffffffffu,bc,o),os=__shfl_xor_sync(0xffffffffu,bs,o); int oi=__shfl_xor_sync(0xffffffffu,bi,o); if(oc>bc||(oc==bc&&oi<bi)){ bc=oc;bs=os;bi=oi; } }
    if(bi>>2==l) c[bi&3]=-1e30f; id[k]=bi; ws[k]=bs; tot+=bs; }
  if(l<TOP){ int e=id[l]; id_[t*TOP+l]=e; pw[t*TOP+l]=ws[l]/(tot+1e-20f)*2.5f; pos[t*TOP+l]=atomicAdd(cnt+e,1); } }
__global__ __launch_bounds__(128) void k_jobs(int* cnt,int* ini,Job* jobs){ __shared__ int c[128]; int i=threadIdx.x; c[i]=cnt[i]; __syncthreads(); cnt[i]=0; if(i) return;
  int a=0,j=0; for(int e=0;e<128;e++){ ini[e]=a; int m=c[e]; for(int k=0;k<m;k+=JT) jobs[j++]={e,a+k,m-k<JT?m-k:JT}; a+=m; } for(;j<NJOB;j++) jobs[j].n=0; }
__global__ void k_lista(const int* id,const int* pos,const int* ini,int* inv,int* lista,int n){ int i=blockIdx.x*256+threadIdx.x; if(i<n*TOP){ int p=ini[id[i]]+pos[i]; inv[i]=p; lista[p]=i/TOP; } }
// ---------- Mamba
__global__ __launch_bounds__(256) void k_mpreL(const float* P,const float4* hist,const float4* cw,const float* cb,float* xbc,int n){ size_t i=size_t(blockIdx.x)*256+threadIdx.x; if(i>=size_t(n)*MC) return; int t=i/MC,c=i%MC; float4 h=hist[c],w=cw[c];
  auto u=[&](int k)->float{ return k>=0?P[size_t(k)*MP+MI+c]:k==-1?h.z:k==-2?h.y:h.x; }; xbc[i]=silu(u(t-3)*w.x+u(t-2)*w.y+u(t-1)*w.z+u(t)*w.w+cb[c]); }
__global__ void k_histL(const float* P,float4* hist,int n){ int c=blockIdx.x*256+threadIdx.x; if(c>=MC) return; float4 h=hist[c]; auto u=[&](int k)->float{ return k>=0?P[size_t(k)*MP+MI+c]:k==-1?h.z:k==-2?h.y:h.x; }; hist[c]=make_float4(u(n-3),u(n-2),u(n-1),0.f); }
__global__ void k_dtL(const float* P,const float* dtb,const float* alog,float* dt,float* dec,int n){ int i=blockIdx.x*256+threadIdx.x; if(i>=n*NH) return; int t=i/NH,h=i%NH; float z=P[size_t(t)*MP+MI+MC+h]+dtb[h],d=fmaxf(z,0.f)+log1pf(expf(-fabsf(z))); dt[i]=d; dec[i]=expf(-d*expf(alog[h])); }
__global__ __launch_bounds__(256) void k_ssmL(float4* S,const float* xbc,const float* dt,const float* dec,const float* D,float* y,int n){   // 8 canais da mesma cabeca, um warp cada
  constexpr int J=16; __shared__ __align__(16) float4 BC[2*J][32]; __shared__ float ps[8][32][J],xs[8][J],ds[J],es[J]; int tid=threadIdx.x,lane=tid&31,wp=tid>>5,h=blockIdx.x>>3,g=h>>3,ch=h*64+(blockIdx.x&7)*8+wp; float4 s=S[ch*32+lane]; float Dh=D[h];
  for(int t0=0;t0<n;t0+=J){
#pragma unroll
    for(int j=0;j<4;j++){ int q=tid*4+j,r=q>>5,t=t0+(r&(J-1)); if(t<n) BC[r][q&31]=*(const float4*)(xbc+size_t(t)*MC+MI+(r>=J?1024:0)+g*ND+(q&31)*4); }
    if(lane<J&&t0+lane<n){ xs[wp][lane]=xbc[size_t(t0+lane)*MC+ch]; if(!wp){ ds[lane]=dt[(t0+lane)*NH+h]; es[lane]=dec[(t0+lane)*NH+h]; } } __syncthreads(); int m=n-t0<J?n-t0:J;
    for(int j=0;j<m;j++){ float e=es[j],dx=ds[j]*xs[wp][j]; float4 B=BC[j][lane],C=BC[J+j][lane]; s.x=fmaf(e,s.x,dx*B.x); s.y=fmaf(e,s.y,dx*B.y); s.z=fmaf(e,s.z,dx*B.z); s.w=fmaf(e,s.w,dx*B.w); ps[wp][lane][j]=s.x*C.x+s.y*C.y+s.z*C.z+s.w*C.w; }
    __syncwarp(); int j=lane&(J-1); float v=0;
#pragma unroll
    for(int i=0;i<16;i++) v+=ps[wp][(lane&16)+i][j]; v+=__shfl_xor_sync(0xffffffffu,v,16); if(lane<m) y[size_t(t0+lane)*MI+ch]=v+Dh*xs[wp][lane]; __syncthreads(); }
  S[ch*32+lane]=s; }
__global__ __launch_bounds__(256) void k_gateL(const float* P,const float* Y,const float* wn,__half* X){ int seg=threadIdx.x,t=blockIdx.x; const float *p=P+size_t(t)*MP,*y=Y+size_t(t)*MI; float v[16],s2=0; for(int i=0;i<16;i++){ v[i]=y[seg*16+i]*silu(p[seg*16+i]); s2+=v[i]*v[i]; }
  s2=wsum(s2); s2=__shfl_sync(0xffffffffu,s2,0); float iv=rsqrtf(s2/512.f+1e-5f); for(int i=0;i<16;i+=2) *(__half2*)(X+size_t(t)*MI+seg*16+i)=__floats2half2_rn(v[i]*iv*wn[seg*16+i],v[i+1]*iv*wn[seg*16+i+1]); }
// ---------- atencao
__global__ __launch_bounds__(128) void k_kvL(const float* QK,int8_t* K,__half* sK,int64_t cap,int p0,int n){ int t=blockIdx.x*8+(threadIdx.x>>4),i=threadIdx.x&15,v=i>>3,h=(i>>2)&1,g=i&3; if(t>=n) return; const float* f=QK+size_t(t)*QKV+MI+(v*2+h)*128+g*32; float m=0; for(int j=0;j<32;j++) m=fmaxf(m,fabsf(f[j]));
  __half hs=__float2half_ru(m>0?m/127.f:1.f); float r=1.f/__half2float(hs); int64_t p=int64_t(v*2+h)*cap+p0+t; for(int j=0;j<32;j++){ int q=__float2int_rn(f[j]*r); K[p*128+g*32+j]=int8_t(q>127?127:q<-127?-127:q); } sK[p*4+g]=hs; }
__global__ __launch_bounds__(128) void k_attL(const float* QK,const int8_t* K,const __half* sK,int64_t cap,int p0,int n,__half* X){   // 64 tokens de uma cabeca por bloco; 64 posicoes por vez
  __shared__ __align__(16) __half Ks[64][128]; __shared__ __align__(16) __half Vs[128][64]; int tid=threadIdx.x,lane=tid&31,wp=tid>>5,r0=lane>>2,g4=lane&3,hh=blockIdx.y,kh=hh>>4,tb=blockIdx.x*64,tq=tb+wp*16+r0; if(tb>=n) return; int fim=p0+(tb+64<n?tb+64:n);
  const int8_t* V=K+(2+kh)*cap*128; const __half* sV=sK+(2+kh)*cap*4; K+=kh*cap*128; sK+=kh*cap*4; constexpr float iv=0.08838834764831845f; uint32_t A[8][4];
#pragma unroll
  for(int c=0;c<8;c++)
#pragma unroll
    for(int r=0;r<2;r++){ int t=tq+8*r; float4 f=t<n?*(const float4*)(QK+size_t(t)*QKV+hh*128+16*c+4*g4):make_float4(0,0,0,0); A[c][r]=h2(f.x*iv,f.y*iv); A[c][r+2]=h2(f.z*iv,f.w*iv); }
  float O[16][4]; for(int c=0;c<16;c++) for(int i=0;i<4;i++) O[c][i]=0; float m[2]={-1e30f,-1e30f},l[2]={0,0};
  for(int p=0;p<fim;p+=64){ int pp=p+(tid>>1),pt=tid&1,po=tid>>1;
    if(pp<fim){
#pragma unroll
      for(int j=0;j<4;j++){ int d=pt*64+j*16; int4 k=*(const int4*)(K+int64_t(pp)*128+d),v=*(const int4*)(V+int64_t(pp)*128+d); __half ha=sK[int64_t(pp)*4+(d>>5)],hb=sV[int64_t(pp)*4+(d>>5)]; __half2 a=__halves2half2(ha,ha),b=__halves2half2(hb,hb);
#pragma unroll
        for(int i=0;i<16;i+=2){ uint32_t x=i<4?k.x:i<8?k.y:i<12?k.z:k.w,y=i<4?v.x:i<8?v.y:i<12?v.z:v.w; *(__half2*)&Ks[po][d+i]=abre8(x>>((i&2)<<3),a); __half2 vv=abre8(y>>((i&2)<<3),b); Vs[d+i][po]=__low2half(vv); Vs[d+i+1][po]=__high2half(vv); } } }
    else for(int j=0;j<64;j++){ Ks[po][pt*64+j]=fh(0.f); Vs[pt*64+j][po]=fh(0.f); }
    __syncthreads(); float S[8][4];
#pragma unroll
    for(int u=0;u<8;u++){ for(int i=0;i<4;i++) S[u][i]=0;
#pragma unroll
      for(int c=0;c<8;c++){ uint2 B=*(uint2*)&Ks[8*u+r0][16*c+4*g4]; mma(S[u],A[c][0],A[c][1],A[c][2],A[c][3],B.x,B.y); } }
    if(p+64>p0) for(int u=0;u<8;u++) for(int i=0;i<4;i++) if(p+8*u+2*g4+(i&1)>p0+tq+8*(i>>1)) S[u][i]=-1e30f;
    float al[2];
#pragma unroll
    for(int r=0;r<2;r++){ float x=-1e30f,s=0; for(int u=0;u<8;u++) x=fmaxf(x,fmaxf(S[u][2*r],S[u][2*r+1])); x=fmaxf(x,__shfl_xor_sync(0xffffffffu,x,1)); x=fmaxf(x,__shfl_xor_sync(0xffffffffu,x,2));
      float nm=fmaxf(m[r],x); al[r]=expf(m[r]-nm); m[r]=nm; for(int u=0;u<8;u++) for(int i=0;i<2;i++){ S[u][2*r+i]=expf(S[u][2*r+i]-nm); s+=S[u][2*r+i]; } s+=__shfl_xor_sync(0xffffffffu,s,1); s+=__shfl_xor_sync(0xffffffffu,s,2); l[r]=l[r]*al[r]+s; }
    uint32_t Pk[4][4];
#pragma unroll
    for(int w=0;w<4;w++){ Pk[w][0]=h2(S[2*w][0],S[2*w][1]); Pk[w][1]=h2(S[2*w][2],S[2*w][3]); Pk[w][2]=h2(S[2*w+1][0],S[2*w+1][1]); Pk[w][3]=h2(S[2*w+1][2],S[2*w+1][3]); }
#pragma unroll
    for(int c=0;c<16;c++){ O[c][0]*=al[0];O[c][1]*=al[0];O[c][2]*=al[1];O[c][3]*=al[1];
#pragma unroll
      for(int w=0;w<4;w++) mma(O[c],Pk[w][0],Pk[w][1],Pk[w][2],Pk[w][3],*(uint32_t*)&Vs[8*c+r0][16*w+2*g4],*(uint32_t*)&Vs[8*c+r0][16*w+8+2*g4]); }
    __syncthreads(); }
#pragma unroll
  for(int r=0;r<2;r++){ int t=tq+8*r; if(t<n){ float q=1.f/l[r]; __half* x=X+size_t(t)*MI+hh*128; for(int c=0;c<16;c++) *(__half2*)(x+8*c+2*g4)=__floats2half2_rn(O[c][2*r]*q,O[c][2*r+1]*q); } } }
