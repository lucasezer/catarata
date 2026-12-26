// Quantizador casc1: executa um plano (texto) gerado por plano.py. Uma thread da GPU por grupo de 64 pesos.
// Linhas do plano:
//   Q bits N K dtype fonte off imp|- impoff nsaidas (q qoff s soff)*
//   C dtype_in dtype_out n fonte off nsaidas (arq off)*
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>
#include <chrono>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define CK(x) do{ cudaError_t e_=(x); if(e_){ fprintf(stderr,"CUDA %s na linha %d\n",cudaGetErrorString(e_),__LINE__); exit(2);} }while(0)
#define HD __host__ __device__
constexpr int G=64;                 // pesos por grupo
constexpr int NCAND=256;            // escalas testadas por polaridade
constexpr float FMIN=0.30f, FMAX=1.20f;

__device__ __forceinline__ float f16(float s){   // a escala como sera gravada; nunca zero
  float r=__half2float(__float2half_rn(s));
  return r!=0.f?r:copysignf(5.9604645e-8f,s);
}
__device__ __forceinline__ float erro(const float* w,const float* m,float s,int lo,int hi){
  const float r=1.f/s; float e=0.f;
#pragma unroll 8
  for(int j=0;j<G;j++){ float q=fminf(fmaxf(rintf(w[j]*r),(float)lo),(float)hi); float d=fmaf(-q,s,w[j]); e=fmaf(m[j]*d,d,e); }
  return e;
}
__global__ void k_quant(const float* W,const float* imp,int K,int ngr,int bits,uint8_t* Q,__half* S){
  int g=blockIdx.x*blockDim.x+threadIdx.x; if(g>=ngr) return;
  const int lo=bits==4?-8:-127, hi=bits==4?7:127;
  float w[G],m[G]; float amax=0.f,pos=0.f,neg=0.f;
  const float* wg=W+(size_t)g*G; const int col=(g%(K/G))*G;
  for(int j=0;j<G;j++){ w[j]=wg[j]; pos=fmaxf(pos,w[j]); neg=fmaxf(neg,-w[j]); }
  amax=fmaxf(pos,neg);
  float soma=0.f; for(int j=0;j<G;j++){ m[j]=imp?imp[col+j]:1.f; soma+=m[j]; }
  if(imp && soma>0.f){ float inv=G/soma; for(int j=0;j<G;j++) m[j]=m[j]*inv+1e-6f; }   // media 1 no grupo
  else if(imp){ for(int j=0;j<G;j++) m[j]=1.f; }
  float best=3.4e38f, bs=1.f;
  if(amax>0.f){
    // duas melhores escalas de cada polaridade, para refinar
    float se[4]={3.4e38f,3.4e38f,3.4e38f,3.4e38f}, ss[4]={1,1,-1,-1};
    const int npol=bits==4?2:1;
    for(int p=0;p<npol;p++){
      const float sg=p?-1.f:1.f;
      const float a=p?neg:pos, b=p?pos:neg;                 // a: lado dos codigos positivos
      const float ref=fmaxf(a/(float)hi, b/(float)(-lo));
      const float passo=(FMAX-FMIN)/(NCAND-1);
      const int extra=3;
      for(int c=0;c<NCAND+extra;c++){
        float s;
        if(c<NCAND) s=ref*(FMIN+passo*c);
        else if(bits==4) s=amax/(c==NCAND?7.f:c==NCAND+1?7.5f:8.f);      // min/max simples
        else s=c==NCAND?amax/127.f:ref;
        s=f16(sg*s);
        float e=erro(w,m,s,lo,hi);
        int k=2*p;
        if(e<se[k]){ if(s!=ss[k]){ se[k+1]=se[k]; ss[k+1]=ss[k]; } se[k]=e; ss[k]=s; }
        else if(e<se[k+1] && s!=ss[k]){ se[k+1]=e; ss[k+1]=s; }
      }
    }
    for(int t=0;t<2*npol;t++){
      if(se[t]<best){ best=se[t]; bs=ss[t]; }
      float s=ss[t];
      for(int it=0;it<10;it++){                              // minimos quadrados alternados
        const float r=1.f/s; float num=0.f,den=0.f;
        for(int j=0;j<G;j++){ float q=fminf(fmaxf(rintf(w[j]*r),(float)lo),(float)hi); num=fmaf(m[j]*w[j],q,num); den=fmaf(m[j]*q,q,den); }
        if(!(den>0.f)) break;
        float n=f16(num/den); if(n==s) break;
        s=n; float e=erro(w,m,s,lo,hi); if(e<best){ best=e; bs=s; }
      }
    }
    // vizinhos em F16 da melhor escala
    const unsigned short h=__half_as_ushort(__float2half_rn(bs));
    for(int d=-3;d<=3;d++){ if(!d) continue; int v=(int)h+d; if((v&0x7fff)==0 || (v&0x7fff)>=0x7c00 || (v&0x8000)!=(h&0x8000)) continue;
      float s=__half2float(__ushort_as_half((unsigned short)v)); float e=erro(w,m,s,lo,hi); if(e<best){ best=e; bs=s; } }
  }
  S[g]=__float2half_rn(bs);
  const float r=1.f/bs; int c[G];
  for(int j=0;j<G;j++) c[j]=amax>0.f?(int)fminf(fmaxf(rintf(w[j]*r),(float)lo),(float)hi):0;
  if(bits==8){ int8_t* o=(int8_t*)Q+(size_t)g*G; for(int j=0;j<G;j++) o[j]=(int8_t)c[j]; }
  else{ uint8_t* o=Q+(size_t)g*(G/2);
    for(int b=0;b<G/16;b++){ uint8_t by[8]={0,0,0,0,0,0,0,0};
      for(int t=0;t<16;t++){ int i=(t>>3)*4+(t&3); uint8_t n=(uint8_t)(c[b*16+t]+8); by[i]|=(t&4)?(n<<4):n; }
      for(int i=0;i<8;i++) o[b*8+i]=by[i]; } }
}

static std::map<std::string,FILE*> IN,OUT;
static FILE* abre(std::map<std::string,FILE*>& m,const std::string& p,const char* modo){
  auto it=m.find(p); if(it!=m.end()) return it->second;
  FILE* f=fopen(p.c_str(),modo); if(!f){ fprintf(stderr,"nao abri %s\n",p.c_str()); exit(2); }
  setvbuf(f,nullptr,_IOFBF,1<<22); m[p]=f; return f; }
static void le(const std::string& p,uint64_t off,void* d,size_t n){ FILE* f=abre(IN,p,"rb");
  if(_fseeki64(f,off,SEEK_SET) || fread(d,1,n,f)!=n){ fprintf(stderr,"leitura curta %s\n",p.c_str()); exit(2); } }
static void grava(const std::string& p,uint64_t off,const void* d,size_t n){ FILE* f=abre(OUT,p,"r+b");
  if(_fseeki64(f,off,SEEK_SET) || fwrite(d,1,n,f)!=n){ fprintf(stderr,"falha ao gravar %s\n",p.c_str()); exit(2); } }
static size_t tam(const std::string& t){ return t=="F32"?4:2; }
static float bf(uint16_t v){ uint32_t u=(uint32_t)v<<16; float f; memcpy(&f,&u,4); return f; }
static void para_f32(const std::string& t,const void* src,float* d,size_t n){
  if(t=="F32") memcpy(d,src,n*4);
  else if(t=="BF16"){ const uint16_t* s=(const uint16_t*)src; for(size_t i=0;i<n;i++) d[i]=bf(s[i]); }
  else { fprintf(stderr,"tipo %s\n",t.c_str()); exit(2); } }

int main(int ac,char** av){
  std::ifstream plano(av[1]); if(!plano){ fprintf(stderr,"sem plano\n"); return 2; }
  const size_t CH=size_t(1)<<23;   // pesos por disparo (8M)
  float *dW,*dI; uint8_t* dQ; __half* dS;
  CK(cudaMalloc(&dW,CH*4)); CK(cudaMalloc(&dI,65536*4)); CK(cudaMalloc(&dQ,CH)); CK(cudaMalloc(&dS,CH/G*2));
  std::vector<uint8_t> bruto,hq; std::vector<float> hw,hi; std::vector<__half> hs;
  std::string lin; size_t nl=0; double pesos=0,tg=0; auto t0=std::chrono::steady_clock::now();
  while(std::getline(plano,lin)){
    if(lin.empty()) continue; std::istringstream is(lin); std::string op; is>>op;
    if(op=="Q"){
      int bits,K,nout; size_t N; std::string t,src,imp; uint64_t off,ioff; is>>bits>>N>>K>>t>>src>>off>>imp>>ioff>>nout;
      std::vector<std::string> qp(nout),sp(nout); std::vector<uint64_t> qo(nout),so(nout);
      for(int i=0;i<nout;i++) is>>qp[i]>>qo[i]>>sp[i]>>so[i];
      const bool temimp=imp!="-";
      if(temimp){ hi.resize(K); le(imp,ioff,hi.data(),size_t(K)*4); CK(cudaMemcpy(dI,hi.data(),size_t(K)*4,cudaMemcpyHostToDevice)); }
      const size_t linhas_ch=CH/K;
      for(size_t r0=0;r0<N;r0+=linhas_ch){
        size_t nr=N-r0<linhas_ch?N-r0:linhas_ch, ne=nr*K; int ngr=int(ne/G);
        bruto.resize(ne*tam(t)); hw.resize(ne); le(src,off+r0*K*tam(t),bruto.data(),bruto.size()); para_f32(t,bruto.data(),hw.data(),ne);
        auto a=std::chrono::steady_clock::now();
        CK(cudaMemcpy(dW,hw.data(),ne*4,cudaMemcpyHostToDevice));
        k_quant<<<(ngr+255)/256,256>>>(dW,temimp?dI:nullptr,K,ngr,bits,dQ,dS); CK(cudaGetLastError());
        hq.resize(ne*bits/8); hs.resize(ngr);
        CK(cudaMemcpy(hq.data(),dQ,hq.size(),cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs.data(),dS,size_t(ngr)*2,cudaMemcpyDeviceToHost));
        tg+=std::chrono::duration<double>(std::chrono::steady_clock::now()-a).count();
        for(int i=0;i<nout;i++){ grava(qp[i],qo[i]+r0*K*bits/8,hq.data(),hq.size()); grava(sp[i],so[i]+r0*(K/G)*2,hs.data(),size_t(ngr)*2); }
        pesos+=double(ne);
      }
    } else if(op=="C"){
      std::string ti,to,src; size_t n; uint64_t off; int nout; is>>ti>>to>>n>>src>>off>>nout;
      std::vector<std::string> p(nout); std::vector<uint64_t> po(nout); for(int i=0;i<nout;i++) is>>p[i]>>po[i];
      bruto.resize(n*tam(ti)); le(src,off,bruto.data(),bruto.size()); std::vector<uint8_t> sai;
      if(ti==to) sai=bruto;
      else { hw.resize(n); para_f32(ti,bruto.data(),hw.data(),n);
        if(to=="F32"){ sai.resize(n*4); memcpy(sai.data(),hw.data(),n*4); }
        else if(to=="F16"){ sai.resize(n*2); uint16_t* d=(uint16_t*)sai.data(); for(size_t i=0;i<n;i++) d[i]=__half_as_ushort(__float2half_rn(hw[i])); }
        else { fprintf(stderr,"conversao %s->%s\n",ti.c_str(),to.c_str()); return 2; } }
      for(int i=0;i<nout;i++) grava(p[i],po[i],sai.data(),sai.size());
    } else { fprintf(stderr,"linha ruim: %s\n",lin.c_str()); return 2; }
    if(!is){ fprintf(stderr,"linha incompleta %zu\n",nl); return 2; }
    if(++nl%500==0){ printf("%zu linhas, %.2f G pesos, %.0f s\n",nl,pesos/1e9,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()); fflush(stdout); }
  }
  for(auto& f:OUT) if(fclose(f.second)){ fprintf(stderr,"falha ao fechar\n"); return 2; }
  printf("FIM: %zu linhas, %.3f G pesos quantizados, %.1f s no total (%.1f s em GPU+copias)\n",nl,pesos/1e9,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(),tg);
  return 0; }
