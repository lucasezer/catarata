// Medidas de qualidade: roda o modelo ORIGINAL camada por camada (pesos em FP16) e compara as versoes compactadas com ele. Codigo proprio.
#pragma once
#include "leitura.cuh"
__global__ void k_bf2h(const uint16_t* a,__half* b,size_t n){ for(size_t i=size_t(blockIdx.x)*256+threadIdx.x;i<n;i+=size_t(gridDim.x)*256) b[i]=fh(__uint_as_float(uint32_t(a[i])<<16)); }
__global__ void k_bf2f(const uint16_t* a,float* b,size_t n){ for(size_t i=size_t(blockIdx.x)*256+threadIdx.x;i<n;i+=size_t(gridDim.x)*256) b[i]=__uint_as_float(uint32_t(a[i])<<16); }
__global__ void k_impD(const __half* X,const float* sx,int K,int n,float* acc){ int j=blockIdx.x*256+threadIdx.x; if(j>=K) return; float s=0; for(int t=0;t<n;t++){ float v=__half2float(X[size_t(t)*K+j])*(sx?sx[t]:1.f); s+=v*v; } acc[j]+=s; }
__global__ void k_impE(const __half* X,const float* sx,const int* id,const int* inv,const float* pw,int K,int n,float* acc,bool par){   // peso do especialista na mistura entra ao quadrado
  int i=blockIdx.y,j=blockIdx.x*256+threadIdx.x; if(j>=K||i>=n*TOP) return; int l=par?inv[i]:i/TOP; float v=__half2float(X[size_t(l)*K+j])*(sx?sx[l]:1.f)*pw[i]; atomicAdd(acc+size_t(id[i])*K+j,v*v); }
struct Med { float perda,perdaO,kl; int igual; };
__global__ __launch_bounds__(256) void k_med(const float* Q_,const float* O_,const int* alvo,Med* out,int n){ __shared__ float mx[2][256]; __shared__ int ix[2][256]; __shared__ double sm[2][256]; int t=blockIdx.x,i=threadIdx.x; if(t>=n) return; const float* L[2]={Q_+size_t(t)*VOC,O_?O_+size_t(t)*VOC:Q_+size_t(t)*VOC};
  for(int k=0;k<2;k++){ float m=-1e30f; int id=0; for(int j=i;j<VOC;j+=256) if(L[k][j]>m){ m=L[k][j]; id=j; } mx[k][i]=m; ix[k][i]=id; } __syncthreads();
  for(int s=128;s;s>>=1){ if(i<s) for(int k=0;k<2;k++) if(mx[k][i+s]>mx[k][i]||(mx[k][i+s]==mx[k][i]&&ix[k][i+s]<ix[k][i])){ mx[k][i]=mx[k][i+s]; ix[k][i]=ix[k][i+s]; } __syncthreads(); }
  float M[2]={mx[0][0],mx[1][0]}; for(int k=0;k<2;k++){ double s=0; for(int j=i;j<VOC;j+=256) s+=expf(L[k][j]-M[k]); sm[k][i]=s; } __syncthreads();
  for(int s=128;s;s>>=1){ if(i<s) for(int k=0;k<2;k++) sm[k][i]+=sm[k][i+s]; __syncthreads(); } float Z[2]={logf(float(sm[0][0])),logf(float(sm[1][0]))}; __syncthreads();
  double kl=0; for(int j=i;j<VOC;j+=256){ float a=L[1][j]-M[1]-Z[1],b=L[0][j]-M[0]-Z[0]; kl+=double(expf(a))*(a-b); } sm[0][i]=kl; __syncthreads(); for(int s=128;s;s>>=1){ if(i<s) sm[0][i]+=sm[0][i+s]; __syncthreads(); }
  if(!i){ int a=alvo[t]; out[t].perda=-(L[0][a]-M[0]-Z[0]); out[t].perdaO=-(L[1][a]-M[1]-Z[1]); out[t].kl=float(sm[0][0]); out[t].igual=ix[0][0]==ix[1][0]; } }
