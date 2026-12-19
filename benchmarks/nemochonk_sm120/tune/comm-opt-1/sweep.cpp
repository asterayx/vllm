#include <cuda_runtime.h>
#include <nccl.h>
#include <nvtx3/nvToolsExt.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <sched.h>
#include <sys/wait.h>
#include <cstring>
#define C(call) do{auto rc=(call); if(rc){fprintf(stderr,"%s %s\n",#call,cudaGetErrorString(rc));exit(2);}}while(0)
#define N(call) do{auto rc=(call); if(rc){fprintf(stderr,"%s %s\n",#call,ncclGetErrorString(rc));exit(3);}}while(0)
void job(int r,int n,int dev,ncclUniqueId uid){
 cpu_set_t aff; CPU_ZERO(&aff);for(int i=0;i<128;i++)if((i/32)%2==dev/4) CPU_SET(i,&aff);
 if(sched_setaffinity(0,sizeof(aff),&aff)) exit(4);
 C(cudaSetDevice(dev)); cudaStream_t s; C(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
 ncclComm_t comm; N(ncclCommInitRank(&comm,n,uid,r));
 void *a,*b; size_t bytes=32*1024*1024; C(cudaMalloc(&a,bytes));C(cudaMalloc(&b,bytes));unsigned short* init=new unsigned short[bytes/2];
 for(size_t i=0;i<bytes/2;i++)init[i]=0x3f80;
 C(cudaMemcpy(a,init,bytes,cudaMemcpyHostToDevice));delete[] init;
 cudaEvent_t st,en;C(cudaEventCreate(&st));C(cudaEventCreate(&en));
 int shapes[]={4,32,2048,1,8,512,-1,-8,-32,4004,4032,6048};
 for(int rows:shapes){
   int m=rows<0?-rows*65536:(rows>=4000?(rows-4000)*1536:rows*5632);int reps=m<200000?48:8;
   auto ar=[&](){ if(rows<0){N(ncclAllGather(a,b,m,ncclBfloat16,comm,s));return;} N(ncclAllReduce(a,b,m,ncclBfloat16,ncclSum,comm,s)); };
   for(int j=0;j<8;j++)ar();C(cudaStreamSynchronize(s));
   cudaGraph_t g;cudaGraphExec_t e;
   C(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));for(int j=0;j<reps;j++)ar();C(cudaStreamEndCapture(s,&g));
   C(cudaGraphInstantiate(&e,g,0));C(cudaGraphLaunch(e,s));C(cudaStreamSynchronize(s));
   char label[80];snprintf(label,80,"ar%d_rows%d",n,rows);nvtxRangePushA(label);
   for(int j=0;j<9;j++){
     C(cudaGraphLaunch(e,s)); C(cudaEventRecord(st,s));C(cudaGraphLaunch(e,s));C(cudaEventRecord(en,s));C(cudaEventSynchronize(en));
     float dt;C(cudaEventElapsedTime(&dt,st,en));printf("AR %d %d %d %d %.4f\n",r,dev,rows,j,dt*1000/reps);
   }
   unsigned short res[2];
   C(cudaMemcpy(res,b,2,cudaMemcpyDeviceToHost));C(cudaMemcpy(res+1,(unsigned short*)b+(rows<0?m*n:m)-1,2,cudaMemcpyDeviceToHost));
   if(res[0]!=(rows<0?0x3f80:0x4100)||res[1]!=res[0]){fprintf(stderr,"bad sum");exit(17);}
   nvtxRangePop();fflush(stdout);
   C(cudaGraphExecDestroy(e));C(cudaGraphDestroy(g));
 }
 N(ncclCommDestroy(comm));
}
int main(int argc,char**argv){
 int n=strlen(argv[1]);ncclUniqueId uid; if(argc>2){if(read(0,&uid,sizeof(uid))!=sizeof(uid))return 6;int rank=atoi(argv[2]);job(rank,n,argv[1][rank]-48,uid);return 0;} N(ncclGetUniqueId(&uid));
 for(int r=0;r<n;r++){int fd[2];if(pipe(fd))return 7;if(write(fd[1],&uid,sizeof(uid))!=sizeof(uid)) return 10;close(fd[1]);int pid=fork(); if(!pid){dup2(fd[0],0);char arg[16];sprintf(arg,"%d",r);execl(argv[0],argv[0],argv[1],arg,NULL);_exit(8);}close(fd[0]); if(pid<0) return 5;}
 int ret=0,status;while(wait(&status)>0)ret|=status;return !!ret;
}
