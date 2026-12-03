#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

struct Tile {int expert,low,high,pad;};
extern "C" void stock(const char*,const char*,const int*,const int*,const Tile*,float*,float);
extern "C" void four_warps(const char*,const char*,const int*,const int*,const Tile*,float*,float);
static void ck(cudaError_t err) { if(err!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(err));exit(2);} }
template<class T> static T* alloc(size_t bytes){void *p;ck(cudaMalloc(&p,bytes));return (T*)p;}
constexpr size_t row=4096/256*144, half=1024*row, count=288, outbytes=64*1024*4;
static void weights(int fd,long long offset,int side,int expert,char *to) {
    if(pread(fd,to,half,offset+(2LL*expert+side)*half)!=(ssize_t)half){perror("weights");exit(2);}
}
int main(int argc,char **argv){
    if(argc!=3) return 2;
    int rank=atoi(argv[1]); const std::string dir=argv[2];
    char *u=alloc<char>(count*half),*g=alloc<char>(count*half);
    char *hu, *hg, *mu, *mg;
    ck(cudaHostAlloc(reinterpret_cast<void **>(&hu),count*half,cudaHostAllocMapped)); ck(cudaHostAlloc(reinterpret_cast<void **>(&hg),count*half,cudaHostAllocMapped));
    ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&mu),hu,0)); ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&mg),hg,0));
    cudaPointerAttributes dp{},hp{};ck(cudaPointerGetAttributes(&dp,u));ck(cudaPointerGetAttributes(&hp,mu));
    if(dp.type!=cudaMemoryTypeDevice || hp.type!=cudaMemoryTypeHost) return 7;
    auto y=alloc<int>(300000+8192);auto ids=alloc<int>(72*4); auto tiles=alloc<Tile>(296*sizeof(Tile));
    float *ref=alloc<float>(outbytes),*alt=alloc<float>(outbytes);
    std::vector<char> ub(half),gb(half),check(outbytes);
    std::ifstream layers("layers.tsv");
    int ordinal,il; std::string file; long long up,gate;float limit;
    int nsamples=0;
    cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
    printf("call,layer,half,experts,pair,arm,ms\n");
    while(layers>>ordinal>>il>>file>>up>>gate>>limit){
        const int fd=open(file.c_str(),O_RDONLY);if(fd<0)return 2;
        int preferred=rank;
        for(int wave : {3,9,19,32}){
            int sample=42*wave+ordinal;
            char fname[50];snprintf(fname,sizeof(fname),"/input-%04d.bin",sample);
            std::ifstream f(dir+fname,std::ios::binary);
            std::vector<char> blob((std::istreambuf_iterator<char>(f)),{});
            if(blob.size()!=562048){fprintf(stderr,"bad capture %d\n",sample);return 2;}
            constexpr size_t o=64*4,ys=o+296*sizeof(Tile);
            std::array<Tile,296> specs;memcpy(specs.data(),blob.data()+o,sizeof(specs));
            std::vector<int> active;
            for(auto t:specs) if(t.high!=t.low && std::find(active.begin(),active.end(),t.expert)==active.end())active.push_back(t.expert);
            if(active.empty() || *std::min_element(active.begin(),active.end())<0 || *std::max_element(active.begin(),active.end())>=288)return 2;
            ck(cudaMemset(ids,0,72*4));ck(cudaMemcpy(ids,blob.data(),o,cudaMemcpyHostToDevice));
            ck(cudaMemcpy(tiles,specs.data(),sizeof(specs),cudaMemcpyHostToDevice));
            ck(cudaMemset(y,0,300000+8192));ck(cudaMemcpy(y,blob.data()+ys,blob.size()-ys-outbytes,cudaMemcpyHostToDevice));
            auto oracle=[&](float *buf){
                ck(cudaGetLastError());ck(cudaMemcpy(check.data(),buf,outbytes,cudaMemcpyDeviceToHost));
                return memcmp(check.data(),blob.data()+blob.size()-outbytes,outbytes)==0;
            };
            bool matched=false;
            for(int side : {preferred,1-preferred}){
                for(int e:active){
                    weights(fd,up,side,e,ub.data());weights(fd,gate,side,e,gb.data());
                    ck(cudaMemcpy(u+e*half,ub.data(),half,cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(g+e*half,gb.data(),half,cudaMemcpyHostToDevice));
                    memcpy(hu+e*half,ub.data(),half);memcpy(hg+e*half,gb.data(),half);
                }
                ck(cudaMemset(ref,0xa5,outbytes));stock(u,g,y,ids,tiles,ref,limit);
                if(oracle(ref)){preferred=side;matched=true;break;}
            }
            if(!matched){fprintf(stderr,"stock oracle mismatch: sample %d layer %d\n",sample,il);return 3;}
            auto launch=[&](int arm) {
                if(arm==0) stock(u,g,y,ids,tiles,ref,limit);
                if(arm==1) four_warps(u,g,y,ids,tiles,alt,limit);
                if(arm==2) stock(mu,mg,y,ids,tiles,alt,limit);
            };
            for(int arm=0;arm<3;arm++){
                ck(cudaMemset(arm==0?ref:alt,0x5a,outbytes));
                launch(arm);
                if(!oracle(arm==0?ref:alt)){
                    if(arm!=1){fprintf(stderr,"placement fingerprint failed %d arm %d\n",sample,arm);return 4;}
                    size_t changes=0;
                    for(size_t j=0;j<outbytes;j+=4)
                      changes+=memcmp(check.data()+j,blob.data()+blob.size()-outbytes+j,4)!=0;
                    fprintf(stderr,"four_warps sample %d mismatches %zu of 65536\n",sample,changes);
                } else if(arm==1) fprintf(stderr,"four_warps sample %d mismatches 0 of 65536\n",sample);
            }
            for(int pair=0;pair<12;pair++)for(int turn=0;turn<2;turn++){
                int arm=((pair+wave+ordinal+turn)%2)*2;
                ck(cudaEventRecord(a));launch(arm);ck(cudaEventRecord(b));ck(cudaEventSynchronize(b));
                float ms;ck(cudaEventElapsedTime(&ms,a,b));
                printf("%d,%d,%d,%zu,%d,%d,%.7f\n",sample,il,preferred,active.size(),pair,arm,ms);
            }
            for(int arm : {0,2}){launch(arm);if(!oracle(arm==0?ref:alt))return 4;}
            fflush(stdout);nsamples++;
        }
        close(fd);
    }
    return nsamples==16?0:5;
}
