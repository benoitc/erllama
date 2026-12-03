#include "mmq.cuh"
extern "C" void KERNEL(const char *up, const char *gate, const int *y, const int *slots,
                       const ggml_cuda_mm_id_tile_spec *tiles, float *out, float clamp) {
    constexpr auto q=GGML_TYPE_Q4_K;
    constexpr auto prec=GGML_PREC_Q8;
    static const auto cfg=ggml_cuda_mmq_get_config(q,8,false,1210,prec);
    static const int mem=mmq_get_nbytes_shared(cfg,1210);
    static const auto attr=cudaFuncSetAttribute(mul_mat_q<q,8,false,prec,true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,mem);
    if(attr!=cudaSuccess || cfg.I!=128 || cfg.nthreads!=EXPECTED_THREADS){fprintf(stderr,"bad config: %d I=%d\n",(int)attr,cfg.I);abort();}
    const auto one=init_fastdiv_values(1);
    mul_mat_q<q,8,false,prec,true><<<dim3(296,16,1),dim3(32,cfg.nthreads/32,1),mem>>>(
        up,gate,y,slots,tiles,out,nullptr,nullptr,GGML_GLU_OP_SWIGLU_CLAMP,clamp,
        nullptr,nullptr,init_fastdiv_values(16),1024,64,16,64,1024,
        one,one,1024*16,0,0,one,one,0,0,0,init_fastdiv_values(296));
}
