/* Scoped to this host and the NCCL 2.30.7 v5 tuner adapter. */
#include "tuner.h"
#include <string.h>
#include <stdio.h>

static int enabled;
static ncclResult_t init(void **ctx, uint64_t id, size_t ranks, size_t nodes,
                         ncclDebugLogger_t logger, ncclNvlDomainInfo_v5_t *domain,
                         ncclTunerConstants_v5_t *constants) {
  *ctx = nodes == 1 && ranks == 8 ? &enabled : NULL;
  return ncclSuccess;
}
static ncclResult_t choose(void *ctx, ncclFunc_t op, size_t bytes, int piped,
                           float **cost, int algorithms, int protocols,
                           int reg, int *channels) {
  if (!ctx || !cost || op != ncclFuncAllReduce || bytes > 360448 ||
      algorithms <= NCCL_ALGO_RING || protocols != 3) return ncclSuccess;
#ifdef PROBE
  static int show=0;
  if (!show++) {
    float v[6]; memcpy(v,cost,sizeof(v));
    fprintf(stderr,"probe %d/%d %g %g %g %g %g %g\n",algorithms,protocols,
            v[0],v[1],v[2],v[3],v[4],v[5]);
  }
#else
  /* The v5 adapter in this build passes a row-major float matrix. */
  float (*matrix)[3] = (float (*)[3])(void *)cost;
  float *ll = &matrix[NCCL_ALGO_RING][NCCL_PROTO_LL];
  if (*ll >= 0.0f) *ll = 0.0f;
#endif
  return ncclSuccess;
}
static ncclResult_t finish(void *ctx) { return ncclSuccess; }
const ncclTuner_v5_t ncclTunerPlugin_v5 = {
  .name="nemo_tp8_size", .init=init, .getCollInfo=choose, .finalize=finish
};
