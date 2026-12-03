#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Input and output use the native byte order on both GB10s. */
int main(int argc, char **argv) {
    if (argc != 3) return 1;
    long n = strtol(argv[1], NULL, 10), v = strtol(argv[2], NULL, 10);
    if (n < 1 || n > 1024 || v < 2 || v > 1000000) return 2;
    int32_t targets[1024];
    float *row = malloc((size_t)v * sizeof(*row));
    if (!row || fread(targets, sizeof(*targets), n, stdin) != (size_t)n) return 3;
    for (long j = 0; j < n; j++) {
        if (fread(row,sizeof(*row),v,stdin) != (size_t)v) return 4;
        if (targets[j] == -1) continue;
        if (targets[j] < 0 || targets[j] >= v) return 5;
        int32_t best = 0, second = 1;
        if (row[second] > row[best]) { best = 1; second = 0; }
        for (int32_t k = 2; k < v; k++) {
            if (row[k] > row[best]) { second = best; best = k; }
            else if (row[k] > row[second]) second = k;
        }
        double sum = 0;
        for (long k = 0; k < v; k++) sum += exp((double)row[k] - row[best]);
        double nll = ((double)row[best] - row[targets[j]]) + log(sum);
        double margin = (double)row[best] - row[second];
        if (!isfinite(nll) || !isfinite(margin)) return 6;
        int32_t info[] = {(int32_t)j, targets[j], best, second};
        if (fwrite(info,sizeof(*info),4,stdout)!=4 || fwrite(&nll,8,1,stdout)!=1 ||
            fwrite(&margin,8,1,stdout)!=1) return 7;
    }
    free(row);
    return fflush(stdout) == 0 ? 0 : 8;
}
