/* Row gather from the int8 n-gram table on the SSD (tsugumi/qwen4/ngram.py Int8Table.lookup): out[i] = row rows[i]
 * (D bytes each). Rows in the page cache: one preadv2(RWF_NOWAIT) each (~0.3 us); the others: pread on `threads`
 * pthreads (the SSD answers many random reads at once: SATA, ~100K reads/s, the cold limit). The Python loop took ~1.4 us a cached row (45 ms for a
 * 2,048-token chunk's 32,768 rows) and a thread pool ~420 ms for cold ones (doc/14). Built at first use. */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/uio.h>
#include <unistd.h>

/* -> number of rows read from the SSD (not in the page cache). Each thread takes a slice: a NOWAIT pass over it, then
 * blocking reads of its misses (the cached pass alone was ~0.7 us of syscall a row: 23 ms on one thread). */
typedef struct {
    int fd, D, i0, i1, nm;
    const int64_t* rows;
    int8_t* out;
} part_t;

static void* run_part(void* p) {
    part_t* j = (part_t*)p;
    for (int i = j->i0; i < j->i1; ++i) {
        int8_t* dst = j->out + (size_t)i * j->D;
        struct iovec v = {dst, (size_t)j->D};
        if (preadv2(j->fd, &v, 1, j->rows[i] * j->D, RWF_NOWAIT) == j->D) continue;
        j->nm++;
        ssize_t got = 0;
        while (got < j->D) {
            ssize_t r = pread(j->fd, dst + got, j->D - got, j->rows[i] * j->D + got);
            if (r <= 0) break;
            got += r;
        }
    }
    return NULL;
}

int gather(int fd, const int64_t* rows, int n, int D, int8_t* out, int threads) {
    int nt = threads < n ? threads : (n > 0 ? n : 1);
    pthread_t* th = (pthread_t*)malloc(sizeof(pthread_t) * nt);
    part_t* jb = (part_t*)malloc(sizeof(part_t) * nt);
    for (int t = 0; t < nt; ++t) {
        jb[t] = (part_t){fd, D, (int)((int64_t)n * t / nt), (int)((int64_t)n * (t + 1) / nt), 0, rows, out};
        pthread_create(&th[t], NULL, run_part, &jb[t]);
    }
    int nm = 0;
    for (int t = 0; t < nt; ++t) {
        pthread_join(th[t], NULL);
        nm += jb[t].nm;
    }
    free(th);
    free(jb);
    return nm;
}
