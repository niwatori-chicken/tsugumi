// DRAM read bandwidth probe (scripts/bench_bank_read.py): this core reads NBLK blocks of BB bytes from DRAM bank
// BANK, starting at BASE + OFF and stepping STEP bytes (wrapping at WRAP), into a ring of NBUF blocks with up to
// MAXF reads in flight (one NoC transaction id per ring slot, as the DRAM-sharded matmul reader).
// CB 0: NBUF * BB bytes.  RT: 0 bank, 1 base, 2 off, 3 step, 4 wrap, 5 nblk, 6 BB, 7 NBUF, 8 MAXF
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0), base = get_arg_val<uint32_t>(1);
    uint32_t off = get_arg_val<uint32_t>(2);
    const uint32_t step = get_arg_val<uint32_t>(3), wrap = get_arg_val<uint32_t>(4), nblk = get_arg_val<uint32_t>(5);
    const uint32_t bb = get_arg_val<uint32_t>(6), nbuf = get_arg_val<uint32_t>(7), maxf = get_arg_val<uint32_t>(8);
    if (nblk == 0) return;
    CircularBuffer cb(0);
    const uint32_t l1 = cb.get_write_ptr();
    uint32_t issued = 0, done = 0;
    while (done < nblk) {
        while (issued < nblk && issued - done < maxf) {
            noc_async_read_set_trid(1 + issued % nbuf);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, base + off), l1 + (issued % nbuf) * bb, bb);
            off += step;
            if (off >= wrap) off -= wrap;
            ++issued;
        }
        noc_async_read_barrier_with_trid(1 + done % nbuf);
        ++done;
    }
}
