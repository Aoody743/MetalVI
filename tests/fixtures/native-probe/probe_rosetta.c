/* MetalVI's checks for what Rosetta does differently from the console's CPU
 * (L3 N1), linked into the native probe. Not from Native-Victory-macOS.
 *
 * probe_masked: a thread stores with an AVX masked store (vpmaskmovd or
 *   vmaskmovps, 256-bit) into lanes 0..6 of a 32-byte block while this
 *   thread increments lane 7 (which the mask leaves off) with lock add.
 *   Returns how many increments were lost. Rosetta does the masked store as
 *   a read-modify-write of all 32 bytes, so increments that land between its
 *   read and its write are undone; with the loader's patch (plain stores)
 *   none are.
 * probe_console: clzero (alone and as the title's clzero loop), monitorx and
 *   mwaitx, each run twice. Returns check bits.
 * probe_gs_cost: n calls of a host function through the bridge (two GS base
 *   switches each), for the GS swap cost.
 *
 * Built by tools/macos/build-native-probe.sh. Freestanding: no CRT.
 */
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef void *ptr;

#define IMPORT __declspec(dllimport)

IMPORT ptr CreateThread(ptr, u64, ptr, ptr, u32, u32 *);
IMPORT u32 WaitForSingleObject(ptr, u32);
IMPORT int CloseHandle(ptr);
IMPORT u64 ProbeNothing(u64);

/* ---- masked stores -------------------------------------------------- */

static volatile u32 block[8] __attribute__((aligned(32)));
static volatile u32 stop, started;
static const u32 mask_lanes[8] __attribute__((aligned(32))) = {
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0,
};
static const u32 values[8] __attribute__((aligned(32))) = {1, 2, 3, 4, 5, 6, 7, 0xDEAD};

static u32 masked_writer(ptr param)
{
    u64 ps = (u64)param;
    started = 1;
    __asm__ volatile("vmovdqa %0, %%ymm0\n\tvmovdqa %1, %%ymm1"
                     :
                     : "m"(mask_lanes), "m"(values)
                     : "xmm0", "xmm1");
    while (!stop) {
        if (ps)
            __asm__ volatile("vmaskmovps %%ymm1, %%ymm0, %0" : "=m"(block) : : "memory");
        else
            __asm__ volatile("vpmaskmovd %%ymm1, %%ymm0, %0" : "=m"(block) : : "memory");
    }
    __asm__ volatile("vzeroupper");
    return 0;
}

/* arg: bit 0 selects vmaskmovps; bits 32.. the increments (default 2M). */
u32 probe_masked(u64 arg)
{
    u32 n = (u32)(arg >> 32);
    if (n == 0)
        n = 2000000;
    stop = 0;
    started = 0;
    block[7] = 0;
    ptr thread = CreateThread(0, 0, (ptr)masked_writer, (ptr)(arg & 1), 0, 0);
    if (!thread)
        return 0xFFFFFFFFu;
    while (!started)
        __asm__ volatile("pause");
    for (u32 i = 0; i < n; i++)
        __asm__ volatile("lock addl $1, %0" : "+m"(block[7]) : : "memory");
    stop = 1;
    WaitForSingleObject(thread, 0xFFFFFFFFu);
    CloseHandle(thread);
    if (block[0] != 1 || block[6] != 7)
        return 0xFFFFFFFEu; /* the stores themselves did not land */
    return n - block[7];
}

/* ---- console-only instructions -------------------------------------- */

enum {
    K_CLZERO = 1u << 0,
    K_CLZERO_AGAIN = 1u << 1,
    K_LOOP = 1u << 2,
    K_LOOP_AGAIN = 1u << 3,
    K_MONITORX = 1u << 4,
    K_MWAITX = 1u << 5,
    K_AFTER = 1u << 6,
};
#define CONSOLE_ALL 0x7Fu

static u8 lines[64 * 40] __attribute__((aligned(64)));

static void fill(void)
{
    for (u32 i = 0; i < sizeof lines; i++)
        lines[i] = 0xA5;
}

static int zero(u32 from, u32 to)
{
    for (u32 i = from; i < to; i++)
        if (lines[i] != 0)
            return 0;
    return 1;
}

static void __attribute__((noinline)) one_clzero(u8 *line)
{
    __asm__ volatile(".byte 0x0f, 0x01, 0xfc" : : "a"(line) : "memory");
}

/* The title's loop: clzero; add rax, 0x40; cmp rax, rdx; jb back (12 bytes). */
static void __attribute__((noinline)) clzero_loop(u8 *from, u8 *to)
{
    __asm__ volatile("1:\n\t"
                     ".byte 0x0f, 0x01, 0xfc\n\t"
                     ".byte 0x48, 0x83, 0xc0, 0x40\n\t"
                     ".byte 0x48, 0x39, 0xd0\n\t"
                     "jb 1b"
                     : "+a"(from)
                     : "d"(to)
                     : "memory", "cc");
}

static void __attribute__((noinline)) monitor_wait(volatile u32 *flag)
{
    /* monitorx rax, ecx, edx; mwaitx ecx, eax, ebx */
    __asm__ volatile(".byte 0x0f, 0x01, 0xfa" : : "a"(flag), "c"(0), "d"(0) : "memory");
    __asm__ volatile(".byte 0x0f, 0x01, 0xfb" : : "a"(0), "b"(0), "c"(0) : "memory");
}

u32 probe_console(ptr unused)
{
    u32 ok = 0;
    (void)unused;
    for (int round = 0; round < 2; round++) {
        fill();
        one_clzero(lines + 64 * 2 + 13);
        if (zero(128, 192) && lines[127] == 0xA5 && lines[192] == 0xA5)
            ok |= round ? K_CLZERO_AGAIN : K_CLZERO;
        fill();
        clzero_loop(lines + 64 * 4, lines + 64 * 36);
        if (zero(256, 64 * 36) && lines[255] == 0xA5 && lines[64 * 36] == 0xA5)
            ok |= round ? K_LOOP_AGAIN : K_LOOP;
    }
    static volatile u32 flag;
    monitor_wait(&flag);
    ok |= K_MONITORX;
    monitor_wait(&flag);
    ok |= K_MWAITX;
    ok |= K_AFTER;
    return ok;
}

/* ---- the cost of a title-to-host call -------------------------------- */

u64 probe_gs_cost(u64 n)
{
    u64 sum = 0;
    for (u64 i = 0; i < n; i++)
        sum += ProbeNothing(i);
    return sum;
}
