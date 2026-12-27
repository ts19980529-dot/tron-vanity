/* TRON address matching on top of the unmodified profanity2 point iteration.
 *
 * The host compiles keccak.cl, profanity.cl and this file as one program and defines:
 *   TRON_MODULUS     58^n for a run of n equal trailing characters (n <= 9)
 *   TRON_REPUNIT     (58^n - 1) / 57
 *   TRON_PRE_MODULUS, TRON_PRE_REPUNIT   the same for min(n, 4)
 *   TRON_MAX_HITS    capacity of the hit buffer
 */

__constant const uint tron_sha256_k[64] = {
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

#define TRON_ROTR(x, n) rotate((uint)(x), (uint)(32 - (n)))

/* One SHA-256 block from the initial state. w is overwritten; the digest goes to h. */
static inline void tron_sha256_block(uint * const w, uint * const h) {
	uint a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a;
	uint e = 0x510e527f, f = 0x9b05688c, g = 0x1f83d9ab, k = 0x5be0cd19;

	for (int i = 0; i < 64; ++i) {
		if (i >= 16) {
			const uint w15 = w[(i + 1) & 15];
			const uint w2 = w[(i + 14) & 15];
			w[i & 15] += (TRON_ROTR(w15, 7) ^ TRON_ROTR(w15, 18) ^ (w15 >> 3))
				+ w[(i + 9) & 15]
				+ (TRON_ROTR(w2, 17) ^ TRON_ROTR(w2, 19) ^ (w2 >> 10));
		}
		const uint t1 = k + (TRON_ROTR(e, 6) ^ TRON_ROTR(e, 11) ^ TRON_ROTR(e, 25))
			+ bitselect(g, f, e) + tron_sha256_k[i] + w[i & 15];
		const uint t2 = (TRON_ROTR(a, 2) ^ TRON_ROTR(a, 13) ^ TRON_ROTR(a, 22))
			+ bitselect(a, b, c ^ a);
		k = g; g = f; f = e; e = d + t1;
		d = c; c = b; b = a; a = t1 + t2;
	}

	h[0] = a + 0x6a09e667; h[1] = b + 0xbb67ae85; h[2] = c + 0x3c6ef372; h[3] = d + 0xa54ff53a;
	h[4] = e + 0x510e527f; h[5] = f + 0x9b05688c; h[6] = g + 0x1f83d9ab; h[7] = k + 0x5be0cd19;
}

/* Writes the 25-byte Base58Check payload as big-endian words; n[0] holds only its first byte. */
static inline void tron_payload(const uint * const address, uint * const n) {
	uint a[5];
	for (int i = 0; i < 5; ++i) {
		a[i] = bswap32(address[i]);
	}

	/* 0x41, 20 address bytes, 0x80 padding, bit length 168. */
	uint w[16] = {
		0x41000000 | (a[0] >> 8),
		(a[0] << 24) | (a[1] >> 8),
		(a[1] << 24) | (a[2] >> 8),
		(a[2] << 24) | (a[3] >> 8),
		(a[3] << 24) | (a[4] >> 8),
		(a[4] << 24) | 0x00800000,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 168
	};
	uint h[8];
	tron_sha256_block(w, h);

	for (int i = 0; i < 8; ++i) {
		w[i] = h[i];
		w[i + 8] = 0;
	}
	w[8] = 0x80000000;
	w[15] = 256;
	tron_sha256_block(w, h);

	n[0] = 0x41;
	for (int i = 0; i < 5; ++i) {
		n[i + 1] = a[i];
	}
	n[6] = h[0];
}

/* 2^(32 i) mod TRON_PRE_MODULUS, folded by the compiler. */
#define TRON_P1 (0x100000000UL % TRON_PRE_MODULUS)
#define TRON_P2 (TRON_P1 * TRON_P1 % TRON_PRE_MODULUS)
#define TRON_P3 (TRON_P2 * TRON_P1 % TRON_PRE_MODULUS)
#define TRON_P4 (TRON_P3 * TRON_P1 % TRON_PRE_MODULUS)
#define TRON_P5 (TRON_P4 * TRON_P1 % TRON_PRE_MODULUS)
#define TRON_P6 (TRON_P5 * TRON_P1 % TRON_PRE_MODULUS)

static inline bool tron_match(const uint * const n) {
	/* The last min(n, 4) characters. 58^4 < 2^24, so the seven products cannot overflow. */
	const ulong sum = n[0] * TRON_P6 + n[1] * TRON_P5 + n[2] * TRON_P4 + n[3] * TRON_P3
		+ n[4] * TRON_P2 + n[5] * TRON_P1 + n[6];
	const uint low = (uint)(sum % TRON_PRE_MODULUS);
	if (low % (uint)TRON_PRE_REPUNIT != 0) {
		return false;
	}

	/* Rare: reduce the whole payload byte by byte. 58^9 < 2^56, so r << 8 fits. */
	ulong r = n[0];
	for (int i = 1; i < 7; ++i) {
		for (int shift = 24; shift >= 0; shift -= 8) {
			r = ((r << 8) | ((n[i] >> shift) & 0xff)) % TRON_MODULUS;
		}
	}
	return r % TRON_REPUNIT == 0;
}

/* pHits[0].x counts matches since the host last cleared it. pHits[1..TRON_MAX_HITS] hold
 * (work item id, round within the batch). Matches beyond the capacity are counted, not stored. */
__kernel void tron_iterate(
		__global mp_number * const pDeltaX,
		__global const mp_number * const pInverse,
		__global mp_number * const pPrevLambda,
		__global uint2 * const pHits,
		const uint round) {
	const size_t id = get_global_id(0);
	uint address[5];
	uint n[7];

	profanity_iterate(pDeltaX, pInverse, pPrevLambda, id, 0, address);
	tron_payload(address, n);

	if (tron_match(n)) {
		const uint slot = atomic_inc((__global volatile uint *)pHits);
		if (slot < TRON_MAX_HITS) {
			pHits[slot + 1] = (uint2)((uint)id, round);
		}
	}
}
