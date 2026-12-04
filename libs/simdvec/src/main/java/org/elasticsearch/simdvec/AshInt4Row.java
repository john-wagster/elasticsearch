/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec;

/**
 * Encoding and scoring of 4-bit ASH document codes as rows of nibbles, scored against a symmetric int8 query with
 * dot-product instructions ({@code SDOT} on ARM, {@code VPMADDUBSW} / {@code VPDPBUSD} on x86). With one dimension per
 * 4-bit value a {@link AshFastScan} lookup is just a multiply, which these instructions do faster.
 *
 * <h2>Document layout</h2>
 * Vectors are stored one after the other, {@link #rowBytes} each: the dimensions, padded with zeros to a multiple of 64,
 * in chunks of 128 dimensions, where byte {@code i} of the chunk holds dimension {@code i} of the chunk in its low nibble and
 * dimension {@code 64 + i} in its high nibble. A final chunk of only 64 dimensions has byte {@code i} holding dimensions
 * {@code i} and {@code 32 + i}. Each half of the nibbles of a load then lines up with a contiguous range of the query for
 * loads of 16, 32 or 64 bytes alike, so the query is the same for every CPU.
 *
 * <h2>Query</h2>
 * The projected query is quantized symmetrically, {@code q[j] ~= scale * q8[j]} with {@code q8} in {@code [-127, 127]}, in
 * dimension order and padded like the documents. The kernels return {@code raw = sum_j q8[j] * level[j]} over the unsigned
 * levels, so {@code <q, code - center> ~= scale * raw - center * sum_j q[j]}, and no per-document sum of levels is needed.
 */
public final class AshInt4Row {

    /** Bits per dimension of the codes this layout holds. */
    public static final int BITS_PER_DIM = 4;

    private static final float CENTER = ((1 << BITS_PER_DIM) - 1) / 2f;

    private AshInt4Row() {}

    /** Dimensions after padding to a multiple of 64. */
    public static int paddedDims(int nDims) {
        return (nDims + 63) / 64 * 64;
    }

    /** Bytes per vector. */
    public static int rowBytes(int nDims) {
        return paddedDims(nDims) / 2;
    }

    /** Packs the {@code nDims} unsigned levels of one vector, from {@code levels[offset]}, into {@code out[outOffset ..]}. */
    public static void packRow(byte[] levels, int offset, int nDims, byte[] out, int outOffset) {
        int padded = paddedDims(nDims);
        for (int chunk = 0; chunk < padded; chunk += 128) {
            int half = Math.min(128, padded - chunk) / 2;
            for (int i = 0; i < half; i++) {
                int lo = level(levels, offset, nDims, chunk + i);
                int hi = level(levels, offset, nDims, chunk + half + i);
                out[outOffset + chunk / 2 + i] = (byte) (lo | (hi << 4));
            }
        }
    }

    private static int level(byte[] levels, int offset, int nDims, int dim) {
        if (dim >= nDims) {
            return 0;
        }
        int level = levels[offset + dim] & 0xFF;
        assert level < 16 : "level " + level + " does not fit in 4 bits";
        return level;
    }

    /** A query quantized for the int4 row kernels. */
    public record Query(ScoringQuery q8, float scale, float bias) implements AshPreparedQuery {
        @Override
        public ScoringQuery scoringQuery() {
            return q8;
        }

        @Override
        public float dotProduct(float raw) {
            return Math.fma(raw, scale, bias);
        }
    }

    /** Quantizes the projected query {@code q} of {@code nDims} dimensions, see the class documentation. */
    public static Query buildQuery(float[] q, int nDims) {
        float maxAbs = 0;
        double sum = 0;
        for (int j = 0; j < nDims; j++) {
            maxAbs = Math.max(maxAbs, Math.abs(q[j]));
            sum += q[j];
        }
        float scale = maxAbs > 0 ? maxAbs / 127f : 1f;
        byte[] q8 = new byte[paddedDims(nDims)];
        for (int j = 0; j < nDims; j++) {
            q8[j] = (byte) Math.clamp(Math.round(q[j] / scale), -127, 127);
        }
        return new Query(new ScoringQuery(q8), scale, (float) (-CENTER * sum));
    }
}
