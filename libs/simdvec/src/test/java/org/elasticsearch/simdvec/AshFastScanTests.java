/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec;

import org.elasticsearch.test.ESTestCase;

import static org.elasticsearch.index.codec.vectors.VectorTestUtils.randomFloatVector;
import static org.hamcrest.Matchers.closeTo;
import static org.hamcrest.Matchers.equalTo;

/** Tests the {@link AshFastScan} lookup tables, and holds the scalar reference the FastScan scorer tests check against. */
public class AshFastScanTests extends ESTestCase {

    /** The integer sum of a vector's table entries maps back to its dot product with the query to within the table rounding. */
    public void testTablesApproximateDotProduct() {
        int bitsPerDim = randomFrom(1, 2);
        int nDims = randomIntBetween(1, 1024);
        float center = ((1 << bitsPerDim) - 1) / 2f;
        float[] query = randomFloatVector(nDims);
        byte[] levels = randomLevels(nDims, bitsPerDim);
        double exact = 0;
        for (int j = 0; j < nDims; j++) {
            exact += query[j] * (levels[j] - center);
        }
        AshFastScan.Query fastScanQuery = AshFastScan.buildQuery(query, nDims, bitsPerDim);
        int groups = 2 * AshFastScan.pairs(nDims, bitsPerDim);
        assertThat(fastScanQuery.tables().bytes().length, equalTo(groups * 16));
        long raw = referenceSum(levels, 0, nDims, bitsPerDim, fastScanQuery.tables().bytes());
        // each entry is rounded by at most half a step of invScale
        assertThat((double) fastScanQuery.dotProduct(raw), closeTo(exact, groups * 0.5 * fastScanQuery.invScale() + 1e-3));
    }

    /** Returns {@code count} random levels of {@code bitsPerDim} bits. */
    public static byte[] randomLevels(int count, int bitsPerDim) {
        byte[] levels = new byte[count];
        for (int i = 0; i < count; i++) {
            levels[i] = (byte) randomIntBetween(0, (1 << bitsPerDim) - 1);
        }
        return levels;
    }

    /** Sums the table entries of a vector's 4-bit groups, computed directly from its levels rather than a packed block. */
    public static long referenceSum(byte[] levels, int offset, int nDims, int bitsPerDim, byte[] tables) {
        int dimsPerGroup = 4 / bitsPerDim;
        int groups = 2 * AshFastScan.pairs(nDims, bitsPerDim);
        long sum = 0;
        for (int m = 0; m < groups; m++) {
            int nibble = 0;
            for (int s = 0; s < dimsPerGroup && m * dimsPerGroup + s < nDims; s++) {
                nibble |= levels[offset + m * dimsPerGroup + s] << (s * bitsPerDim);
            }
            sum += tables[m * 16 + nibble];
        }
        return sum;
    }
}
