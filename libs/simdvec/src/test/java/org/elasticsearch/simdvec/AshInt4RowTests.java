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

/** Tests the {@link AshInt4Row} query quantization, and holds the scalar reference the int4 row scorer tests check against. */
public class AshInt4RowTests extends ESTestCase {

    private static final int MAX_LEVEL = (1 << AshInt4Row.BITS_PER_DIM) - 1;

    /** The int8 dot product maps back to the query's dot product with the centered levels to within the query rounding. */
    public void testQueryApproximatesDotProduct() {
        int nDims = randomIntBetween(1, 1100);
        float center = MAX_LEVEL / 2f;
        float[] query = randomFloatVector(nDims);
        byte[] levels = randomLevels(nDims);
        double exact = 0;
        long levelSum = 0;
        for (int j = 0; j < nDims; j++) {
            exact += query[j] * (levels[j] - center);
            levelSum += levels[j];
        }
        AshInt4Row.Query int8Query = AshInt4Row.buildQuery(query, nDims);
        long raw = referenceDot(levels, 0, nDims, int8Query.q8().bytes());
        // each query value is rounded by at most half a step, and multiplies its level
        assertThat((double) int8Query.dotProduct(raw), closeTo(exact, 0.5 * int8Query.scale() * levelSum + 1e-2));
    }

    /** Returns {@code count} random 4-bit levels. */
    public static byte[] randomLevels(int count) {
        byte[] levels = new byte[count];
        for (int i = 0; i < count; i++) {
            levels[i] = (byte) randomIntBetween(0, MAX_LEVEL);
        }
        return levels;
    }

    /** The int8 dot product of a vector's levels with the quantized query, computed directly rather than from a packed row. */
    public static long referenceDot(byte[] levels, int offset, int nDims, byte[] q8) {
        long sum = 0;
        for (int j = 0; j < nDims; j++) {
            sum += (long) q8[j] * levels[offset + j];
        }
        return sum;
    }
}
