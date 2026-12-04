/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec;

import java.io.IOException;

/**
 * Scorer for ASH-encoded vectors, in the {@link AshFastScan} or {@link AshInt4Row} layout.
 * <p>
 * The type parameter {@code T} is the query representation, a {@link ScoringQuery} prepared by the layout.
 * <p>
 * Implementations read packed codes from an {@link org.apache.lucene.store.IndexInput} and compute raw (uncorrected)
 * integer dot products, which the layout's {@link AshPreparedQuery#dotProduct} maps back to approximate dot products. The
 * caller is responsible for applying per-vector corrections (scale, offset) after the codes have been read. The
 * {@link AshFastScan} layout interleaves the vectors of a block, so it can only be scored in bulk.
 */
public interface AshScorer<T> {

    /**
     * Score a single vector. Advances the IndexInput past one vector's packed code bytes.
     *
     * @throws UnsupportedOperationException if the layout interleaves the vectors of a block
     */
    float score(T query) throws IOException;

    /**
     * Score a bulk of vectors. Writes results into {@code scores[0..blockSize)}.
     * Advances the IndexInput past {@code blockSize} vectors' packed code bytes.
     */
    void scoreBulk(T query, int blockSize, float[] scores) throws IOException;

    /**
     * Scores the next {@code blockSize} data vectors whose bit is set in {@code mask} (see {@link BulkMask}), advancing
     * the input past all of them so a block can be consumed whole even when most of it is filtered out. Scores are
     * written into the corresponding entries in {@code scores[0..blockSize)}.
     */
    void scoreBulkMasked(T query, int mask, float[] scores, int blockSize) throws IOException;
}
