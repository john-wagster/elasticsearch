/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec.internal.vectorization;

import org.apache.lucene.store.IndexInput;
import org.elasticsearch.lucene.store.IndexInputUtils;
import org.elasticsearch.lucene.store.SegmentBufferScratch;
import org.elasticsearch.simdvec.AshScorer;
import org.elasticsearch.simdvec.ScoringQuery;
import org.elasticsearch.simdvec.SimdVecLibrary;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/** {@link AshInt4RowScorer} scoring with the native {@code vec_ash_d4q8} kernels. */
public final class NativeAshInt4RowScorer extends AshInt4RowScorer {

    private static final SimdVecLibrary DISTANCE_FUNCS = SimdVecLibrary.instance().orElse(null);

    /** The score array is wrapped as a heap segment, which native calls only accept from JDK 22 onwards. */
    public static boolean supports(IndexInput in) {
        return DISTANCE_FUNCS != null && JdkFeatures.SUPPORTS_HEAP_SEGMENTS && IndexInputUtils.canUseSegmentSlices(in);
    }

    /** Returns a native scorer where possible, otherwise the scalar one. */
    public static AshScorer<ScoringQuery> create(IndexInput in, int nDims) {
        return supports(in) ? new NativeAshInt4RowScorer(in, nDims) : new AshInt4RowScorer(in, nDims);
    }

    private final ScoringQuery.OffHeapCopy queryCopy = new ScoringQuery.OffHeapCopy();
    private final SegmentBufferScratch scratch = new SegmentBufferScratch();
    private final SegmentBufferScratch scoresScratch = new SegmentBufferScratch();
    private float[] cachedScoresArray;
    private MemorySegment cachedScoresSegment;

    private NativeAshInt4RowScorer(IndexInput in, int nDims) {
        super(in, nDims);
    }

    private MemorySegment scoresSegment(float[] scores) {
        if (scores != cachedScoresArray) {
            cachedScoresArray = scores;
            cachedScoresSegment = MemorySegment.ofArray(scores);
        }
        return cachedScoresSegment;
    }

    @Override
    public float score(ScoringQuery query) throws IOException {
        MemorySegment q = queryCopy.segmentFor(query);
        MemorySegment out = scoresScratch.apply(Float.BYTES);
        IndexInputUtils.withVoidSlice(in, rowBytes, scratch, row -> DISTANCE_FUNCS.ashD4Q8BulkMasked(row, q, paddedDims, 1, 1, out));
        return out.get(ValueLayout.JAVA_FLOAT, 0);
    }

    @Override
    public void scoreBulk(ScoringQuery query, int blockSize, float[] scores) throws IOException {
        MemorySegment q = queryCopy.segmentFor(query);
        MemorySegment out = scoresSegment(scores);
        IndexInputUtils.withVoidSlice(
            in,
            (long) blockSize * rowBytes,
            scratch,
            rows -> DISTANCE_FUNCS.ashD4Q8Bulk(rows, q, paddedDims, blockSize, out)
        );
    }

    @Override
    public void scoreBulkMasked(ScoringQuery query, int mask, float[] scores, int blockSize) throws IOException {
        MemorySegment q = queryCopy.segmentFor(query);
        MemorySegment out = scoresScratch.apply(blockSize * Float.BYTES);
        IndexInputUtils.withVoidSlice(
            in,
            (long) blockSize * rowBytes,
            scratch,
            rows -> DISTANCE_FUNCS.ashD4Q8BulkMasked(rows, q, paddedDims, mask, blockSize, out)
        );
        MemorySegment.copy(out, ValueLayout.JAVA_FLOAT, 0L, scores, 0, blockSize);
    }
}
